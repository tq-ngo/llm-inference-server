use std::time::{SystemTime, UNIX_EPOCH};

use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;

use crate::{EngineError, FinishReason, TokenEvent};

/// Minimal causal LM seam so the generation loop can be tested independently of real weights.
pub(crate) trait CausalLm {
    fn clear_kv_cache(&mut self);
    fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor, EngineError>;
}

pub(crate) struct GenerateParams<'a> {
    pub prompt_tokens: &'a [u32],
    pub max_tokens: usize,
    pub temperature: f32,
    pub stop_token_ids: &'a [u32],
    pub device: &'a Device,
}

pub(crate) fn run_generation<M: CausalLm>(
    model: &mut M,
    params: &GenerateParams<'_>,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    decode_next: &mut dyn FnMut(u32) -> Result<Option<String>, EngineError>,
    on_token: &mut dyn FnMut(TokenEvent),
) -> Result<FinishReason, EngineError> {
    if !params.temperature.is_finite() {
        return Err(EngineError::Inference(
            "temperature must be a finite number".to_string(),
        ));
    }

    if params.prompt_tokens.is_empty() {
        return Err(EngineError::Tokenization(
            "prompt tokenized to zero tokens".to_string(),
        ));
    }

    if is_cancelled() {
        return Ok(FinishReason::Cancelled);
    }

    if params.max_tokens == 0 {
        return Ok(FinishReason::Length);
    }

    model.clear_kv_cache();

    let temperature = if params.temperature <= 0.0 {
        None
    } else {
        Some(f64::from(params.temperature))
    };
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(42, |d| d.as_nanos() as u64);
    let mut logits_processor = LogitsProcessor::new(seed, temperature, None);

    let prompt_len = params.prompt_tokens.len();
    let input = Tensor::new(params.prompt_tokens, params.device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| EngineError::Inference(format!("failed to build prefill tensor: {e}")))?;

    let logits = model.forward(&input, 0)?;
    let mut next_token = sample_next_token(&mut logits_processor, &logits)?;

    for step in 0..params.max_tokens {
        if is_cancelled() {
            return Ok(FinishReason::Cancelled);
        }

        if params.stop_token_ids.contains(&next_token) {
            on_token(TokenEvent {
                token_id: next_token,
                text: String::new(),
                is_final: true,
                finish_reason: Some(FinishReason::Stop),
            });
            return Ok(FinishReason::Stop);
        }

        let is_last_allowed = step + 1 == params.max_tokens;
        let text = decode_next(next_token)?.unwrap_or_default();

        on_token(TokenEvent {
            token_id: next_token,
            text,
            is_final: is_last_allowed,
            finish_reason: if is_last_allowed {
                Some(FinishReason::Length)
            } else {
                None
            },
        });

        if is_last_allowed {
            return Ok(FinishReason::Length);
        }

        if is_cancelled() {
            return Ok(FinishReason::Cancelled);
        }

        let decode_input = Tensor::new(&[next_token], params.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| EngineError::Inference(format!("failed to build decode tensor: {e}")))?;
        let logits = model.forward(&decode_input, prompt_len + step)?;
        next_token = sample_next_token(&mut logits_processor, &logits)?;
    }

    Ok(FinishReason::Length)
}

fn sample_next_token(
    logits_processor: &mut LogitsProcessor,
    logits: &Tensor,
) -> Result<u32, EngineError> {
    let logits_1d = logits
        .squeeze(0)
        .and_then(|t| t.squeeze(0))
        .map_err(|e| EngineError::Inference(format!("failed to squeeze logits: {e}")))?;
    logits_processor
        .sample(&logits_1d)
        .map_err(|e| EngineError::Inference(format!("failed to sample next token: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeLm {
        vocab_size: usize,
        scripted_tokens: Vec<u32>,
        step: usize,
        clear_calls: usize,
        observed_calls: Vec<(Vec<u32>, usize)>,
    }

    impl FakeLm {
        fn new(vocab_size: usize, scripted_tokens: Vec<u32>) -> Self {
            Self {
                vocab_size,
                scripted_tokens,
                step: 0,
                clear_calls: 0,
                observed_calls: Vec::new(),
            }
        }
    }

    impl CausalLm for FakeLm {
        fn clear_kv_cache(&mut self) {
            self.clear_calls += 1;
        }

        fn forward(
            &mut self,
            input_ids: &Tensor,
            seqlen_offset: usize,
        ) -> Result<Tensor, EngineError> {
            let ids = input_ids
                .squeeze(0)
                .and_then(|t| t.to_vec1::<u32>())
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            self.observed_calls.push((ids, seqlen_offset));

            let next_token = self.scripted_tokens[self.step] as usize;
            self.step += 1;

            let mut logits = vec![-10.0f32; self.vocab_size];
            logits[next_token] = 10.0;
            Tensor::from_vec(logits, (1, 1, self.vocab_size), &Device::Cpu)
                .map_err(|e| EngineError::Inference(e.to_string()))
        }
    }

    #[test]
    fn prefill_and_decode_respects_max_tokens_and_resets_kv_cache() {
        let mut lm = FakeLm::new(16, vec![5, 6, 7, 8]);
        let params = GenerateParams {
            prompt_tokens: &[1, 2, 3],
            max_tokens: 3,
            temperature: 0.0,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Length);
        assert_eq!(lm.clear_calls, 1);
        assert_eq!(
            lm.observed_calls,
            vec![
                (vec![1, 2, 3], 0), // prefill
                (vec![5], 3),       // decode step 1
                (vec![6], 4),       // decode step 2
            ]
        );
        assert_eq!(
            events,
            vec![
                TokenEvent {
                    token_id: 5,
                    text: "t5".to_string(),
                    is_final: false,
                    finish_reason: None,
                },
                TokenEvent {
                    token_id: 6,
                    text: "t6".to_string(),
                    is_final: false,
                    finish_reason: None,
                },
                TokenEvent {
                    token_id: 7,
                    text: "t7".to_string(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Length),
                },
            ]
        );
    }

    #[test]
    fn stops_immediately_on_stop_token_without_emitting_stop_text() {
        let mut lm = FakeLm::new(16, vec![4, 15, 9]);
        let params = GenerateParams {
            prompt_tokens: &[1, 2],
            max_tokens: 10,
            temperature: 0.0,
            stop_token_ids: &[14, 15],
            device: &Device::Cpu,
        };

        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Stop);
        assert_eq!(lm.observed_calls.len(), 2); // prefill + 1 decode step
        assert_eq!(
            events,
            vec![
                TokenEvent {
                    token_id: 4,
                    text: "t4".to_string(),
                    is_final: false,
                    finish_reason: None,
                },
                TokenEvent {
                    token_id: 15,
                    text: String::new(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                },
            ]
        );
    }

    #[test]
    fn stops_immediately_when_cancelled_mid_stream() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut lm = FakeLm::new(16, vec![4, 5, 6]);
        let params = GenerateParams {
            prompt_tokens: &[1, 2],
            max_tokens: 10,
            temperature: 0.0,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let cancelled = AtomicBool::new(false);
        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| cancelled.load(Ordering::Relaxed),
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |ev| {
                events.push(ev);
                cancelled.store(true, Ordering::Relaxed);
            },
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Cancelled);
        assert_eq!(lm.observed_calls.len(), 1); // only prefill ran; decode never ran
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].token_id, 4);
    }

    #[test]
    fn rejects_empty_prompt_without_running_model() {
        let mut lm = FakeLm::new(16, vec![4]);
        let params = GenerateParams {
            prompt_tokens: &[],
            max_tokens: 5,
            temperature: 0.0,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let err = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |_| {},
        )
        .unwrap_err();

        assert!(matches!(err, EngineError::Tokenization(_)));
        assert!(lm.observed_calls.is_empty());
    }

    #[test]
    fn zero_max_tokens_returns_length_without_running_model() {
        let mut lm = FakeLm::new(16, vec![4]);
        let params = GenerateParams {
            prompt_tokens: &[1, 2],
            max_tokens: 0,
            temperature: 0.0,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Length);
        assert!(lm.observed_calls.is_empty());
        assert!(events.is_empty());
    }

    #[test]
    fn streams_buffered_multibyte_utf8_tokens_without_error() {
        let mut lm = FakeLm::new(16, vec![10, 11]);
        let params = GenerateParams {
            prompt_tokens: &[1],
            max_tokens: 2,
            temperature: 0.7,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let mut decode_calls = 0usize;
        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |_| {
                decode_calls += 1;
                if decode_calls == 1 {
                    Ok(None) // partial UTF-8 byte sequence buffered
                } else {
                    Ok(Some("🦀".to_string()))
                }
            },
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Length);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].text, "");
        assert!(!events[0].is_final);
        assert_eq!(events[1].text, "🦀");
        assert!(events[1].is_final);
    }

    #[test]
    fn rejects_non_finite_temperature_without_running_model() {
        let mut lm = FakeLm::new(16, vec![4]);
        let params = GenerateParams {
            prompt_tokens: &[1, 2],
            max_tokens: 5,
            temperature: f32::NAN,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let err = run_generation(
            &mut lm,
            &params,
            &|| false,
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |_| {},
        )
        .unwrap_err();

        assert!(matches!(err, EngineError::Inference(_)));
        assert!(lm.observed_calls.is_empty());
    }

    #[test]
    fn does_not_emit_token_when_cancelled_during_forward() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        struct CancellingLm {
            cancel_flag: Arc<AtomicBool>,
        }

        impl CausalLm for CancellingLm {
            fn clear_kv_cache(&mut self) {}

            fn forward(
                &mut self,
                _input_ids: &Tensor,
                _seqlen_offset: usize,
            ) -> Result<Tensor, EngineError> {
                self.cancel_flag.store(true, Ordering::Relaxed);
                let mut logits = vec![-10.0f32; 16];
                logits[4] = 10.0;
                Tensor::from_vec(logits, (1, 1, 16), &Device::Cpu)
                    .map_err(|e| EngineError::Inference(e.to_string()))
            }
        }

        let cancelled = Arc::new(AtomicBool::new(false));
        let mut lm = CancellingLm {
            cancel_flag: Arc::clone(&cancelled),
        };
        let params = GenerateParams {
            prompt_tokens: &[1, 2],
            max_tokens: 5,
            temperature: 0.0,
            stop_token_ids: &[15],
            device: &Device::Cpu,
        };

        let mut events = Vec::new();
        let reason = run_generation(
            &mut lm,
            &params,
            &|| cancelled.load(Ordering::Relaxed),
            &mut |id| Ok(Some(format!("t{id}"))),
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(reason, FinishReason::Cancelled);
        assert!(events.is_empty());
    }
}

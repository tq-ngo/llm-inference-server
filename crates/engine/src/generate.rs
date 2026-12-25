use std::time::{SystemTime, UNIX_EPOCH};

use candle_core::{Device, IndexOp, Tensor};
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

pub(crate) struct BatchedItemParams<'a> {
    pub prompt_tokens: &'a [u32],
    pub max_tokens: usize,
    pub temperature: f32,
    pub is_cancelled: &'a (dyn Fn() -> bool + Sync),
    pub decode_next: &'a mut dyn FnMut(u32) -> Result<Option<String>, EngineError>,
    pub on_token: &'a mut dyn FnMut(TokenEvent),
}

/// Run batched prefill + decode across multiple requests in a single `(B, seq_len)` forward pass
/// per step.
///
/// Shorter prompts are left-padded with `pad_token_id` to `max_prompt_len` (zero padding when
/// all prompts share the same length). Requests that hit EOS, `max_tokens`, or cancellation stop
/// emitting immediately while remaining active requests finish; the batch exits early as soon as
/// all requests have finished.
pub(crate) fn run_batched_generation<M: CausalLm>(
    model: &mut M,
    items: &mut [BatchedItemParams<'_>],
    stop_token_ids: &[u32],
    pad_token_id: u32,
    device: &Device,
) -> Vec<Result<FinishReason, EngineError>> {
    let total = items.len();
    if total == 0 {
        return Vec::new();
    }

    let mut results: Vec<Option<Result<FinishReason, EngineError>>> =
        (0..total).map(|_| None).collect();
    let mut active_indices = Vec::with_capacity(total);

    for (idx, item) in items.iter().enumerate() {
        if !item.temperature.is_finite() {
            results[idx] = Some(Err(EngineError::Inference(
                "temperature must be a finite number".to_string(),
            )));
        } else if item.prompt_tokens.is_empty() {
            results[idx] = Some(Err(EngineError::Tokenization(
                "prompt tokenized to zero tokens".to_string(),
            )));
        } else if (item.is_cancelled)() {
            results[idx] = Some(Ok(FinishReason::Cancelled));
        } else if item.max_tokens == 0 {
            results[idx] = Some(Ok(FinishReason::Length));
        } else {
            active_indices.push(idx);
        }
    }

    if active_indices.is_empty() {
        return results
            .into_iter()
            .map(|r| r.expect("all inactive items have results"))
            .collect();
    }

    let active_count = active_indices.len();
    let max_prompt_len = active_indices
        .iter()
        .map(|&idx| items[idx].prompt_tokens.len())
        .max()
        .unwrap_or(0);
    let max_steps = active_indices
        .iter()
        .map(|&idx| items[idx].max_tokens)
        .max()
        .unwrap_or(0);

    model.clear_kv_cache();

    let base_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(42, |d| d.as_nanos() as u64);
    let mut processors: Vec<LogitsProcessor> = active_indices
        .iter()
        .enumerate()
        .map(|(slot, &idx)| {
            let temp = if items[idx].temperature <= 0.0 {
                None
            } else {
                Some(f64::from(items[idx].temperature))
            };
            LogitsProcessor::new(base_seed.wrapping_add(slot as u64), temp, None)
        })
        .collect();

    let mut prefill_flat = Vec::with_capacity(active_count * max_prompt_len);
    for &idx in &active_indices {
        let prompt = items[idx].prompt_tokens;
        let pad_len = max_prompt_len - prompt.len();
        prefill_flat.extend(std::iter::repeat_n(pad_token_id, pad_len));
        prefill_flat.extend_from_slice(prompt);
    }

    let fail_remaining = |results: &mut [Option<Result<FinishReason, EngineError>>],
                          active_indices: &[usize],
                          slot_done: &[bool],
                          msg: String| {
        for (slot, &idx) in active_indices.iter().enumerate() {
            if !slot_done[slot] && results[idx].is_none() {
                results[idx] = Some(Err(EngineError::Inference(msg.clone())));
            }
        }
    };

    let mut slot_done = vec![false; active_count];

    let prefill_input = match Tensor::from_vec(prefill_flat, (active_count, max_prompt_len), device)
    {
        Ok(t) => t,
        Err(e) => {
            fail_remaining(
                &mut results,
                &active_indices,
                &slot_done,
                format!("failed to build batched prefill tensor: {e}"),
            );
            return finish_results(results);
        }
    };

    let prefill_logits = match model.forward(&prefill_input, 0) {
        Ok(t) => t,
        Err(e) => {
            fail_remaining(&mut results, &active_indices, &slot_done, e.to_string());
            return finish_results(results);
        }
    };

    let mut next_tokens = vec![pad_token_id; active_count];
    for slot in 0..active_count {
        match sample_batch_slot(&mut processors[slot], &prefill_logits, slot) {
            Ok(tok) => next_tokens[slot] = tok,
            Err(e) => {
                results[active_indices[slot]] = Some(Err(e));
                slot_done[slot] = true;
            }
        }
    }

    for step in 0..max_steps {
        for slot in 0..active_count {
            if slot_done[slot] {
                continue;
            }
            let idx = active_indices[slot];
            let item = &mut items[idx];

            if (item.is_cancelled)() {
                results[idx] = Some(Ok(FinishReason::Cancelled));
                slot_done[slot] = true;
                continue;
            }

            let tok = next_tokens[slot];
            if stop_token_ids.contains(&tok) {
                (item.on_token)(TokenEvent {
                    token_id: tok,
                    text: String::new(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                });
                results[idx] = Some(Ok(FinishReason::Stop));
                slot_done[slot] = true;
                continue;
            }

            let is_last_allowed = step + 1 == item.max_tokens;
            let text = match (item.decode_next)(tok) {
                Ok(opt) => opt.unwrap_or_default(),
                Err(e) => {
                    results[idx] = Some(Err(e));
                    slot_done[slot] = true;
                    continue;
                }
            };

            (item.on_token)(TokenEvent {
                token_id: tok,
                text,
                is_final: is_last_allowed,
                finish_reason: if is_last_allowed {
                    Some(FinishReason::Length)
                } else {
                    None
                },
            });

            if is_last_allowed {
                results[idx] = Some(Ok(FinishReason::Length));
                slot_done[slot] = true;
            } else if (item.is_cancelled)() {
                results[idx] = Some(Ok(FinishReason::Cancelled));
                slot_done[slot] = true;
            }
        }

        if slot_done.iter().all(|&done| done) || step + 1 == max_steps {
            break;
        }

        let decode_ids: Vec<u32> = (0..active_count)
            .map(|slot| {
                if slot_done[slot] {
                    pad_token_id
                } else {
                    next_tokens[slot]
                }
            })
            .collect();

        let decode_input = match Tensor::from_vec(decode_ids, (active_count, 1), device) {
            Ok(t) => t,
            Err(e) => {
                fail_remaining(
                    &mut results,
                    &active_indices,
                    &slot_done,
                    format!("failed to build batched decode tensor: {e}"),
                );
                break;
            }
        };

        let decode_logits = match model.forward(&decode_input, max_prompt_len + step) {
            Ok(t) => t,
            Err(e) => {
                fail_remaining(&mut results, &active_indices, &slot_done, e.to_string());
                break;
            }
        };

        for slot in 0..active_count {
            if slot_done[slot] {
                continue;
            }
            match sample_batch_slot(&mut processors[slot], &decode_logits, slot) {
                Ok(tok) => next_tokens[slot] = tok,
                Err(e) => {
                    results[active_indices[slot]] = Some(Err(e));
                    slot_done[slot] = true;
                }
            }
        }
    }

    finish_results(results)
}

fn sample_batch_slot(
    logits_processor: &mut LogitsProcessor,
    logits: &Tensor,
    slot: usize,
) -> Result<u32, EngineError> {
    let logits_1d = logits
        .i((slot, 0))
        .map_err(|e| EngineError::Inference(format!("failed to slice batch logits: {e}")))?;
    logits_processor
        .sample(&logits_1d)
        .map_err(|e| EngineError::Inference(format!("failed to sample next token: {e}")))
}

fn finish_results(
    results: Vec<Option<Result<FinishReason, EngineError>>>,
) -> Vec<Result<FinishReason, EngineError>> {
    results
        .into_iter()
        .map(|r| r.unwrap_or(Ok(FinishReason::Length)))
        .collect()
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

    struct BatchedFakeLm {
        vocab_size: usize,
        /// Per-step scripted next token for each batch slot: `scripted[step][slot]`.
        scripted: Vec<Vec<u32>>,
        step: usize,
        clear_calls: usize,
        observed_calls: Vec<(Vec<Vec<u32>>, usize)>,
    }

    impl BatchedFakeLm {
        fn new(vocab_size: usize, scripted: Vec<Vec<u32>>) -> Self {
            Self {
                vocab_size,
                scripted,
                step: 0,
                clear_calls: 0,
                observed_calls: Vec::new(),
            }
        }
    }

    impl CausalLm for BatchedFakeLm {
        fn clear_kv_cache(&mut self) {
            self.clear_calls += 1;
        }

        fn forward(
            &mut self,
            input_ids: &Tensor,
            seqlen_offset: usize,
        ) -> Result<Tensor, EngineError> {
            let rows = input_ids
                .to_vec2::<u32>()
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            let batch_size = rows.len();
            self.observed_calls.push((rows, seqlen_offset));

            let step_tokens = &self.scripted[self.step];
            self.step += 1;

            let mut flat = vec![-10.0f32; batch_size * self.vocab_size];
            for (slot, &tok) in step_tokens.iter().enumerate() {
                flat[slot * self.vocab_size + tok as usize] = 10.0;
            }
            Tensor::from_vec(flat, (batch_size, 1, self.vocab_size), &Device::Cpu)
                .map_err(|e| EngineError::Inference(e.to_string()))
        }
    }

    #[test]
    fn batched_generation_left_pads_mixed_prompts_and_handles_different_max_tokens() {
        let mut lm = BatchedFakeLm::new(
            16,
            vec![
                vec![5, 8],  // prefill -> step 0
                vec![6, 9],  // decode step 1
                vec![7, 10], // decode step 2 (slot 0 already finished after 2 tokens)
            ],
        );

        let mut dec0 = |id: u32| Ok(Some(format!("a{id}")));
        let mut dec1 = |id: u32| Ok(Some(format!("b{id}")));
        let mut ev0 = Vec::new();
        let mut ev1 = Vec::new();
        let mut on0 = |ev: TokenEvent| ev0.push(ev);
        let mut on1 = |ev: TokenEvent| ev1.push(ev);
        let never_cancel = || false;

        let mut items = vec![
            BatchedItemParams {
                prompt_tokens: &[1, 2], // shorter -> left-padded with 0 to len 3
                max_tokens: 2,
                temperature: 0.0,
                is_cancelled: &never_cancel,
                decode_next: &mut dec0,
                on_token: &mut on0,
            },
            BatchedItemParams {
                prompt_tokens: &[3, 4, 5],
                max_tokens: 3,
                temperature: 0.0,
                is_cancelled: &never_cancel,
                decode_next: &mut dec1,
                on_token: &mut on1,
            },
        ];

        let results = run_batched_generation(&mut lm, &mut items, &[15], 0, &Device::Cpu);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].as_ref().unwrap(), &FinishReason::Length);
        assert_eq!(results[1].as_ref().unwrap(), &FinishReason::Length);
        assert_eq!(lm.clear_calls, 1);

        // Prefill: slot 0 left-padded [0, 1, 2], slot 1 [3, 4, 5], offset 0.
        // Decode 1: [5], [8], offset 3.
        // Decode 2: slot 0 finished so fed pad [0], slot 1 [9], offset 4.
        assert_eq!(
            lm.observed_calls,
            vec![
                (vec![vec![0, 1, 2], vec![3, 4, 5]], 0),
                (vec![vec![5], vec![8]], 3),
                (vec![vec![0], vec![9]], 4),
            ]
        );
        assert_eq!(
            ev0.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["a5", "a6"]
        );
        assert!(ev0[1].is_final);
        assert_eq!(
            ev1.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["b8", "b9", "b10"]
        );
        assert!(ev1[2].is_final);
    }

    #[test]
    fn batched_generation_isolates_eos_cancellation_and_validation_errors() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut lm = BatchedFakeLm::new(
            16,
            vec![
                vec![4, 15], // prefill: slot 0 gets 4, slot 1 hits EOS (15)
                vec![5, 9],  // decode 1: slot 0 gets 5, then cancels before step 2
            ],
        );

        let cancel0 = AtomicBool::new(false);
        let is_cancel0 = || cancel0.load(Ordering::Relaxed);
        let never_cancel = || false;

        let mut dec0 = |id: u32| Ok(Some(format!("t{id}")));
        let mut dec1 = |id: u32| Ok(Some(format!("t{id}")));
        let mut dec2 = |id: u32| Ok(Some(format!("t{id}")));
        let mut ev0 = Vec::new();
        let mut ev1 = Vec::new();
        let mut ev2 = Vec::new();
        let mut on0 = |ev: TokenEvent| {
            ev0.push(ev);
            if ev0.len() == 2 {
                cancel0.store(true, Ordering::Relaxed);
            }
        };
        let mut on1 = |ev: TokenEvent| ev1.push(ev);
        let mut on2 = |ev: TokenEvent| ev2.push(ev);

        let mut items = vec![
            BatchedItemParams {
                prompt_tokens: &[1, 2],
                max_tokens: 5,
                temperature: 0.0,
                is_cancelled: &is_cancel0,
                decode_next: &mut dec0,
                on_token: &mut on0,
            },
            // Invalid item (empty prompt) must fail cleanly without blocking siblings.
            BatchedItemParams {
                prompt_tokens: &[],
                max_tokens: 5,
                temperature: 0.0,
                is_cancelled: &never_cancel,
                decode_next: &mut dec2,
                on_token: &mut on2,
            },
            BatchedItemParams {
                prompt_tokens: &[3, 4],
                max_tokens: 5,
                temperature: 0.0,
                is_cancelled: &never_cancel,
                decode_next: &mut dec1,
                on_token: &mut on1,
            },
        ];

        let results = run_batched_generation(&mut lm, &mut items, &[15], 0, &Device::Cpu);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].as_ref().unwrap(), &FinishReason::Cancelled);
        assert!(matches!(results[1], Err(EngineError::Tokenization(_))));
        assert_eq!(results[2].as_ref().unwrap(), &FinishReason::Stop);

        // Only 2 active items entered the LM; batch exited early after step 1 (2 forward calls).
        assert_eq!(lm.observed_calls.len(), 2);
        assert_eq!(ev0.len(), 2);
        assert_eq!(ev1.len(), 1);
        assert!(ev1[0].is_final && ev1[0].text.is_empty());
        assert!(ev2.is_empty());
    }
}

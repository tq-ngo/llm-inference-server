use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use candle_core::{IndexOp, Tensor};
use candle_transformers::generation::LogitsProcessor;

use crate::{
    ContinuousSession, EngineError, FinishReason, GenerationRequest, SequenceId, StepOutput,
    TokenEvent,
};

/// Internal seam for models that support per-sequence prefill and batched decode.
pub(crate) trait StepModel: Send {
    type KvCache: Send;

    fn new_kv_cache(&self) -> Self::KvCache;

    /// Prefill a single prompt, populating `cache` and returning `(1, vocab_size)` logits.
    fn prefill(
        &self,
        prompt_tokens: &[u32],
        cache: &mut Self::KvCache,
    ) -> Result<Tensor, EngineError>;

    /// Run one batched decode step across `B` sequences (`token_ids.len() == caches.len()`),
    /// returning `(B, vocab_size)` logits.
    fn decode_batch(
        &self,
        token_ids: &[u32],
        caches: &mut [&mut Self::KvCache],
    ) -> Result<Tensor, EngineError>;
}

/// Internal seam for encoding prompts and streaming UTF-8 token decoding.
pub(crate) trait TokenCodec: Send {
    fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError>;

    fn step_decode(
        &self,
        token_id: u32,
        ids: &mut Vec<u32>,
        prefix: &mut String,
        prefix_index: &mut usize,
    ) -> Result<Option<String>, EngineError>;
}

enum SequencePhase {
    PendingPrefill { prompt_tokens: Vec<u32> },
    Decoding { next_input_token: u32 },
}

struct ActiveSequence<K> {
    phase: SequencePhase,
    cache: K,
    processor: LogitsProcessor,
    max_tokens: usize,
    emitted_tokens: usize,
    decode_ids: Vec<u32>,
    decode_prefix: String,
    decode_prefix_index: usize,
}

pub(crate) struct StepSession<M: StepModel, C: TokenCodec> {
    model: M,
    codec: C,
    stop_token_ids: Vec<u32>,
    next_id: u64,
    sequences: BTreeMap<SequenceId, ActiveSequence<M::KvCache>>,
}

impl<M: StepModel, C: TokenCodec> StepSession<M, C> {
    pub(crate) fn new(model: M, codec: C, stop_token_ids: Vec<u32>) -> Self {
        Self {
            model,
            codec,
            stop_token_ids,
            next_id: 1,
            sequences: BTreeMap::new(),
        }
    }

    fn build_logits_processor(seed: u64, temperature: f32) -> LogitsProcessor {
        let temp = if temperature <= 0.0 {
            None
        } else {
            Some(f64::from(temperature))
        };
        LogitsProcessor::new(seed, temp, None)
    }

    fn sample_row(
        processor: &mut LogitsProcessor,
        logits: &Tensor,
        row: usize,
    ) -> Result<u32, EngineError> {
        let logits_1d = logits
            .i(row)
            .map_err(|e| EngineError::Inference(format!("failed to slice logits row: {e}")))?;
        processor
            .sample(&logits_1d)
            .map_err(|e| EngineError::Inference(format!("failed to sample next token: {e}")))
    }

    /// Process a freshly sampled token for `seq`, returning `(output, finished)`.
    fn handle_sampled_token(
        codec: &C,
        stop_token_ids: &[u32],
        seq: &mut ActiveSequence<M::KvCache>,
        token_id: u32,
    ) -> (StepOutput, bool) {
        if stop_token_ids.contains(&token_id) {
            return (
                StepOutput::Token(TokenEvent {
                    token_id,
                    text: String::new(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                }),
                true,
            );
        }

        let text = match codec.step_decode(
            token_id,
            &mut seq.decode_ids,
            &mut seq.decode_prefix,
            &mut seq.decode_prefix_index,
        ) {
            Ok(opt) => opt.unwrap_or_default(),
            Err(err) => return (StepOutput::Error(err), true),
        };

        seq.emitted_tokens += 1;
        let is_final = seq.emitted_tokens >= seq.max_tokens;
        let event = TokenEvent {
            token_id,
            text,
            is_final,
            finish_reason: if is_final {
                Some(FinishReason::Length)
            } else {
                None
            },
        };
        if !is_final {
            seq.phase = SequencePhase::Decoding {
                next_input_token: token_id,
            };
        }
        (StepOutput::Token(event), is_final)
    }
}

impl<M: StepModel, C: TokenCodec> ContinuousSession for StepSession<M, C> {
    fn add_request(&mut self, request: GenerationRequest) -> Result<SequenceId, EngineError> {
        if !request.temperature.is_finite() {
            return Err(EngineError::Inference(
                "temperature must be a finite number".to_string(),
            ));
        }

        let prompt_tokens = self.codec.encode(&request.prompt)?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::Tokenization(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }

        let id = SequenceId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);

        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(42, |d| d.as_nanos() as u64)
            .wrapping_add(id.0);

        self.sequences.insert(
            id,
            ActiveSequence {
                phase: SequencePhase::PendingPrefill { prompt_tokens },
                cache: self.model.new_kv_cache(),
                processor: Self::build_logits_processor(seed, request.temperature),
                max_tokens: request.max_tokens,
                emitted_tokens: 0,
                decode_ids: Vec::new(),
                decode_prefix: String::new(),
                decode_prefix_index: 0,
            },
        );
        Ok(id)
    }

    fn remove_sequence(&mut self, id: SequenceId) {
        self.sequences.remove(&id);
    }

    fn active_count(&self) -> usize {
        self.sequences.len()
    }

    fn step(&mut self) -> Vec<(SequenceId, StepOutput)> {
        if self.sequences.is_empty() {
            return Vec::new();
        }

        let mut outputs = Vec::with_capacity(self.sequences.len());
        let mut to_remove = Vec::new();
        let mut prefill_ids = Vec::new();
        let mut decode_entries: Vec<(SequenceId, u32)> = Vec::new();

        for (&id, seq) in &self.sequences {
            if seq.max_tokens == 0 {
                outputs.push((id, StepOutput::Finished(FinishReason::Length)));
                to_remove.push(id);
                continue;
            }
            match &seq.phase {
                SequencePhase::PendingPrefill { .. } => prefill_ids.push(id),
                SequencePhase::Decoding { next_input_token } => {
                    decode_entries.push((id, *next_input_token));
                }
            }
        }

        // 1. Batched decode across all already-prefilled sequences in a single forward pass.
        if !decode_entries.is_empty() {
            let decode_tokens: Vec<u32> = decode_entries.iter().map(|&(_, tok)| tok).collect();
            let mut decode_ids_ordered: Vec<SequenceId> = Vec::with_capacity(decode_entries.len());
            let mut caches: Vec<&mut M::KvCache> = Vec::with_capacity(decode_entries.len());

            for (&id, seq) in &mut self.sequences {
                if seq.max_tokens > 0 && matches!(seq.phase, SequencePhase::Decoding { .. }) {
                    decode_ids_ordered.push(id);
                    caches.push(&mut seq.cache);
                }
            }

            match self.model.decode_batch(&decode_tokens, &mut caches) {
                Ok(logits) => {
                    for (row, id) in decode_ids_ordered.into_iter().enumerate() {
                        let seq = self
                            .sequences
                            .get_mut(&id)
                            .expect("decode sequence present");
                        match Self::sample_row(&mut seq.processor, &logits, row) {
                            Ok(tok) => {
                                let (out, done) = Self::handle_sampled_token(
                                    &self.codec,
                                    &self.stop_token_ids,
                                    seq,
                                    tok,
                                );
                                outputs.push((id, out));
                                if done {
                                    to_remove.push(id);
                                }
                            }
                            Err(err) => {
                                outputs.push((id, StepOutput::Error(err)));
                                to_remove.push(id);
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for id in decode_ids_ordered {
                        outputs.push((id, StepOutput::Error(EngineError::Inference(msg.clone()))));
                        to_remove.push(id);
                    }
                }
            }
        }

        // 2. Prefill newly admitted sequences so they produce their first token and join the
        //    batched decode pool on the next iteration.
        for id in prefill_ids {
            let seq = self
                .sequences
                .get_mut(&id)
                .expect("prefill sequence present");
            let prompt_tokens = match &seq.phase {
                SequencePhase::PendingPrefill { prompt_tokens } => prompt_tokens.clone(),
                SequencePhase::Decoding { .. } => continue,
            };

            match self.model.prefill(&prompt_tokens, &mut seq.cache) {
                Ok(logits) => match Self::sample_row(&mut seq.processor, &logits, 0) {
                    Ok(tok) => {
                        let (out, done) = Self::handle_sampled_token(
                            &self.codec,
                            &self.stop_token_ids,
                            seq,
                            tok,
                        );
                        outputs.push((id, out));
                        if done {
                            to_remove.push(id);
                        }
                    }
                    Err(err) => {
                        outputs.push((id, StepOutput::Error(err)));
                        to_remove.push(id);
                    }
                },
                Err(err) => {
                    outputs.push((id, StepOutput::Error(err)));
                    to_remove.push(id);
                }
            }
        }

        for id in to_remove {
            self.sequences.remove(&id);
        }

        outputs
    }
}

/// Drive a fixed batch of requests to completion on a fresh [`ContinuousSession`].
///
/// Used by [`crate::Qwen2Backend::generate`] and [`crate::Qwen2Backend::generate_batch`] so
/// single-request, dynamic-batching, and continuous-batching modes all share one stateless
/// model implementation and per-sequence KV cache engine.
pub(crate) fn run_batch_on_session(
    session: &mut dyn ContinuousSession,
    batch: &mut [crate::BatchItem<'_>],
) -> Vec<Result<FinishReason, EngineError>> {
    use std::collections::HashMap;

    let total = batch.len();
    if total == 0 {
        return Vec::new();
    }

    let mut results: Vec<Option<Result<FinishReason, EngineError>>> =
        (0..total).map(|_| None).collect();
    let mut seq_to_idx: HashMap<SequenceId, usize> = HashMap::with_capacity(total);

    for (idx, item) in batch.iter().enumerate() {
        if (item.is_cancelled)() {
            results[idx] = Some(Ok(FinishReason::Cancelled));
            continue;
        }
        match session.add_request(item.request.clone()) {
            Ok(seq_id) => {
                seq_to_idx.insert(seq_id, idx);
            }
            Err(err) => {
                results[idx] = Some(Err(err));
            }
        }
    }

    while session.active_count() > 0 {
        // Evict any sequences cancelled before the next step.
        let cancelled_ids: Vec<(SequenceId, usize)> = seq_to_idx
            .iter()
            .filter_map(|(&seq_id, &idx)| (batch[idx].is_cancelled)().then_some((seq_id, idx)))
            .collect();
        for (seq_id, idx) in cancelled_ids {
            session.remove_sequence(seq_id);
            seq_to_idx.remove(&seq_id);
            results[idx] = Some(Ok(FinishReason::Cancelled));
        }

        if session.active_count() == 0 {
            break;
        }

        for (seq_id, output) in session.step() {
            let Some(&idx) = seq_to_idx.get(&seq_id) else {
                continue;
            };

            if (batch[idx].is_cancelled)() {
                session.remove_sequence(seq_id);
                seq_to_idx.remove(&seq_id);
                results[idx] = Some(Ok(FinishReason::Cancelled));
                continue;
            }

            match output {
                StepOutput::Token(event) => {
                    let finish_reason = event.finish_reason;
                    let is_final = event.is_final;
                    (batch[idx].on_token)(event);
                    if is_final {
                        seq_to_idx.remove(&seq_id);
                        results[idx] = Some(Ok(finish_reason.unwrap_or(FinishReason::Length)));
                    } else if (batch[idx].is_cancelled)() {
                        session.remove_sequence(seq_id);
                        seq_to_idx.remove(&seq_id);
                        results[idx] = Some(Ok(FinishReason::Cancelled));
                    }
                }
                StepOutput::Finished(reason) => {
                    seq_to_idx.remove(&seq_id);
                    results[idx] = Some(Ok(reason));
                }
                StepOutput::Error(err) => {
                    seq_to_idx.remove(&seq_id);
                    results[idx] = Some(Err(err));
                }
            }
        }
    }

    results
        .into_iter()
        .map(|r| r.unwrap_or(Ok(FinishReason::Length)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use candle_core::Device;

    use super::*;

    struct FakeCache {
        id: usize,
        tokens: Vec<u32>,
        dropped: Arc<Mutex<Vec<usize>>>,
    }

    impl Drop for FakeCache {
        fn drop(&mut self) {
            self.dropped.lock().unwrap().push(self.id);
        }
    }

    struct FakeCodec;

    impl TokenCodec for FakeCodec {
        fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError> {
            Ok(prompt.bytes().map(u32::from).collect())
        }

        fn step_decode(
            &self,
            token_id: u32,
            _ids: &mut Vec<u32>,
            _prefix: &mut String,
            _prefix_index: &mut usize,
        ) -> Result<Option<String>, EngineError> {
            if token_id == 10 {
                Ok(None) // simulate buffered multibyte UTF-8 first byte
            } else if token_id == 11 {
                Ok(Some("🦀".to_string()))
            } else {
                Ok(Some(format!("t{token_id}")))
            }
        }
    }

    fn make_req(id: &str, prompt: &str, max_tokens: usize) -> GenerationRequest {
        GenerationRequest {
            request_id: id.to_string(),
            model_name: "test".to_string(),
            prompt: prompt.to_string(),
            max_tokens,
            temperature: 0.0,
        }
    }

    struct IndexedFakeModel {
        vocab_size: usize,
        next_id: AtomicUsize,
        scripts: Vec<Vec<u32>>,
        decode_batch_sizes: Arc<Mutex<Vec<usize>>>,
        dropped_caches: Arc<Mutex<Vec<usize>>>,
    }

    impl IndexedFakeModel {
        fn new(vocab_size: usize, scripts: Vec<Vec<u32>>) -> Self {
            Self {
                vocab_size,
                next_id: AtomicUsize::new(0),
                scripts,
                decode_batch_sizes: Arc::new(Mutex::new(Vec::new())),
                dropped_caches: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn logits_for(&self, tokens: &[u32]) -> Result<Tensor, EngineError> {
            let mut flat = vec![-10.0f32; tokens.len() * self.vocab_size];
            for (row, &tok) in tokens.iter().enumerate() {
                flat[row * self.vocab_size + tok as usize] = 10.0;
            }
            Tensor::from_vec(flat, (tokens.len(), self.vocab_size), &Device::Cpu)
                .map_err(|e| EngineError::Inference(e.to_string()))
        }
    }

    impl StepModel for IndexedFakeModel {
        type KvCache = FakeCache;

        fn new_kv_cache(&self) -> Self::KvCache {
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            FakeCache {
                id,
                tokens: Vec::new(),
                dropped: Arc::clone(&self.dropped_caches),
            }
        }

        fn prefill(
            &self,
            prompt_tokens: &[u32],
            cache: &mut Self::KvCache,
        ) -> Result<Tensor, EngineError> {
            cache.tokens.extend_from_slice(prompt_tokens);
            let tok = self.scripts[cache.id][0];
            self.logits_for(&[tok])
        }

        fn decode_batch(
            &self,
            token_ids: &[u32],
            caches: &mut [&mut Self::KvCache],
        ) -> Result<Tensor, EngineError> {
            self.decode_batch_sizes.lock().unwrap().push(caches.len());
            let mut out = Vec::with_capacity(caches.len());
            for (&tok, cache) in token_ids.iter().zip(caches.iter_mut()) {
                cache.tokens.push(tok);
                let generated_so_far = cache.tokens.len();
                let script = &self.scripts[cache.id];
                let idx = (generated_so_far - 1).min(script.len() - 1);
                out.push(script[idx]);
            }
            self.logits_for(&out)
        }
    }

    #[test]
    fn continuous_session_admits_mid_batch_and_evicts_finished_sequences_immediately() {
        // Seq 0: prompt "a" (len 1), max_tokens=2, outputs [3, 4]
        // Seq 1: prompt "b" (len 1), max_tokens=3, outputs [6, 7, 8]
        // Seq 2: prompt "c" (len 1), max_tokens=5, outputs [9, 15(EOS)]
        let model = IndexedFakeModel::new(16, vec![vec![3, 4], vec![6, 7, 8], vec![9, 15]]);
        let decode_sizes = Arc::clone(&model.decode_batch_sizes);
        let dropped = Arc::clone(&model.dropped_caches);
        let mut session = StepSession::new(model, FakeCodec, vec![15]);

        // Admit Seq 0 and step once (prefill -> emits token 3).
        let id0 = session.add_request(make_req("r0", "a", 2)).unwrap();
        assert_eq!(session.active_count(), 1);
        let out = session.step();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, id0);
        match &out[0].1 {
            StepOutput::Token(ev) => {
                assert_eq!(ev.token_id, 3);
                assert!(!ev.is_final);
            }
            other => panic!("expected Token, got {other:?}"),
        }

        // Mid-batch admit Seq 1 while Seq 0 is decoding.
        let id1 = session.add_request(make_req("r1", "b", 3)).unwrap();
        assert_eq!(session.active_count(), 2);

        // Step 2: Seq 0 decodes token 4 (final Length -> evicted!), Seq 1 prefills token 6.
        let out = session.step();
        assert_eq!(out.len(), 2);
        assert_eq!(session.active_count(), 1, "Seq 0 must be evicted immediately");
        assert_eq!(
            *dropped.lock().unwrap(),
            vec![0],
            "Seq 0 KV cache must be dropped"
        );

        // Mid-batch admit Seq 2 while Seq 1 is decoding.
        let id2 = session.add_request(make_req("r2", "c", 5)).unwrap();
        assert_eq!(session.active_count(), 2);

        // Step 3: Seq 1 decodes token 7, Seq 2 prefills token 9.
        let out = session.step();
        assert_eq!(out.len(), 2);
        assert_eq!(session.active_count(), 2);

        // Step 4: Both Seq 1 and Seq 2 run together in ONE batched decode!
        // Seq 1 hits max_tokens=3 (Length), Seq 2 hits EOS=15 (Stop). Both evicted.
        let out = session.step();
        assert_eq!(out.len(), 2);
        assert_eq!(session.active_count(), 0);
        assert_eq!(*decode_sizes.lock().unwrap(), vec![1, 1, 2]);

        let seq1_out = out.iter().find(|(id, _)| *id == id1).unwrap();
        match &seq1_out.1 {
            StepOutput::Token(ev) => {
                assert_eq!(ev.token_id, 8);
                assert!(ev.is_final);
                assert_eq!(ev.finish_reason, Some(FinishReason::Length));
            }
            other => panic!("expected final Length token for seq 1, got {other:?}"),
        }

        let seq2_out = out.iter().find(|(id, _)| *id == id2).unwrap();
        match &seq2_out.1 {
            StepOutput::Token(ev) => {
                assert_eq!(ev.token_id, 15);
                assert_eq!(ev.text, "");
                assert!(ev.is_final);
                assert_eq!(ev.finish_reason, Some(FinishReason::Stop));
            }
            other => panic!("expected final Stop token for seq 2, got {other:?}"),
        }
    }

    #[test]
    fn continuous_session_handles_remove_validation_zero_max_and_utf8() {
        // Cache 0: id_zero (unused), Cache 1: id_utf8 ([10, 11]), Cache 2: id_cancel ([5, 6])
        let model = IndexedFakeModel::new(16, vec![vec![], vec![10, 11], vec![5, 6]]);
        let dropped = Arc::clone(&model.dropped_caches);
        let mut session = StepSession::new(model, FakeCodec, vec![15]);

        // Validation errors reject before admitting.
        let mut bad_temp = make_req("bad-temp", "a", 2);
        bad_temp.temperature = f32::NAN;
        assert!(matches!(
            session.add_request(bad_temp),
            Err(EngineError::Inference(_))
        ));
        assert!(matches!(
            session.add_request(make_req("empty", "", 2)),
            Err(EngineError::Tokenization(_))
        ));
        assert_eq!(session.active_count(), 0);

        // max_tokens == 0 finishes cleanly on step without running model.
        let id_zero = session.add_request(make_req("zero", "a", 0)).unwrap();
        let out = session.step();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, id_zero);
        assert!(matches!(
            out[0].1,
            StepOutput::Finished(FinishReason::Length)
        ));
        assert_eq!(session.active_count(), 0);

        // Multibyte UTF-8 buffered across tokens + explicit remove_sequence eviction.
        let id_utf8 = session.add_request(make_req("utf8", "a", 2)).unwrap();
        let id_cancel = session.add_request(make_req("cancel", "a", 5)).unwrap();
        session.remove_sequence(id_cancel);
        assert_eq!(session.active_count(), 1);
        assert!(dropped.lock().unwrap().contains(&2));

        let step1 = session.step();
        match &step1[0].1 {
            StepOutput::Token(ev) => {
                assert_eq!(step1[0].0, id_utf8);
                assert_eq!(ev.text, "");
                assert!(!ev.is_final);
            }
            other => panic!("expected buffered empty token, got {other:?}"),
        }
        let step2 = session.step();
        match &step2[0].1 {
            StepOutput::Token(ev) => {
                assert_eq!(ev.text, "🦀");
                assert!(ev.is_final);
                assert_eq!(ev.finish_reason, Some(FinishReason::Length));
            }
            other => panic!("expected emoji final token, got {other:?}"),
        }
        assert_eq!(session.active_count(), 0);
    }

    #[test]
    fn run_batch_on_session_does_not_emit_when_cancelled_during_step_and_isolates_errors() {
        use std::sync::atomic::AtomicBool;

        struct CancellingModel {
            cancel_flag: Arc<AtomicBool>,
        }

        impl StepModel for CancellingModel {
            type KvCache = ();

            fn new_kv_cache(&self) -> Self::KvCache {}

            fn prefill(
                &self,
                _prompt_tokens: &[u32],
                _cache: &mut Self::KvCache,
            ) -> Result<Tensor, EngineError> {
                self.cancel_flag.store(true, Ordering::SeqCst);
                let mut logits = vec![-10.0f32; 16];
                logits[4] = 10.0;
                Tensor::from_vec(logits, (1, 16), &Device::Cpu)
                    .map_err(|e| EngineError::Inference(e.to_string()))
            }

            fn decode_batch(
                &self,
                _token_ids: &[u32],
                _caches: &mut [&mut Self::KvCache],
            ) -> Result<Tensor, EngineError> {
                unreachable!("decode should not run after cancellation")
            }
        }

        let cancelled = Arc::new(AtomicBool::new(false));
        let mut session = StepSession::new(
            CancellingModel {
                cancel_flag: Arc::clone(&cancelled),
            },
            FakeCodec,
            vec![15],
        );

        let req_ok = make_req("ok", "a", 5);
        let req_bad = make_req("bad", "", 5);
        let mut events_ok = Vec::new();
        let mut events_bad = Vec::new();
        let is_cancelled_ok = || cancelled.load(Ordering::SeqCst);
        let is_cancelled_bad = || false;
        let mut on_ok = |ev: TokenEvent| events_ok.push(ev);
        let mut on_bad = |ev: TokenEvent| events_bad.push(ev);

        let mut batch = [
            crate::BatchItem {
                request: &req_ok,
                is_cancelled: &is_cancelled_ok,
                on_token: &mut on_ok,
            },
            crate::BatchItem {
                request: &req_bad,
                is_cancelled: &is_cancelled_bad,
                on_token: &mut on_bad,
            },
        ];

        let results = run_batch_on_session(&mut session, &mut batch);
        assert_eq!(results.len(), 2);
        assert!(matches!(results[0], Ok(FinishReason::Cancelled)));
        assert!(matches!(results[1], Err(EngineError::Tokenization(_))));
        assert!(events_ok.is_empty());
        assert!(events_bad.is_empty());
        assert_eq!(session.active_count(), 0);
    }
}

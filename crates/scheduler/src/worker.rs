use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine::{
    BatchItem, ContinuousSession, EngineError, GenerationRequest, InferenceBackend, SequenceId,
    StepOutput, TokenEvent,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{ModelRegistry, ScheduledRequest, SchedulerConfig, SchedulerError};

/// RAII guard that keeps `llm_active_requests` balanced even on early returns or panics.
struct ActiveBatchGuard {
    count: usize,
}

impl ActiveBatchGuard {
    fn new(count: usize) -> Self {
        metrics::gauge!("llm_active_requests").increment(count as f64);
        Self { count }
    }
}

impl Drop for ActiveBatchGuard {
    fn drop(&mut self) {
        metrics::gauge!("llm_active_requests").decrement(self.count as f64);
    }
}

struct PreparedRequest {
    request: GenerationRequest,
    cancel: CancellationToken,
    token_tx: mpsc::Sender<Result<TokenEvent, SchedulerError>>,
    submitted_at: Instant,
}

struct ActiveContinuousRequest {
    request_id: String,
    cancel: CancellationToken,
    token_tx: mpsc::Sender<Result<TokenEvent, SchedulerError>>,
    submitted_at: Instant,
    last_token_at: Option<Instant>,
    _active_guard: ActiveBatchGuard,
}

fn record_token_metrics(
    event: &TokenEvent,
    submitted_at: Instant,
    last_token_at: &mut Option<Instant>,
) {
    if !event.is_stop_sentinel() {
        let now = Instant::now();
        match *last_token_at {
            None => {
                metrics::histogram!("llm_ttft_seconds")
                    .record(now.duration_since(submitted_at).as_secs_f64());
            }
            Some(prev) => {
                metrics::histogram!("llm_itl_seconds")
                    .record(now.duration_since(prev).as_secs_f64());
            }
        }
        *last_token_at = Some(now);
        metrics::counter!("llm_tokens_generated_total").increment(1);
    }
}

/// Background worker that consumes queued requests (in FIFO or dynamic-batching mode) and
/// runs synchronous model inference on Tokio's blocking thread pool.
pub struct SchedulerWorker;

impl SchedulerWorker {
    /// Spawn a FIFO (`max_batch_size = 1`) scheduler worker loop on the Tokio runtime.
    ///
    /// The worker drains all queued and in-flight requests once all
    /// [`crate::SchedulerHandle`] clones are dropped, then exits cleanly.
    pub fn spawn(
        rx: mpsc::Receiver<ScheduledRequest>,
        registry: Arc<ModelRegistry>,
    ) -> tokio::task::JoinHandle<()> {
        Self::spawn_with_config(
            rx,
            registry,
            SchedulerConfig {
                max_batch_size: 1,
                max_queue_delay_ms: 0,
                ..Default::default()
            },
        )
    }

    /// Spawn a scheduler worker configured with `max_batch_size` and `max_queue_delay_ms`.
    ///
    /// When `max_batch_size > 1`, the worker collects up to `max_batch_size` ready requests
    /// within `max_queue_delay_ms` and dispatches them together via
    /// [`InferenceBackend::generate_batch`].
    pub fn spawn_with_config(
        mut rx: mpsc::Receiver<ScheduledRequest>,
        registry: Arc<ModelRegistry>,
        config: SchedulerConfig,
    ) -> tokio::task::JoinHandle<()> {
        metrics::gauge!("llm_queue_depth").increment(0.0);
        metrics::gauge!("llm_active_requests").increment(0.0);

        let max_batch_size = config.max_batch_size.max(1);
        let max_queue_delay = Duration::from_millis(config.max_queue_delay_ms);
        let continuous_batching = config.continuous_batching;

        tokio::spawn(async move {
            if continuous_batching {
                Self::run_continuous_loop(&mut rx, &registry, max_batch_size).await;
            } else {
                while let Some((backend, batch)) =
                    Self::collect_batch(&mut rx, &registry, max_batch_size, max_queue_delay).await
                {
                    Self::process_batch(backend, batch).await;
                }
            }
            tracing::info!("scheduler worker drained and exited");
        })
    }

    async fn admit_continuous_request(
        backend: Arc<dyn InferenceBackend>,
        prepared: PreparedRequest,
        session: &mut Option<Box<dyn ContinuousSession>>,
        active: &mut HashMap<SequenceId, ActiveContinuousRequest>,
    ) {
        if session.is_none() {
            match backend.create_session() {
                Ok(Some(sess)) => *session = Some(sess),
                Ok(None) => {
                    let _ = prepared
                        .token_tx
                        .send(Err(SchedulerError::Engine(EngineError::Inference(
                            "backend does not support continuous batching".to_string(),
                        ))))
                        .await;
                    return;
                }
                Err(err) => {
                    let _ = prepared
                        .token_tx
                        .send(Err(SchedulerError::Engine(err)))
                        .await;
                    return;
                }
            }
        }

        let request_id = prepared.request.request_id.clone();
        match session
            .as_mut()
            .expect("session initialized")
            .add_request(prepared.request)
        {
            Ok(seq_id) => {
                active.insert(
                    seq_id,
                    ActiveContinuousRequest {
                        request_id,
                        cancel: prepared.cancel,
                        token_tx: prepared.token_tx,
                        submitted_at: prepared.submitted_at,
                        last_token_at: None,
                        _active_guard: ActiveBatchGuard::new(1),
                    },
                );
            }
            Err(err) => {
                let _ = prepared
                    .token_tx
                    .send(Err(SchedulerError::Engine(err)))
                    .await;
            }
        }
    }

    fn evict_continuous_sequence(
        seq_id: SequenceId,
        active: &mut HashMap<SequenceId, ActiveContinuousRequest>,
        session: &mut Option<Box<dyn ContinuousSession>>,
    ) {
        if let Some(req) = active.remove(&seq_id) {
            req.cancel.cancel();
        }
        if let Some(sess) = session.as_mut() {
            sess.remove_sequence(seq_id);
        }
    }

    async fn run_continuous_loop(
        rx: &mut mpsc::Receiver<ScheduledRequest>,
        registry: &ModelRegistry,
        max_batch_size: usize,
    ) {
        let mut session: Option<Box<dyn ContinuousSession>> = None;
        let mut active: HashMap<SequenceId, ActiveContinuousRequest> =
            HashMap::with_capacity(max_batch_size);
        let mut queue_closed = false;

        loop {
            // 1. Evict any cancelled or disconnected active sequences before the next step.
            let cancelled: Vec<SequenceId> = active
                .iter()
                .filter_map(|(&seq_id, req)| {
                    (req.cancel.is_cancelled() || req.token_tx.is_closed()).then_some(seq_id)
                })
                .collect();
            for seq_id in cancelled {
                Self::evict_continuous_sequence(seq_id, &mut active, &mut session);
            }

            // 2. If idle, wait asynchronously for the next request (or exit when drained).
            if active.is_empty() {
                if queue_closed {
                    break;
                }
                match rx.recv().await {
                    Some(scheduled) => {
                        if let Some((backend, prepared)) =
                            Self::prepare_request(scheduled, registry).await
                        {
                            Self::admit_continuous_request(
                                backend,
                                prepared,
                                &mut session,
                                &mut active,
                            )
                            .await;
                        }
                    }
                    None => break,
                }
            }

            // 3. Admit any ready queued requests up to `max_batch_size` without blocking.
            while active.len() < max_batch_size && !queue_closed {
                match rx.try_recv() {
                    Ok(scheduled) => {
                        if let Some((backend, prepared)) =
                            Self::prepare_request(scheduled, registry).await
                        {
                            Self::admit_continuous_request(
                                backend,
                                prepared,
                                &mut session,
                                &mut active,
                            )
                            .await;
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        queue_closed = true;
                        break;
                    }
                }
            }

            if active.is_empty() {
                continue;
            }

            // 4. Advance all active sequences by one iteration on the blocking thread pool.
            metrics::histogram!("llm_batch_size").record(active.len() as f64);
            let mut step_session = session.take().expect("active sequences imply session");
            let join_result = tokio::task::spawn_blocking(move || {
                let outputs = step_session.step();
                (step_session, outputs)
            })
            .await;

            match join_result {
                Ok((returned_session, outputs)) => {
                    session = Some(returned_session);
                    for (seq_id, output) in outputs {
                        let Some(req) = active.get_mut(&seq_id) else {
                            continue;
                        };

                        if req.cancel.is_cancelled() || req.token_tx.is_closed() {
                            Self::evict_continuous_sequence(seq_id, &mut active, &mut session);
                            continue;
                        }

                        match output {
                            StepOutput::Token(event) => {
                                record_token_metrics(
                                    &event,
                                    req.submitted_at,
                                    &mut req.last_token_at,
                                );
                                let is_final = event.is_final;
                                let send_failed = matches!(
                                    tokio::time::timeout(
                                        Duration::from_secs(2),
                                        req.token_tx.send(Ok(event)),
                                    )
                                    .await,
                                    Err(_) | Ok(Err(_))
                                );
                                if send_failed {
                                    Self::evict_continuous_sequence(
                                        seq_id,
                                        &mut active,
                                        &mut session,
                                    );
                                } else if is_final {
                                    active.remove(&seq_id);
                                }
                            }
                            StepOutput::Finished(_) => {
                                active.remove(&seq_id);
                            }
                            StepOutput::Error(err) => {
                                let _ = req.token_tx.send(Err(SchedulerError::Engine(err))).await;
                                active.remove(&seq_id);
                            }
                        }
                    }
                }
                Err(join_err) => {
                    // Session was lost to the panic; notify all active callers and leave
                    // `session = None` so subsequent requests initialize a fresh session.
                    for (_, req) in active.drain() {
                        tracing::error!(
                            request_id = %req.request_id,
                            error = %join_err,
                            "continuous inference step task failed"
                        );
                        let _ = req
                            .token_tx
                            .send(Err(SchedulerError::Engine(EngineError::Inference(
                                format!("inference worker panicked: {join_err}"),
                            ))))
                            .await;
                    }
                }
            }
        }
    }

    async fn prepare_request(
        scheduled: ScheduledRequest,
        registry: &ModelRegistry,
    ) -> Option<(Arc<dyn InferenceBackend>, PreparedRequest)> {
        let ScheduledRequest {
            request,
            cancel,
            token_tx,
            submitted_at,
            queue_guard,
        } = scheduled;
        drop(queue_guard);

        if cancel.is_cancelled() {
            tracing::debug!(request_id = %request.request_id, "skipping cancelled request");
            return None;
        }

        if token_tx.is_closed() {
            cancel.cancel();
            tracing::debug!(
                request_id = %request.request_id,
                "skipping request with disconnected client"
            );
            return None;
        }

        let backend = match registry.get(&request.model_name) {
            Ok(backend) => backend,
            Err(err) => {
                let _ = token_tx.send(Err(SchedulerError::Engine(err))).await;
                return None;
            }
        };

        Some((
            backend,
            PreparedRequest {
                request,
                cancel,
                token_tx,
                submitted_at,
            },
        ))
    }

    async fn collect_batch(
        rx: &mut mpsc::Receiver<ScheduledRequest>,
        registry: &ModelRegistry,
        max_batch_size: usize,
        max_queue_delay: Duration,
    ) -> Option<(Arc<dyn InferenceBackend>, Vec<PreparedRequest>)> {
        let (backend, first) = loop {
            let scheduled = rx.recv().await?;
            if let Some(prepared) = Self::prepare_request(scheduled, registry).await {
                break prepared;
            }
        };

        let mut batch = Vec::with_capacity(max_batch_size);
        batch.push(first);

        if max_batch_size <= 1 {
            return Some((backend, batch));
        }

        let deadline = tokio::time::Instant::now() + max_queue_delay;
        while batch.len() < max_batch_size {
            match rx.try_recv() {
                Ok(scheduled) => {
                    if let Some((next_backend, prepared)) =
                        Self::prepare_request(scheduled, registry).await
                    {
                        // Single-model registry guarantees all valid requests share one backend.
                        debug_assert_eq!(next_backend.model_name(), backend.model_name());
                        batch.push(prepared);
                    }
                    continue;
                }
                Err(mpsc::error::TryRecvError::Disconnected) => break,
                Err(mpsc::error::TryRecvError::Empty) => {}
            }

            if max_queue_delay.is_zero() || tokio::time::Instant::now() >= deadline {
                break;
            }

            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Some(scheduled)) => {
                    if let Some((next_backend, prepared)) =
                        Self::prepare_request(scheduled, registry).await
                    {
                        debug_assert_eq!(next_backend.model_name(), backend.model_name());
                        batch.push(prepared);
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }

        Some((backend, batch))
    }

    async fn process_batch(backend: Arc<dyn InferenceBackend>, batch: Vec<PreparedRequest>) {
        let batch_size = batch.len();
        let _active_guard = ActiveBatchGuard::new(batch_size);
        metrics::histogram!("llm_batch_size").record(batch_size as f64);

        let err_targets: Vec<(String, mpsc::Sender<Result<TokenEvent, SchedulerError>>)> = batch
            .iter()
            .map(|p| (p.request.request_id.clone(), p.token_tx.clone()))
            .collect();

        let join_result = tokio::task::spawn_blocking(move || {
            let cancel_fns: Vec<_> = batch
                .iter()
                .map(|item| {
                    let cancel = item.cancel.clone();
                    let tx = item.token_tx.clone();
                    move || {
                        if tx.is_closed() {
                            cancel.cancel();
                            true
                        } else {
                            cancel.is_cancelled()
                        }
                    }
                })
                .collect();

            let mut token_fns: Vec<_> = batch
                .iter()
                .map(|item| {
                    let cancel = item.cancel.clone();
                    let tx = item.token_tx.clone();
                    let submitted_at = item.submitted_at;
                    let mut last_token_at: Option<Instant> = None;
                    move |event: TokenEvent| {
                        record_token_metrics(&event, submitted_at, &mut last_token_at);

                        if tx.blocking_send(Ok(event)).is_err() {
                            cancel.cancel();
                        }
                    }
                })
                .collect();

            let mut batch_items: Vec<BatchItem<'_>> = batch
                .iter()
                .zip(cancel_fns.iter())
                .zip(token_fns.iter_mut())
                .map(|((item, is_cancelled), on_token)| BatchItem {
                    request: &item.request,
                    is_cancelled,
                    on_token,
                })
                .collect();

            let results = backend.generate_batch(&mut batch_items);
            for (item, res) in batch.iter().zip(results) {
                if let Err(err) = res {
                    let _ = item
                        .token_tx
                        .blocking_send(Err(SchedulerError::Engine(err)));
                }
            }
        })
        .await;

        if let Err(join_err) = join_result {
            for (request_id, err_tx) in err_targets {
                tracing::error!(
                    request_id = %request_id,
                    error = %join_err,
                    "inference blocking task failed"
                );
                let _ = err_tx
                    .send(Err(SchedulerError::Engine(engine::EngineError::Inference(
                        format!("inference worker panicked: {join_err}"),
                    ))))
                    .await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
    use tokio_util::sync::CancellationToken;

    use crate::{ModelRegistry, SchedulerConfig, SchedulerError, SchedulerHandle, SchedulerWorker};

    struct StubBackend {
        model_name: String,
        tokens: Vec<String>,
        generated_count: Arc<AtomicUsize>,
        seen_requests: Arc<Mutex<Vec<String>>>,
        fail_with: Option<String>,
        /// Optional gate triggered after emitting the first token of a request.
        after_first_token: Option<Arc<std::sync::Barrier>>,
    }

    impl StubBackend {
        fn new(model_name: &str, tokens: &[&str]) -> Self {
            Self {
                model_name: model_name.to_string(),
                tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
                generated_count: Arc::new(AtomicUsize::new(0)),
                seen_requests: Arc::new(Mutex::new(Vec::new())),
                fail_with: None,
                after_first_token: None,
            }
        }
    }

    impl InferenceBackend for StubBackend {
        fn model_name(&self) -> &str {
            &self.model_name
        }

        fn encode(&self, prompt: &str) -> Result<Vec<u32>, EngineError> {
            Ok(prompt.bytes().map(u32::from).collect())
        }

        fn decode(&self, token_ids: &[u32]) -> Result<String, EngineError> {
            let bytes: Vec<u8> = token_ids.iter().map(|&id| id as u8).collect();
            String::from_utf8(bytes).map_err(|e| EngineError::Tokenization(e.to_string()))
        }

        fn generate(
            &self,
            request: &GenerationRequest,
            is_cancelled: &(dyn Fn() -> bool + Sync),
            on_token: &mut dyn FnMut(TokenEvent),
        ) -> Result<FinishReason, EngineError> {
            self.seen_requests
                .lock()
                .expect("mutex poisoned")
                .push(request.request_id.clone());

            if let Some(msg) = &self.fail_with {
                return Err(EngineError::Inference(msg.clone()));
            }

            let limit = self.tokens.len().min(request.max_tokens);
            for (idx, text) in self.tokens.iter().take(limit).enumerate() {
                if is_cancelled() {
                    return Ok(FinishReason::Cancelled);
                }

                let is_final = idx + 1 == limit;
                on_token(TokenEvent {
                    token_id: idx as u32 + 1,
                    text: text.clone(),
                    is_final,
                    finish_reason: if is_final {
                        Some(FinishReason::Stop)
                    } else {
                        None
                    },
                });
                self.generated_count.fetch_add(1, Ordering::SeqCst);

                if idx == 0 {
                    if let Some(barrier) = &self.after_first_token {
                        barrier.wait();
                    }
                }
            }

            Ok(FinishReason::Stop)
        }
    }

    fn make_request(id: &str, model_name: &str, max_tokens: usize) -> GenerationRequest {
        GenerationRequest {
            request_id: id.to_string(),
            model_name: model_name.to_string(),
            prompt: "hello".to_string(),
            max_tokens,
            temperature: 0.0,
        }
    }

    #[test]
    fn registry_exposes_model_name() {
        let backend = Arc::new(StubBackend::new("Qwen2.5-0.5B-Instruct", &[]));
        let registry = ModelRegistry::new(backend);
        assert_eq!(registry.model_name(), "Qwen2.5-0.5B-Instruct");
        assert!(registry.is_ready("Qwen2.5-0.5B-Instruct"));
        assert!(!registry.is_ready("other-model"));
    }

    #[tokio::test]
    async fn streams_tokens_end_to_end_in_fifo_order() {
        let backend = Arc::new(StubBackend::new("qwen-test", &["Hello", " ", "world"]));
        let seen = Arc::clone(&backend.seen_requests);
        let registry = Arc::new(ModelRegistry::new(backend));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let mut rx1 = handle
            .submit(
                make_request("req-1", "qwen-test", 3),
                CancellationToken::new(),
            )
            .unwrap();
        let mut rx2 = handle
            .submit(
                make_request("req-2", "qwen-test", 2),
                CancellationToken::new(),
            )
            .unwrap();

        let mut events1 = Vec::new();
        while let Some(item) = rx1.recv().await {
            events1.push(item.unwrap());
        }
        assert_eq!(events1.len(), 3);
        assert_eq!(
            events1.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["Hello", " ", "world"]
        );
        assert!(!events1[0].is_final);
        assert!(events1[2].is_final);
        assert_eq!(events1[2].finish_reason, Some(FinishReason::Stop));

        let mut events2 = Vec::new();
        while let Some(item) = rx2.recv().await {
            events2.push(item.unwrap());
        }
        assert_eq!(events2.len(), 2);
        assert_eq!(
            events2.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["Hello", " "]
        );

        assert_eq!(*seen.lock().unwrap(), vec!["req-1", "req-2"]);

        drop(handle);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn unknown_model_returns_model_not_found_error() {
        let backend = Arc::new(StubBackend::new("qwen-test", &["ok"]));
        let registry = Arc::new(ModelRegistry::new(backend));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let mut bad_rx = handle
            .submit(
                make_request("req-bad", "missing-model", 4),
                CancellationToken::new(),
            )
            .unwrap();

        let err = bad_rx
            .recv()
            .await
            .expect("expected error item")
            .expect_err("expected EngineError::ModelNotFound");
        assert!(matches!(
            err,
            SchedulerError::Engine(EngineError::ModelNotFound(ref name)) if name == "missing-model"
        ));
        assert!(bad_rx.recv().await.is_none());

        // Worker remains healthy and processes subsequent valid requests.
        let mut good_rx = handle
            .submit(
                make_request("req-good", "qwen-test", 1),
                CancellationToken::new(),
            )
            .unwrap();
        let ev = good_rx.recv().await.unwrap().unwrap();
        assert_eq!(ev.text, "ok");

        drop(handle);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn inference_error_is_forwarded_to_client() {
        let mut stub = StubBackend::new("qwen-test", &["unused"]);
        stub.fail_with = Some("oom".to_string());
        let registry = Arc::new(ModelRegistry::new(Arc::new(stub)));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let mut token_rx = handle
            .submit(
                make_request("req-err", "qwen-test", 4),
                CancellationToken::new(),
            )
            .unwrap();

        let err = token_rx
            .recv()
            .await
            .expect("expected error item")
            .expect_err("expected EngineError::Inference");
        assert!(matches!(
            err,
            SchedulerError::Engine(EngineError::Inference(ref msg)) if msg == "oom"
        ));

        drop(handle);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn pre_cancelled_request_skips_inference() {
        let backend = Arc::new(StubBackend::new("qwen-test", &["a", "b", "c"]));
        let count = Arc::clone(&backend.generated_count);
        let registry = Arc::new(ModelRegistry::new(backend));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let cancel = CancellationToken::new();
        cancel.cancel();

        let mut token_rx = handle
            .submit(make_request("req-cancel", "qwen-test", 3), cancel)
            .unwrap();
        assert!(token_rx.recv().await.is_none());

        drop(handle);
        worker.await.unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn cancel_token_stops_generation_mid_stream() {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut stub = StubBackend::new("qwen-test", &["t1", "t2", "t3", "t4"]);
        stub.after_first_token = Some(Arc::clone(&barrier));
        let count = Arc::clone(&stub.generated_count);
        let registry = Arc::new(ModelRegistry::new(Arc::new(stub)));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let cancel = CancellationToken::new();
        let mut token_rx = handle
            .submit(
                make_request("req-mid-cancel", "qwen-test", 4),
                cancel.clone(),
            )
            .unwrap();

        let first = token_rx.recv().await.unwrap().unwrap();
        assert_eq!(first.text, "t1");

        // Cancel before releasing the barrier so the next step observes cancellation.
        cancel.cancel();
        barrier.wait();

        assert!(token_rx.recv().await.is_none());

        drop(handle);
        worker.await.unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn dropping_receiver_cancels_generation_immediately() {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut stub = StubBackend::new("qwen-test", &["t1", "t2", "t3", "t4"]);
        stub.after_first_token = Some(Arc::clone(&barrier));
        let count = Arc::clone(&stub.generated_count);
        let registry = Arc::new(ModelRegistry::new(Arc::new(stub)));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let cancel = CancellationToken::new();
        let mut token_rx = handle
            .submit(make_request("req-drop-rx", "qwen-test", 4), cancel.clone())
            .unwrap();

        let first = token_rx.recv().await.unwrap().unwrap();
        assert_eq!(first.text, "t1");

        // Simulate client disconnect by dropping token_rx, then let backend advance.
        drop(token_rx);
        barrier.wait();

        drop(handle);
        worker.await.unwrap();

        assert!(cancel.is_cancelled());
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn graceful_drain_completes_inflight_and_queued_requests() {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut stub = StubBackend::new("qwen-test", &["a", "b"]);
        stub.after_first_token = Some(Arc::clone(&barrier));
        let registry = Arc::new(ModelRegistry::new(Arc::new(stub)));

        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let mut rx1 = handle
            .submit(
                make_request("req-1", "qwen-test", 2),
                CancellationToken::new(),
            )
            .unwrap();
        let mut rx2 = handle
            .submit(
                make_request("req-2", "qwen-test", 2),
                CancellationToken::new(),
            )
            .unwrap();

        // Wait until req-1 is in-flight and paused after its first token.
        let r1_t1 = rx1.recv().await.unwrap().unwrap();
        assert_eq!(r1_t1.text, "a");

        // Initiate graceful shutdown by dropping all SchedulerHandle clones.
        drop(handle);

        // Release req-1 so it finishes its second token.
        barrier.wait();
        let r1_t2 = rx1.recv().await.unwrap().unwrap();
        assert_eq!(r1_t2.text, "b");
        assert!(rx1.recv().await.is_none());

        // Queued req-2 must also drain completely before worker exits.
        let r2_t1 = rx2.recv().await.unwrap().unwrap();
        assert_eq!(r2_t1.text, "a");
        barrier.wait();
        let r2_t2 = rx2.recv().await.unwrap().unwrap();
        assert_eq!(r2_t2.text, "b");
        assert!(rx2.recv().await.is_none());

        worker.await.unwrap();
    }

    #[tokio::test]
    async fn blocking_task_panic_forwards_error_to_client() {
        struct PanicBackend;

        impl InferenceBackend for PanicBackend {
            fn model_name(&self) -> &str {
                "panic-model"
            }

            fn encode(&self, _prompt: &str) -> Result<Vec<u32>, EngineError> {
                Ok(vec![1])
            }

            fn decode(&self, _token_ids: &[u32]) -> Result<String, EngineError> {
                Ok(String::new())
            }

            fn generate(
                &self,
                _request: &GenerationRequest,
                _is_cancelled: &(dyn Fn() -> bool + Sync),
                _on_token: &mut dyn FnMut(TokenEvent),
            ) -> Result<FinishReason, EngineError> {
                panic!("simulated backend panic");
            }
        }

        let registry = Arc::new(ModelRegistry::new(Arc::new(PanicBackend)));
        let (handle, rx) = SchedulerHandle::new(&SchedulerConfig::default());
        let worker = SchedulerWorker::spawn(rx, registry);

        let mut token_rx = handle
            .submit(
                make_request("req-panic", "panic-model", 4),
                CancellationToken::new(),
            )
            .unwrap();

        let err = token_rx
            .recv()
            .await
            .expect("expected panic error item")
            .expect_err("expected SchedulerError::Engine");
        assert!(matches!(
            err,
            SchedulerError::Engine(EngineError::Inference(ref msg)) if msg.contains("panicked")
        ));

        drop(handle);
        worker.await.unwrap();
    }
}

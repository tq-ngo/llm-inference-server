use std::sync::Arc;
use std::time::Instant;

use engine::FinishReason;
use tokio::sync::mpsc;

use crate::{ModelRegistry, ScheduledRequest, SchedulerError};

/// RAII guard that keeps `llm_active_requests` balanced even on early returns or panics.
struct ActiveRequestGuard;

impl ActiveRequestGuard {
    fn new() -> Self {
        metrics::gauge!("llm_active_requests").increment(1.0);
        Self
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        metrics::gauge!("llm_active_requests").decrement(1.0);
    }
}

/// Background worker that consumes queued requests in FIFO order and runs
/// synchronous model inference on Tokio's blocking thread pool.
pub struct SchedulerWorker;

impl SchedulerWorker {
    /// Spawn the FIFO scheduler worker loop on the Tokio runtime.
    ///
    /// The worker drains all queued and in-flight requests once all
    /// [`crate::SchedulerHandle`] clones are dropped, then exits cleanly.
    pub fn spawn(
        mut rx: mpsc::Receiver<ScheduledRequest>,
        registry: Arc<ModelRegistry>,
    ) -> tokio::task::JoinHandle<()> {
        metrics::gauge!("llm_queue_depth").increment(0.0);
        metrics::gauge!("llm_active_requests").increment(0.0);

        tokio::spawn(async move {
            while let Some(scheduled) = rx.recv().await {
                metrics::gauge!("llm_queue_depth").decrement(1.0);
                Self::process_request(scheduled, &registry).await;
            }
            tracing::info!("scheduler worker drained and exited");
        })
    }

    async fn process_request(scheduled: ScheduledRequest, registry: &ModelRegistry) {
        let ScheduledRequest {
            request,
            cancel,
            token_tx,
            submitted_at,
        } = scheduled;

        if cancel.is_cancelled() {
            tracing::debug!(request_id = %request.request_id, "skipping cancelled request");
            return;
        }

        if token_tx.is_closed() {
            cancel.cancel();
            tracing::debug!(
                request_id = %request.request_id,
                "skipping request with disconnected client"
            );
            return;
        }

        let backend = match registry.get(&request.model_name) {
            Ok(backend) => backend,
            Err(err) => {
                let _ = token_tx.send(Err(SchedulerError::Engine(err))).await;
                return;
            }
        };

        let _active_guard = ActiveRequestGuard::new();
        metrics::histogram!("llm_batch_size").record(1.0);

        let request_id = request.request_id.clone();
        let err_tx = token_tx.clone();
        let join_result = tokio::task::spawn_blocking(move || {
            let is_cancelled = || {
                if token_tx.is_closed() {
                    cancel.cancel();
                    true
                } else {
                    cancel.is_cancelled()
                }
            };

            let mut last_token_at: Option<Instant> = None;
            let mut on_token = |event: engine::TokenEvent| {
                let is_stop_sentinel = event.is_final
                    && event.text.is_empty()
                    && event.finish_reason == Some(FinishReason::Stop);
                if !is_stop_sentinel {
                    let now = Instant::now();
                    match last_token_at {
                        None => {
                            metrics::histogram!("llm_ttft_seconds")
                                .record(now.duration_since(submitted_at).as_secs_f64());
                        }
                        Some(prev) => {
                            metrics::histogram!("llm_itl_seconds")
                                .record(now.duration_since(prev).as_secs_f64());
                        }
                    }
                    last_token_at = Some(now);
                    metrics::counter!("llm_tokens_generated_total").increment(1);
                }

                if token_tx.blocking_send(Ok(event)).is_err() {
                    cancel.cancel();
                }
            };

            if let Err(err) = backend.generate(&request, &is_cancelled, &mut on_token) {
                let _ = token_tx.blocking_send(Err(SchedulerError::Engine(err)));
            }
        })
        .await;

        if let Err(join_err) = join_result {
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
    use tokio_util::sync::CancellationToken;

    use crate::{
        ModelRegistry, SchedulerConfig, SchedulerError, SchedulerHandle, SchedulerWorker,
    };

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
            .submit(make_request("req-1", "qwen-test", 3), CancellationToken::new())
            .unwrap();
        let mut rx2 = handle
            .submit(make_request("req-2", "qwen-test", 2), CancellationToken::new())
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
            .submit(make_request("req-good", "qwen-test", 1), CancellationToken::new())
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
            .submit(make_request("req-err", "qwen-test", 4), CancellationToken::new())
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
            .submit(make_request("req-mid-cancel", "qwen-test", 4), cancel.clone())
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
            .submit(make_request("req-1", "qwen-test", 2), CancellationToken::new())
            .unwrap();
        let mut rx2 = handle
            .submit(make_request("req-2", "qwen-test", 2), CancellationToken::new())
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

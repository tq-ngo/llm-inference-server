use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use engine::{
    ContinuousSession, EngineError, FinishReason, GenerationRequest, InferenceBackend, SequenceId,
    StepOutput, TokenEvent,
};
use scheduler::{ModelLoader, ModelRegistry, ModelState, SchedulerConfig, SchedulerError};
use tokio_util::sync::CancellationToken;

struct TaggedBackend {
    model_name: String,
    tokens: Vec<String>,
}

impl TaggedBackend {
    fn new(model_name: &str, tokens: &[&str]) -> Self {
        Self {
            model_name: model_name.to_string(),
            tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

impl InferenceBackend for TaggedBackend {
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
        let limit = self.tokens.len().min(request.max_tokens);
        for (idx, text) in self.tokens.iter().take(limit).enumerate() {
            if is_cancelled() {
                return Ok(FinishReason::Cancelled);
            }
            let is_final = idx + 1 == limit;
            on_token(TokenEvent {
                token_id: idx as u32 + 1,
                text: format!("{}:{text}", self.model_name),
                is_final,
                finish_reason: if is_final {
                    Some(FinishReason::Stop)
                } else {
                    None
                },
            });
        }
        Ok(FinishReason::Stop)
    }
}

fn make_request(id: &str, model_name: &str, max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        request_id: id.to_string(),
        model_name: model_name.to_string(),
        prompt: "hi".to_string(),
        max_tokens,
        temperature: 0.0,
    }
}

#[tokio::test]
async fn routes_requests_across_multiple_registered_models() {
    let registry = ModelRegistry::new(SchedulerConfig {
        max_queue_size: 8,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    });

    registry
        .register(Arc::new(TaggedBackend::new("model-a", &["alpha", "1"])))
        .unwrap();
    registry
        .register(Arc::new(TaggedBackend::new("model-b", &["beta", "2"])))
        .unwrap();

    assert!(registry.is_ready("model-a"));
    assert!(registry.is_ready("model-b"));
    assert!(!registry.is_ready("model-c"));

    let listed = registry.list_models();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].model_name, "model-a");
    assert_eq!(listed[0].state, ModelState::Ready);
    assert_eq!(listed[1].model_name, "model-b");
    assert_eq!(listed[1].state, ModelState::Ready);

    let mut rx_a = registry
        .submit(make_request("r1", "model-a", 2), CancellationToken::new())
        .unwrap();
    let mut rx_b = registry
        .submit(make_request("r2", "model-b", 2), CancellationToken::new())
        .unwrap();

    let missing = registry.submit(make_request("r3", "model-c", 2), CancellationToken::new());
    assert!(matches!(
        missing,
        Err(SchedulerError::Engine(EngineError::ModelNotFound(ref name))) if name == "model-c"
    ));

    let mut out_a = Vec::new();
    while let Some(ev) = rx_a.recv().await {
        out_a.push(ev.unwrap().text);
    }
    let mut out_b = Vec::new();
    while let Some(ev) = rx_b.recv().await {
        out_b.push(ev.unwrap().text);
    }

    assert_eq!(out_a, vec!["model-a:alpha", "model-a:1"]);
    assert_eq!(out_b, vec!["model-b:beta", "model-b:2"]);

    registry.shutdown().await;
}

struct BlockingBackend {
    model_name: String,
    entered: Arc<Barrier>,
    release: Arc<Barrier>,
    dropped: Arc<AtomicBool>,
}

impl Drop for BlockingBackend {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for BlockingBackend {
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
        _request: &GenerationRequest,
        _is_cancelled: &(dyn Fn() -> bool + Sync),
        on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        self.entered.wait();
        on_token(TokenEvent {
            token_id: 1,
            text: "part1".into(),
            is_final: false,
            finish_reason: None,
        });
        self.release.wait();
        on_token(TokenEvent {
            token_id: 2,
            text: "part2".into(),
            is_final: true,
            finish_reason: Some(FinishReason::Stop),
        });
        Ok(FinishReason::Stop)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn isolates_queue_backpressure_per_model() {
    let registry = ModelRegistry::new(SchedulerConfig {
        max_queue_size: 1,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    });

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let dropped = Arc::new(AtomicBool::new(false));
    registry
        .register(Arc::new(BlockingBackend {
            model_name: "model-a".into(),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            dropped,
        }))
        .unwrap();
    registry
        .register(Arc::new(TaggedBackend::new("model-b", &["fast"])))
        .unwrap();

    // Start one in-flight request on model-a and wait until it is executing.
    let mut rx_a1 = registry
        .submit(make_request("a1", "model-a", 2), CancellationToken::new())
        .unwrap();
    entered.wait();
    assert_eq!(rx_a1.recv().await.unwrap().unwrap().text, "part1");

    // Fill model-a's 1-slot bounded queue; next request to model-a hits QueueFull.
    let mut rx_a2 = registry
        .submit(make_request("a2", "model-a", 2), CancellationToken::new())
        .unwrap();
    let overflow = registry.submit(make_request("a3", "model-a", 2), CancellationToken::new());
    assert!(matches!(overflow, Err(SchedulerError::QueueFull)));

    // Meanwhile model-b continues serving with zero interference.
    let mut rx_b = registry
        .submit(make_request("b1", "model-b", 1), CancellationToken::new())
        .unwrap();
    assert_eq!(rx_b.recv().await.unwrap().unwrap().text, "model-b:fast");
    assert!(rx_b.recv().await.is_none());

    // Release both model-a requests so shutdown drains cleanly.
    release.wait();
    assert_eq!(rx_a1.recv().await.unwrap().unwrap().text, "part2");
    entered.wait();
    assert_eq!(rx_a2.recv().await.unwrap().unwrap().text, "part1");
    release.wait();
    assert_eq!(rx_a2.recv().await.unwrap().unwrap().text, "part2");

    registry.shutdown().await;
}

struct IsolatedContinuousSession {
    model_name: String,
    next_id: u64,
    active: BTreeMap<SequenceId, (String, usize, usize)>,
    seen_models: Arc<Mutex<Vec<String>>>,
}

impl ContinuousSession for IsolatedContinuousSession {
    fn add_request(&mut self, request: GenerationRequest) -> Result<SequenceId, EngineError> {
        self.seen_models.lock().unwrap().push(request.model_name);
        let id = SequenceId(self.next_id);
        self.next_id += 1;
        self.active
            .insert(id, (request.request_id, 0, request.max_tokens));
        Ok(id)
    }

    fn remove_sequence(&mut self, id: SequenceId) {
        self.active.remove(&id);
    }

    fn active_count(&self) -> usize {
        self.active.len()
    }

    fn step(&mut self) -> Vec<(SequenceId, StepOutput)> {
        let mut out = Vec::new();
        let mut done = Vec::new();
        for (&id, (req_id, emitted, max_tokens)) in &mut self.active {
            *emitted += 1;
            let is_final = *emitted >= *max_tokens;
            out.push((
                id,
                StepOutput::Token(TokenEvent {
                    token_id: *emitted as u32,
                    text: format!("{}:{req_id}:{emitted}", self.model_name),
                    is_final,
                    finish_reason: if is_final {
                        Some(FinishReason::Length)
                    } else {
                        None
                    },
                }),
            ));
            if is_final {
                done.push(id);
            }
        }
        for id in done {
            self.active.remove(&id);
        }
        out
    }
}

struct IsolatedContinuousBackend {
    model_name: String,
    sessions_created: Arc<AtomicUsize>,
    seen_models: Arc<Mutex<Vec<String>>>,
}

impl IsolatedContinuousBackend {
    fn new(model_name: &str) -> Self {
        Self {
            model_name: model_name.to_string(),
            sessions_created: Arc::new(AtomicUsize::new(0)),
            seen_models: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl InferenceBackend for IsolatedContinuousBackend {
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
        _request: &GenerationRequest,
        _is_cancelled: &(dyn Fn() -> bool + Sync),
        _on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        unreachable!("continuous mode uses create_session")
    }

    fn create_session(&self) -> Result<Option<Box<dyn ContinuousSession>>, EngineError> {
        self.sessions_created.fetch_add(1, Ordering::SeqCst);
        Ok(Some(Box::new(IsolatedContinuousSession {
            model_name: self.model_name.clone(),
            next_id: 1,
            active: BTreeMap::new(),
            seen_models: Arc::clone(&self.seen_models),
        })))
    }
}

#[tokio::test]
async fn maintains_independent_continuous_sessions_per_model() {
    let registry = ModelRegistry::new(SchedulerConfig {
        max_queue_size: 8,
        max_batch_size: 2,
        max_queue_delay_ms: 0,
        continuous_batching: true,
    });

    let backend_a = Arc::new(IsolatedContinuousBackend::new("cont-a"));
    let backend_b = Arc::new(IsolatedContinuousBackend::new("cont-b"));
    let seen_a = Arc::clone(&backend_a.seen_models);
    let seen_b = Arc::clone(&backend_b.seen_models);
    let sessions_a = Arc::clone(&backend_a.sessions_created);
    let sessions_b = Arc::clone(&backend_b.sessions_created);

    registry.register(backend_a).unwrap();
    registry.register(backend_b).unwrap();

    let mut rx_a = registry
        .submit(make_request("ra", "cont-a", 2), CancellationToken::new())
        .unwrap();
    let mut rx_b = registry
        .submit(make_request("rb", "cont-b", 2), CancellationToken::new())
        .unwrap();

    let mut out_a = Vec::new();
    while let Some(ev) = rx_a.recv().await {
        out_a.push(ev.unwrap().text);
    }
    let mut out_b = Vec::new();
    while let Some(ev) = rx_b.recv().await {
        out_b.push(ev.unwrap().text);
    }

    registry.shutdown().await;

    assert_eq!(out_a, vec!["cont-a:ra:1", "cont-a:ra:2"]);
    assert_eq!(out_b, vec!["cont-b:rb:1", "cont-b:rb:2"]);
    assert_eq!(sessions_a.load(Ordering::SeqCst), 1);
    assert_eq!(sessions_b.load(Ordering::SeqCst), 1);
    assert_eq!(*seen_a.lock().unwrap(), vec!["cont-a"]);
    assert_eq!(*seen_b.lock().unwrap(), vec!["cont-b"]);
}

type LoadFn = dyn Fn(&str, &str) -> Result<Arc<dyn InferenceBackend>, EngineError> + Send + Sync;

struct ClosureLoader {
    load_fn: Box<LoadFn>,
}

impl ModelLoader for ClosureLoader {
    fn load(
        &self,
        model_name: &str,
        source: &str,
    ) -> Result<Arc<dyn InferenceBackend>, EngineError> {
        (self.load_fn)(model_name, source)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dynamically_loads_and_unloads_with_graceful_drain() {
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let dropped = Arc::new(AtomicBool::new(false));

    let entered_c = Arc::clone(&entered);
    let release_c = Arc::clone(&release);
    let dropped_c = Arc::clone(&dropped);
    let loader = Arc::new(ClosureLoader {
        load_fn: Box::new(move |model_name, source| {
            assert_eq!(source, "org/model-v1");
            Ok(Arc::new(BlockingBackend {
                model_name: model_name.to_string(),
                entered: Arc::clone(&entered_c),
                release: Arc::clone(&release_c),
                dropped: Arc::clone(&dropped_c),
            }))
        }),
    });

    let registry = Arc::new(ModelRegistry::with_loader(
        SchedulerConfig {
            max_queue_size: 4,
            max_batch_size: 1,
            max_queue_delay_ms: 0,
            continuous_batching: false,
        },
        loader,
    ));

    let loaded_name = registry
        .load_model(Some("alias-v1".into()), "org/model-v1".into())
        .await
        .unwrap();
    assert_eq!(loaded_name, "alias-v1");
    assert!(registry.is_ready("alias-v1"));

    // Start an in-flight request and wait until it enters generate().
    let mut rx = registry
        .submit(make_request("r1", "alias-v1", 2), CancellationToken::new())
        .unwrap();
    entered.wait();
    assert_eq!(rx.recv().await.unwrap().unwrap().text, "part1");

    // Begin unloading while r1 is still in-flight.
    let reg_unload = Arc::clone(&registry);
    let unload_task = tokio::spawn(async move { reg_unload.unload_model("alias-v1").await });

    // Poll until the model disappears from routing (happens immediately before drain).
    while registry.is_ready("alias-v1") {
        tokio::task::yield_now().await;
    }

    // New requests are rejected immediately while r1 drains.
    let rejected = registry.submit(make_request("r2", "alias-v1", 1), CancellationToken::new());
    assert!(matches!(
        rejected,
        Err(SchedulerError::Engine(EngineError::ModelNotFound(ref n))) if n == "alias-v1"
    ));

    // Release r1 and verify it completes cleanly and unload drops the backend.
    release.wait();
    assert_eq!(rx.recv().await.unwrap().unwrap().text, "part2");
    assert!(rx.recv().await.is_none());

    unload_task.await.unwrap().unwrap();
    assert!(
        dropped.load(Ordering::SeqCst),
        "backend Arc should be dropped once worker drains"
    );

    // Unloading again returns ModelNotFound.
    let second_unload = registry.unload_model("alias-v1").await;
    assert!(matches!(
        second_unload,
        Err(SchedulerError::Engine(EngineError::ModelNotFound(_)))
    ));

    registry.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn guards_against_duplicate_concurrent_and_failed_loads() {
    // Registry without a loader returns LoaderUnavailable.
    let no_loader = ModelRegistry::new(SchedulerConfig::default());
    let err = no_loader
        .load_model(None, "org/model".into())
        .await
        .unwrap_err();
    assert!(matches!(err, SchedulerError::LoaderUnavailable));

    // Loader that pauses on first call (to test concurrent load), fails on second, succeeds on third.
    let load_entered = Arc::new(Barrier::new(2));
    let load_release = Arc::new(Barrier::new(2));
    let attempt = Arc::new(AtomicUsize::new(0));

    let entered_c = Arc::clone(&load_entered);
    let release_c = Arc::clone(&load_release);
    let attempt_c = Arc::clone(&attempt);
    let loader = Arc::new(ClosureLoader {
        load_fn: Box::new(move |model_name, _source| {
            let n = attempt_c.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                entered_c.wait();
                release_c.wait();
                return Err(EngineError::Inference("transient download failure".into()));
            }
            Ok(Arc::new(TaggedBackend::new(model_name, &["ok"])))
        }),
    });

    let registry = Arc::new(ModelRegistry::with_loader(
        SchedulerConfig::default(),
        loader,
    ));

    // Start first load (will pause inside loader).
    let reg1 = Arc::clone(&registry);
    let first_load =
        tokio::spawn(async move { reg1.load_model(None, "org/retry-model".into()).await });
    load_entered.wait();

    // While loading, list_models reports Loading, concurrent load returns ModelLoading,
    // and unload returns ModelLoading.
    let statuses = registry.list_models();
    assert_eq!(statuses.len(), 1);
    assert_eq!(statuses[0].model_name, "org/retry-model");
    assert_eq!(statuses[0].state, ModelState::Loading);

    let dup_loading = registry
        .load_model(None, "org/retry-model".into())
        .await
        .unwrap_err();
    assert!(matches!(dup_loading, SchedulerError::ModelLoading(_)));

    let unload_loading = registry.unload_model("org/retry-model").await.unwrap_err();
    assert!(matches!(unload_loading, SchedulerError::ModelLoading(_)));

    // Release first load -> fails -> Loading entry must be rolled back!
    load_release.wait();
    let first_err = first_load.await.unwrap().unwrap_err();
    assert!(matches!(
        first_err,
        SchedulerError::Engine(EngineError::Inference(_))
    ));
    assert!(registry.list_models().is_empty());

    // Retry now succeeds, and loading a duplicate after Ready returns ModelAlreadyLoaded.
    let loaded = registry
        .load_model(None, "org/retry-model".into())
        .await
        .unwrap();
    assert_eq!(loaded, "org/retry-model");

    let dup_ready = registry
        .load_model(None, "org/retry-model".into())
        .await
        .unwrap_err();
    assert!(matches!(dup_ready, SchedulerError::ModelAlreadyLoaded(_)));

    // Empty source is rejected as InvalidModelSpec.
    let empty_err = registry.load_model(None, "   ".into()).await.unwrap_err();
    assert!(matches!(empty_err, SchedulerError::InvalidModelSpec(_)));

    registry.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rolls_back_loading_state_on_panic_and_future_cancellation() {
    let cancel_entered = Arc::new(Barrier::new(2));
    let cancel_release = Arc::new(Barrier::new(2));
    let entered_c = Arc::clone(&cancel_entered);
    let release_c = Arc::clone(&cancel_release);

    let loader = Arc::new(ClosureLoader {
        load_fn: Box::new(move |model_name, source| {
            if source == "panic-src" {
                panic!("simulated loader panic");
            }
            if source == "slow-src" {
                entered_c.wait();
                release_c.wait();
            }
            Ok(Arc::new(TaggedBackend::new(model_name, &["ok"])))
        }),
    });
    let registry = Arc::new(ModelRegistry::with_loader(
        SchedulerConfig::default(),
        loader,
    ));

    // 1. Loader panic rolls back Loading placeholder cleanly.
    let panic_err = registry
        .load_model(Some("panic-model".into()), "panic-src".into())
        .await
        .unwrap_err();
    assert!(matches!(
        panic_err,
        SchedulerError::Engine(EngineError::Inference(ref msg)) if msg.contains("panicked")
    ));
    assert!(registry.list_models().is_empty());

    // 2. Aborting/cancelling load_model mid-flight rolls back Loading placeholder via RAII Drop.
    let reg_slow = Arc::clone(&registry);
    let handle = tokio::spawn(async move {
        reg_slow
            .load_model(Some("slow-model".into()), "slow-src".into())
            .await
    });
    cancel_entered.wait();
    handle.abort();
    let _ = handle.await;
    assert!(
        registry.list_models().is_empty(),
        "LoadingGuard must remove Loading placeholder when load_model future is cancelled"
    );

    // Release the background blocking thread cleanly and verify the model name can be loaded now.
    cancel_release.wait();
    let loaded = registry
        .load_model(Some("slow-model".into()), "fast-src".into())
        .await
        .unwrap();
    assert_eq!(loaded, "slow-model");

    registry.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unloading_blocks_duplicate_reload_and_shutdown_awaits_draining_workers() {
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let dropped = Arc::new(AtomicBool::new(false));

    let loader = Arc::new(ClosureLoader {
        load_fn: Box::new(|model_name, _source| {
            Ok(Arc::new(TaggedBackend::new(model_name, &["ok"])))
        }),
    });
    let registry = Arc::new(ModelRegistry::with_loader(
        SchedulerConfig {
            max_queue_size: 4,
            max_batch_size: 1,
            max_queue_delay_ms: 0,
            continuous_batching: false,
        },
        loader,
    ));

    registry
        .register(Arc::new(BlockingBackend {
            model_name: "drain-model".into(),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            dropped: Arc::clone(&dropped),
        }))
        .unwrap();

    // Hold a request in-flight inside generate().
    let mut rx = registry
        .submit(
            make_request("r1", "drain-model", 2),
            CancellationToken::new(),
        )
        .unwrap();
    entered.wait();
    assert_eq!(rx.recv().await.unwrap().unwrap().text, "part1");

    // Start unload_model, then cancel/abort the caller's unload future mid-drain.
    let reg_u = Arc::clone(&registry);
    let unload_handle = tokio::spawn(async move { reg_u.unload_model("drain-model").await });
    while registry.is_ready("drain-model") {
        tokio::task::yield_now().await;
    }
    unload_handle.abort();
    let _ = unload_handle.await;

    // While still draining: list_models reports Unloading, duplicate reload returns ModelUnloading,
    // and weights are still resident.
    let listed = registry.list_models();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].state, ModelState::Unloading);
    assert!(!dropped.load(Ordering::SeqCst));

    let reload_err = registry
        .load_model(Some("drain-model".into()), "any".into())
        .await
        .unwrap_err();
    assert!(matches!(reload_err, SchedulerError::ModelUnloading(_)));

    // Start shutdown() while the cancelled unload is still draining; shutdown must wait for it.
    let reg_sd = Arc::clone(&registry);
    let shutdown_task = tokio::spawn(async move { reg_sd.shutdown().await });

    // Once shutdown begins, unload_model returns ShuttingDown.
    while !matches!(
        registry.unload_model("other").await,
        Err(SchedulerError::ShuttingDown)
    ) {
        tokio::task::yield_now().await;
    }

    assert!(!shutdown_task.is_finished());

    // Release the in-flight request -> drain finishes -> backend drops -> shutdown completes.
    release.wait();
    assert_eq!(rx.recv().await.unwrap().unwrap().text, "part2");
    assert!(rx.recv().await.is_none());

    shutdown_task.await.unwrap();
    assert!(dropped.load(Ordering::SeqCst));
    assert!(registry.list_models().is_empty());
}

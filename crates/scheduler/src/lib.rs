mod worker;

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use engine::{EngineError, GenerationRequest, InferenceBackend, TokenEvent};
use thiserror::Error;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

pub use worker::SchedulerWorker;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum number of requests allowed to wait in each model's bounded queue.
    pub max_queue_size: usize,
    /// Maximum number of requests processed together in a batch.
    pub max_batch_size: usize,
    /// Dynamic batching wait window before dispatching a partial batch (ms).
    pub max_queue_delay_ms: u64,
    /// Enable continuous (iteration-level) batching so finished requests exit
    /// and waiting requests enter between every decode step.
    pub continuous_batching: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_queue_size: 64,
            max_batch_size: 8,
            max_queue_delay_ms: 25,
            continuous_batching: false,
        }
    }
}

#[derive(Debug, Error)]
pub enum SchedulerError {
    #[error("request queue is full")]
    QueueFull,

    #[error("request was cancelled by client")]
    Cancelled,

    #[error("server is shutting down")]
    ShuttingDown,

    #[error("model is already loaded: {0}")]
    ModelAlreadyLoaded(String),

    #[error("model is currently loading: {0}")]
    ModelLoading(String),

    #[error("model is currently unloading: {0}")]
    ModelUnloading(String),

    #[error("dynamic model loading is not configured")]
    LoaderUnavailable,

    #[error("invalid model specification: {0}")]
    InvalidModelSpec(String),

    #[error("engine error: {0}")]
    Engine(#[from] EngineError),
}

/// Lifecycle state of a model tracked by [`ModelRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelState {
    Loading,
    Ready,
    Unloading,
}

/// Snapshot of a model's name and current lifecycle state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    pub model_name: String,
    pub state: ModelState,
}

impl ModelStatus {
    pub fn is_ready(&self) -> bool {
        self.state == ModelState::Ready
    }
}

/// RAII guard that increments `llm_queue_depth` on creation (before enqueue) and
/// decrements it when the request is dequeued or dropped (on send failure or undrained drop).
pub(crate) struct QueueDepthGuard;

impl QueueDepthGuard {
    fn new() -> Self {
        metrics::gauge!("llm_queue_depth").increment(1.0);
        Self
    }
}

impl Drop for QueueDepthGuard {
    fn drop(&mut self) {
        metrics::gauge!("llm_queue_depth").decrement(1.0);
    }
}

/// RAII guard keeping `llm_loaded_models` accurate across loads, unloads, shutdowns, and drops.
struct LoadedModelGuard;

impl LoadedModelGuard {
    fn new() -> Self {
        metrics::gauge!("llm_loaded_models").increment(1.0);
        Self
    }
}

impl Drop for LoadedModelGuard {
    fn drop(&mut self) {
        metrics::gauge!("llm_loaded_models").decrement(1.0);
    }
}

/// Handle returned to HTTP/gRPC handlers for streaming tokens from the scheduler.
pub struct ScheduledRequest {
    pub request: GenerationRequest,
    pub cancel: CancellationToken,
    pub token_tx: mpsc::Sender<Result<TokenEvent, SchedulerError>>,
    pub submitted_at: Instant,
    pub(crate) queue_guard: QueueDepthGuard,
}

/// Client-facing handle for submitting requests to a single bounded scheduler queue.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<ScheduledRequest>,
}

impl SchedulerHandle {
    pub fn new(config: &SchedulerConfig) -> (Self, mpsc::Receiver<ScheduledRequest>) {
        let (tx, rx) = mpsc::channel(config.max_queue_size.max(1));
        (Self { tx }, rx)
    }

    /// Enqueue a request without blocking; returns `SchedulerError::QueueFull` when saturated.
    pub fn submit(
        &self,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<mpsc::Receiver<Result<TokenEvent, SchedulerError>>, SchedulerError> {
        let (token_tx, token_rx) = mpsc::channel(32);
        let item = ScheduledRequest {
            request,
            cancel,
            token_tx,
            submitted_at: Instant::now(),
            queue_guard: QueueDepthGuard::new(),
        };

        self.tx.try_send(item).map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => SchedulerError::QueueFull,
            mpsc::error::TrySendError::Closed(_) => SchedulerError::ShuttingDown,
        })?;

        Ok(token_rx)
    }
}

struct ModelSlot {
    backend: Arc<dyn InferenceBackend>,
    scheduler: SchedulerHandle,
    worker: tokio::task::JoinHandle<()>,
    _loaded_guard: LoadedModelGuard,
}

enum ModelEntry {
    Loading,
    Ready(ModelSlot),
    Unloading(watch::Receiver<bool>),
}

struct RegistryState {
    models: HashMap<String, ModelEntry>,
    shutting_down: bool,
}

/// Adapter seam for dynamically loading an [`InferenceBackend`] from a source string
/// (such as a Hugging Face repo ID or a local model directory path).
///
/// Implementations are synchronous; [`ModelRegistry::load_model`] executes them on
/// Tokio's blocking thread pool so weight loading never stalls async request handling.
pub trait ModelLoader: Send + Sync {
    fn load(
        &self,
        model_name: &str,
        source: &str,
    ) -> Result<Arc<dyn InferenceBackend>, EngineError>;
}

/// Derive a default model name from a source string (local directory basename if `source`
/// is an existing directory, otherwise `source` itself).
pub fn derive_model_name(source: &str) -> String {
    let trimmed = source.trim();
    let local_path = Path::new(trimmed);
    if local_path.is_dir() {
        local_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .unwrap_or(trimmed)
            .to_string()
    } else {
        trimmed.to_string()
    }
}

/// RAII guard that removes a `ModelEntry::Loading` placeholder if `load_model` fails,
/// panics, or its future is cancelled before transitioning to `Ready`.
struct LoadingGuard {
    state: Arc<RwLock<RegistryState>>,
    model_name: String,
    armed: bool,
}

impl LoadingGuard {
    fn new(state: Arc<RwLock<RegistryState>>, model_name: String) -> Self {
        Self {
            state,
            model_name,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for LoadingGuard {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut state) = self.state.write() {
                if matches!(
                    state.models.get(&self.model_name),
                    Some(ModelEntry::Loading)
                ) {
                    state.models.remove(&self.model_name);
                }
            }
        }
    }
}

/// Multi-model registry owning per-model bounded queues, batching/continuous workers,
/// and dynamic model lifecycle management.
pub struct ModelRegistry {
    config: SchedulerConfig,
    loader: Option<Arc<dyn ModelLoader>>,
    state: Arc<RwLock<RegistryState>>,
}

impl ModelRegistry {
    /// Create an empty multi-model registry using `config` for every registered model's
    /// bounded queue and worker loop.
    pub fn new(config: SchedulerConfig) -> Self {
        Self::with_optional_loader(config, None)
    }

    /// Create an empty multi-model registry configured with a dynamic [`ModelLoader`].
    pub fn with_loader(config: SchedulerConfig, loader: Arc<dyn ModelLoader>) -> Self {
        Self::with_optional_loader(config, Some(loader))
    }

    fn with_optional_loader(config: SchedulerConfig, loader: Option<Arc<dyn ModelLoader>>) -> Self {
        metrics::gauge!("llm_loaded_models").increment(0.0);
        Self {
            config,
            loader,
            state: Arc::new(RwLock::new(RegistryState {
                models: HashMap::new(),
                shutting_down: false,
            })),
        }
    }

    fn insert_ready_slot(
        &self,
        state: &mut RegistryState,
        model_name: String,
        backend: Arc<dyn InferenceBackend>,
    ) {
        let (scheduler, rx) = SchedulerHandle::new(&self.config);
        let worker = SchedulerWorker::spawn_for_model(
            rx,
            model_name.clone(),
            Arc::clone(&backend),
            self.config.clone(),
        );
        state.models.insert(
            model_name,
            ModelEntry::Ready(ModelSlot {
                backend,
                scheduler,
                worker,
                _loaded_guard: LoadedModelGuard::new(),
            }),
        );
    }

    /// Dynamically load a model from `source` using the configured [`ModelLoader`],
    /// spawn its dedicated queue/worker, and register it under `model_name` (or a name
    /// derived from `source` when `model_name` is `None` or empty).
    pub async fn load_model(
        &self,
        model_name: Option<String>,
        source: String,
    ) -> Result<String, SchedulerError> {
        let loader = self
            .loader
            .as_ref()
            .map(Arc::clone)
            .ok_or(SchedulerError::LoaderUnavailable)?;

        let trimmed_source = source.trim().to_string();
        if trimmed_source.is_empty() {
            return Err(SchedulerError::InvalidModelSpec(
                "model source must not be empty".to_string(),
            ));
        }

        let target_name = model_name
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| derive_model_name(&trimmed_source));

        if target_name.is_empty() {
            return Err(SchedulerError::InvalidModelSpec(
                "model name must not be empty".to_string(),
            ));
        }

        {
            let mut state = self.state.write().expect("model registry lock poisoned");
            if state.shutting_down {
                return Err(SchedulerError::ShuttingDown);
            }
            match state.models.get(&target_name) {
                Some(ModelEntry::Ready(_)) => {
                    return Err(SchedulerError::ModelAlreadyLoaded(target_name));
                }
                Some(ModelEntry::Loading) => {
                    return Err(SchedulerError::ModelLoading(target_name));
                }
                Some(ModelEntry::Unloading(_)) => {
                    return Err(SchedulerError::ModelUnloading(target_name));
                }
                None => {
                    state
                        .models
                        .insert(target_name.clone(), ModelEntry::Loading);
                }
            }
        }

        let mut guard = LoadingGuard::new(Arc::clone(&self.state), target_name.clone());

        let load_name = target_name.clone();
        let load_source = trimmed_source;
        let backend = tokio::task::spawn_blocking(move || loader.load(&load_name, &load_source))
            .await
            .map_err(|join_err| {
                SchedulerError::Engine(EngineError::Inference(format!(
                    "model loader task panicked: {join_err}"
                )))
            })??;

        {
            let mut state = self.state.write().expect("model registry lock poisoned");
            if state.shutting_down {
                return Err(SchedulerError::ShuttingDown);
            }

            self.insert_ready_slot(&mut state, target_name.clone(), backend);
            guard.disarm();
        }

        Ok(target_name)
    }

    /// Unload a ready model: immediately stop routing new requests to it, close its
    /// queue, and await its worker until in-flight and queued requests drain and weights drop.
    ///
    /// Drain runs on a spawned task so cancelling the caller's future mid-unload still
    /// drains the worker cleanly, keeps `llm_loaded_models` accurate until weights drop,
    /// prevents duplicate reloads during drain, and lets [`Self::shutdown`] await completion.
    pub async fn unload_model(&self, model_name: &str) -> Result<(), SchedulerError> {
        let trimmed = model_name.trim();
        if trimmed.is_empty() {
            return Err(SchedulerError::InvalidModelSpec(
                "model name must not be empty".to_string(),
            ));
        }
        let target_name = trimmed.to_string();

        let (slot, done_tx, mut done_rx) = {
            let mut state = self.state.write().expect("model registry lock poisoned");
            if state.shutting_down {
                return Err(SchedulerError::ShuttingDown);
            }
            match state.models.get(&target_name) {
                None => {
                    return Err(SchedulerError::Engine(EngineError::ModelNotFound(
                        target_name,
                    )));
                }
                Some(ModelEntry::Loading) => {
                    return Err(SchedulerError::ModelLoading(target_name));
                }
                Some(ModelEntry::Unloading(_)) => {
                    return Err(SchedulerError::ModelUnloading(target_name));
                }
                Some(ModelEntry::Ready(_)) => {
                    let (done_tx, done_rx) = watch::channel(false);
                    let entry = state
                        .models
                        .insert(target_name.clone(), ModelEntry::Unloading(done_rx.clone()));
                    match entry {
                        Some(ModelEntry::Ready(slot)) => (slot, done_tx, done_rx),
                        _ => unreachable!("checked Ready above"),
                    }
                }
            }
        };

        let ModelSlot {
            backend,
            scheduler,
            worker,
            _loaded_guard,
        } = slot;

        // Close the queue immediately so the worker begins draining without waiting on the task poll.
        drop(scheduler);

        let drain_state = Arc::clone(&self.state);
        tokio::spawn(async move {
            if let Err(err) = worker.await {
                tracing::error!(model = %target_name, error = %err, "scheduler worker failed during unload");
            }
            drop(backend);
            drop(_loaded_guard);
            if let Ok(mut state) = drain_state.write() {
                if matches!(
                    state.models.get(&target_name),
                    Some(ModelEntry::Unloading(_))
                ) {
                    state.models.remove(&target_name);
                }
            }
            let _ = done_tx.send(true);
        });

        let _ = done_rx.wait_for(|&done| done).await;
        Ok(())
    }

    /// Register a pre-built backend under `backend.model_name()` and spawn its dedicated worker.
    pub fn register(&self, backend: Arc<dyn InferenceBackend>) -> Result<(), SchedulerError> {
        let model_name = backend.model_name().trim().to_string();
        if model_name.is_empty() {
            return Err(SchedulerError::InvalidModelSpec(
                "model name must not be empty".to_string(),
            ));
        }

        let mut state = self.state.write().expect("model registry lock poisoned");
        if state.shutting_down {
            return Err(SchedulerError::ShuttingDown);
        }
        match state.models.get(&model_name) {
            Some(ModelEntry::Ready(_)) => {
                return Err(SchedulerError::ModelAlreadyLoaded(model_name));
            }
            Some(ModelEntry::Loading) => {
                return Err(SchedulerError::ModelLoading(model_name));
            }
            Some(ModelEntry::Unloading(_)) => {
                return Err(SchedulerError::ModelUnloading(model_name));
            }
            None => {}
        }

        self.insert_ready_slot(&mut state, model_name, backend);
        Ok(())
    }

    /// Returns `true` if `model_name` is loaded and ready to serve requests.
    pub fn is_ready(&self, model_name: &str) -> bool {
        let state = self.state.read().expect("model registry lock poisoned");
        matches!(state.models.get(model_name), Some(ModelEntry::Ready(_)))
    }

    /// Returns the backend for a ready model, or [`EngineError::ModelNotFound`].
    pub fn get(&self, model_name: &str) -> Result<Arc<dyn InferenceBackend>, EngineError> {
        let state = self.state.read().expect("model registry lock poisoned");
        match state.models.get(model_name) {
            Some(ModelEntry::Ready(slot)) => Ok(Arc::clone(&slot.backend)),
            _ => Err(EngineError::ModelNotFound(model_name.to_string())),
        }
    }

    /// Return a deterministically sorted list of all tracked models and their states.
    pub fn list_models(&self) -> Vec<ModelStatus> {
        let state = self.state.read().expect("model registry lock poisoned");
        let mut models: Vec<ModelStatus> = state
            .models
            .iter()
            .map(|(name, entry)| ModelStatus {
                model_name: name.clone(),
                state: match entry {
                    ModelEntry::Loading => ModelState::Loading,
                    ModelEntry::Ready(_) => ModelState::Ready,
                    ModelEntry::Unloading(_) => ModelState::Unloading,
                },
            })
            .collect();
        models.sort_by(|a, b| a.model_name.cmp(&b.model_name));
        models
    }

    /// Route a generation request to its target model's bounded queue without blocking.
    pub fn submit(
        &self,
        request: GenerationRequest,
        cancel: CancellationToken,
    ) -> Result<mpsc::Receiver<Result<TokenEvent, SchedulerError>>, SchedulerError> {
        let state = self.state.read().expect("model registry lock poisoned");
        if state.shutting_down {
            return Err(SchedulerError::ShuttingDown);
        }
        match state.models.get(&request.model_name) {
            Some(ModelEntry::Ready(slot)) => slot.scheduler.submit(request, cancel),
            _ => Err(SchedulerError::Engine(EngineError::ModelNotFound(
                request.model_name,
            ))),
        }
    }

    /// Stop accepting new requests/loads, close every model queue, and await all workers
    /// (including any models already mid-unload) until in-flight and queued requests drain cleanly.
    pub async fn shutdown(&self) {
        let (slots, unloading_waiters): (Vec<(String, ModelSlot)>, Vec<watch::Receiver<bool>>) = {
            let mut state = self.state.write().expect("model registry lock poisoned");
            state.shutting_down = true;
            let ready_names: Vec<String> = state
                .models
                .iter()
                .filter(|(_, entry)| matches!(entry, ModelEntry::Ready(_)))
                .map(|(name, _)| name.clone())
                .collect();
            let waiters: Vec<watch::Receiver<bool>> = state
                .models
                .values()
                .filter_map(|entry| match entry {
                    ModelEntry::Unloading(rx) => Some(rx.clone()),
                    _ => None,
                })
                .collect();
            let mut drained = Vec::with_capacity(ready_names.len());
            for name in ready_names {
                if let Some(ModelEntry::Ready(slot)) = state.models.remove(&name) {
                    drained.push((name, slot));
                }
            }
            (drained, waiters)
        };

        // Close all queues first so every model worker drains concurrently.
        let mut workers = Vec::with_capacity(slots.len());
        for (name, slot) in slots {
            let ModelSlot {
                backend,
                scheduler,
                worker,
                _loaded_guard,
            } = slot;
            drop(scheduler);
            workers.push((name, worker, backend, _loaded_guard));
        }

        for (name, worker, backend, loaded_guard) in workers {
            if let Err(err) = worker.await {
                tracing::error!(model = %name, error = %err, "scheduler worker failed during shutdown");
            }
            drop(backend);
            drop(loaded_guard);
        }

        for mut rx in unloading_waiters {
            let _ = rx.wait_for(|&done| done).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(id: &str) -> GenerationRequest {
        GenerationRequest {
            request_id: id.to_string(),
            model_name: "Qwen2.5-0.5B-Instruct".to_string(),
            prompt: "Hello".to_string(),
            max_tokens: 16,
            temperature: 0.7,
        }
    }

    #[test]
    fn bounded_queue_rejects_when_full() {
        let config = SchedulerConfig {
            max_queue_size: 1,
            ..Default::default()
        };
        let (handle, _rx) = SchedulerHandle::new(&config);

        assert!(handle
            .submit(sample_request("req-1"), CancellationToken::new())
            .is_ok());
        let second = handle.submit(sample_request("req-2"), CancellationToken::new());
        assert!(matches!(second, Err(SchedulerError::QueueFull)));
    }
}

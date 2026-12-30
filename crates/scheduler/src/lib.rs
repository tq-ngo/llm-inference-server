mod worker;

use std::sync::Arc;
use std::time::Instant;

use engine::{EngineError, GenerationRequest, InferenceBackend, TokenEvent};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub use worker::SchedulerWorker;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum number of requests allowed to wait in the bounded queue.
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

    #[error("engine error: {0}")]
    Engine(#[from] EngineError),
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

/// Handle returned to HTTP/gRPC handlers for streaming tokens from the scheduler.
pub struct ScheduledRequest {
    pub request: GenerationRequest,
    pub cancel: CancellationToken,
    pub token_tx: mpsc::Sender<Result<TokenEvent, SchedulerError>>,
    pub submitted_at: Instant,
    pub(crate) queue_guard: QueueDepthGuard,
}

/// Single-model registry (extensible to multi-model load/unload).
pub struct ModelRegistry {
    backend: Arc<dyn InferenceBackend>,
}

impl ModelRegistry {
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        Self { backend }
    }

    pub fn model_name(&self) -> &str {
        self.backend.model_name()
    }

    pub fn is_ready(&self, model_name: &str) -> bool {
        self.backend.model_name() == model_name
    }

    pub fn get(&self, model_name: &str) -> Result<Arc<dyn InferenceBackend>, EngineError> {
        if self.backend.model_name() == model_name {
            Ok(Arc::clone(&self.backend))
        } else {
            Err(EngineError::ModelNotFound(model_name.to_string()))
        }
    }
}

/// Client-facing handle for submitting requests to the bounded scheduler queue.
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

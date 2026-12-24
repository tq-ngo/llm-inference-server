pub mod grpc;
pub mod http;
pub mod metrics;

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use engine::{FinishReason, TokenEvent};
use futures::Stream;
use metrics_exporter_prometheus::PrometheusHandle;
use scheduler::{ModelRegistry, SchedulerError, SchedulerHandle};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::Span;

/// Default maximum tokens generated when a client omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: usize = 64;

/// Shared application state wired to both the HTTP/SSE and gRPC servers.
#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
    pub registry: Arc<ModelRegistry>,
    pub default_model: String,
    pub metrics: Option<PrometheusHandle>,
}

impl AppState {
    pub fn new(
        scheduler: SchedulerHandle,
        registry: Arc<ModelRegistry>,
        default_model: impl Into<String>,
    ) -> Self {
        Self {
            scheduler,
            registry,
            default_model: default_model.into(),
            metrics: None,
        }
    }

    pub fn with_metrics(mut self, handle: PrometheusHandle) -> Self {
        self.metrics = Some(handle);
        self
    }
}

/// Drop guard that cancels a request's [`CancellationToken`] unless explicitly disarmed
/// upon normal completion.
pub struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(token: CancellationToken) -> Self {
        Self { token, armed: true }
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

/// Stream wrapper that keeps polls and disconnects inside the request's tracing [`Span`],
/// cancels the associated [`CancellationToken`] if dropped before natural completion, and
/// records the final streaming outcome metric once.
pub struct CancelOnDropStream<S> {
    inner: S,
    guard: CancelOnDrop,
    span: Span,
    protocol: &'static str,
    outcome_recorded: bool,
    saw_error: Arc<std::sync::atomic::AtomicBool>,
}

impl<S> CancelOnDropStream<S> {
    pub fn new(
        inner: S,
        token: CancellationToken,
        span: Span,
        protocol: &'static str,
        saw_error: Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            inner,
            guard: CancelOnDrop::new(token),
            span,
            protocol,
            outcome_recorded: false,
            saw_error,
        }
    }
}

impl<S: Stream + Unpin> Stream for CancelOnDropStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        let _entered = this.span.enter();
        let poll = Pin::new(&mut this.inner).poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            this.guard.disarm();
            if !this.outcome_recorded {
                this.outcome_recorded = true;
                if !this.saw_error.load(std::sync::atomic::Ordering::Acquire) {
                    metrics::record_request_outcome(this.protocol, "ok");
                }
            }
        }
        poll
    }
}

impl<S> Drop for CancelOnDropStream<S> {
    fn drop(&mut self) {
        if self.guard.armed {
            let _entered = self.span.enter();
            tracing::debug!("client disconnected; cancelling active stream");
            if !self.outcome_recorded {
                self.outcome_recorded = true;
                if !self.saw_error.load(std::sync::atomic::Ordering::Acquire) {
                    metrics::record_request_outcome(self.protocol, "cancelled");
                }
            }
        }
    }
}

pub(crate) struct CollectedCompletion {
    pub text: String,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
}

/// Drain a non-streaming token receiver into an aggregated completion, excluding
/// zero-text EOS stop sentinels from `completion_tokens`.
pub(crate) async fn collect_tokens(
    mut token_rx: mpsc::Receiver<Result<TokenEvent, SchedulerError>>,
    cancel: CancellationToken,
) -> Result<CollectedCompletion, SchedulerError> {
    let mut guard = CancelOnDrop::new(cancel);
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Stop;

    while let Some(item) = token_rx.recv().await {
        match item {
            Ok(token) => {
                let is_stop_sentinel = token.is_final
                    && token.text.is_empty()
                    && token.finish_reason == Some(FinishReason::Stop);
                text.push_str(&token.text);
                if !is_stop_sentinel {
                    completion_tokens += 1;
                }
                if let Some(reason) = token.finish_reason {
                    finish_reason = reason;
                }
            }
            Err(err) => {
                guard.disarm();
                return Err(err);
            }
        }
    }

    guard.disarm();
    Ok(CollectedCompletion {
        text,
        completion_tokens,
        finish_reason,
    })
}

pub(crate) fn finish_reason_as_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};

    pub struct DummyBackend {
        name: String,
    }

    impl DummyBackend {
        pub fn new(name: &str) -> Self {
            Self {
                name: name.to_string(),
            }
        }
    }

    impl InferenceBackend for DummyBackend {
        fn model_name(&self) -> &str {
            &self.name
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
            Ok(FinishReason::Stop)
        }
    }
}

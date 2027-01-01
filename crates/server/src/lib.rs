pub mod grpc;
pub mod http;
pub mod metrics;

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use engine::{FinishReason, TokenEvent};
use futures::Stream;
use metrics_exporter_prometheus::PrometheusHandle;
use scheduler::{ModelRegistry, SchedulerError};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::Span;

/// Default maximum tokens generated when a client omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: usize = 64;

/// Shared application state wired to both the HTTP/SSE and gRPC servers.
#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<ModelRegistry>,
    pub default_model: String,
    pub metrics: Option<PrometheusHandle>,
}

impl AppState {
    pub fn new(registry: Arc<ModelRegistry>, default_model: impl Into<String>) -> Self {
        Self {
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

use crate::metrics::{record_request_outcome, Outcome, Protocol, StreamOutcomeTracker};

/// Drop guard that cancels a request's [`CancellationToken`] unless explicitly disarmed
/// upon normal completion, optionally recording a `cancelled` outcome metric.
pub struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
    cancel_metric_protocol: Option<Protocol>,
}

impl CancelOnDrop {
    pub fn new(token: CancellationToken) -> Self {
        Self {
            token,
            armed: true,
            cancel_metric_protocol: None,
        }
    }

    pub(crate) fn with_cancel_metric(token: CancellationToken, protocol: Protocol) -> Self {
        Self {
            token,
            armed: true,
            cancel_metric_protocol: Some(protocol),
        }
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
            if let Some(protocol) = self.cancel_metric_protocol {
                record_request_outcome(protocol, Outcome::Cancelled);
            }
        }
    }
}

/// Stream wrapper that keeps polls and disconnects inside the request's tracing [`Span`],
/// cancels the associated [`CancellationToken`] if dropped before natural completion, and
/// delegates final outcome accounting to [`StreamOutcomeTracker`].
pub struct CancelOnDropStream<S> {
    inner: S,
    guard: CancelOnDrop,
    span: Span,
    outcome: StreamOutcomeTracker,
}

impl<S> CancelOnDropStream<S> {
    pub(crate) fn new(
        inner: S,
        token: CancellationToken,
        span: Span,
        outcome: StreamOutcomeTracker,
    ) -> Self {
        Self {
            inner,
            guard: CancelOnDrop::new(token),
            span,
            outcome,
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
            this.outcome.record_once(Outcome::Ok);
        }
        poll
    }
}

impl<S> Drop for CancelOnDropStream<S> {
    fn drop(&mut self) {
        if self.guard.armed {
            let _entered = self.span.enter();
            tracing::debug!("client disconnected; cancelling active stream");
            self.outcome.record_once(Outcome::Cancelled);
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
    protocol: Protocol,
) -> Result<CollectedCompletion, SchedulerError> {
    let mut guard = CancelOnDrop::with_cancel_metric(cancel, protocol);
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Stop;

    while let Some(item) = token_rx.recv().await {
        match item {
            Ok(token) => {
                text.push_str(&token.text);
                if !token.is_stop_sentinel() {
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
    use std::sync::{Arc, Barrier, Mutex};

    use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
    use scheduler::ModelLoader;

    pub struct DummyBackend {
        name: String,
        events: Vec<TokenEvent>,
        entered: Option<Arc<Barrier>>,
        release: Option<Arc<Barrier>>,
        cancelled_seen: Arc<std::sync::atomic::AtomicBool>,
        last_request: Arc<Mutex<Option<GenerationRequest>>>,
    }

    impl DummyBackend {
        pub fn new(name: &str) -> Self {
            Self {
                name: name.to_string(),
                events: vec![TokenEvent {
                    token_id: 1,
                    text: format!("{name}:ok"),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                }],
                entered: None,
                release: None,
                cancelled_seen: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                last_request: Arc::new(Mutex::new(None)),
            }
        }

        pub fn with_events(mut self, events: Vec<TokenEvent>) -> Self {
            self.events = events;
            self
        }

        pub fn with_barriers(mut self, entered: Arc<Barrier>, release: Arc<Barrier>) -> Self {
            self.entered = Some(entered);
            self.release = Some(release);
            self
        }

        pub fn cancelled_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
            Arc::clone(&self.cancelled_seen)
        }

        pub fn last_request(&self) -> Arc<Mutex<Option<GenerationRequest>>> {
            Arc::clone(&self.last_request)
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
            request: &GenerationRequest,
            is_cancelled: &(dyn Fn() -> bool + Sync),
            on_token: &mut dyn FnMut(TokenEvent),
        ) -> Result<FinishReason, EngineError> {
            *self.last_request.lock().unwrap() = Some(request.clone());

            if let Some(entered) = &self.entered {
                entered.wait();
            }

            let mut finish_reason = FinishReason::Stop;
            for (idx, ev) in self.events.iter().enumerate() {
                if is_cancelled() {
                    self.cancelled_seen
                        .store(true, std::sync::atomic::Ordering::SeqCst);
                    return Ok(FinishReason::Cancelled);
                }
                if let Some(reason) = ev.finish_reason {
                    finish_reason = reason;
                }
                on_token(ev.clone());
                if idx == 0 {
                    if let Some(release) = &self.release {
                        release.wait();
                    }
                }
            }
            if is_cancelled() {
                self.cancelled_seen
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Ok(FinishReason::Cancelled);
            }
            Ok(finish_reason)
        }
    }

    pub struct DummyLoader {
        pub fail_source: Option<String>,
        pub pause_entered: Option<Arc<Barrier>>,
        pub pause_release: Option<Arc<Barrier>>,
    }

    impl DummyLoader {
        pub fn new() -> Self {
            Self {
                fail_source: None,
                pause_entered: None,
                pause_release: None,
            }
        }
    }

    impl ModelLoader for DummyLoader {
        fn load(
            &self,
            model_name: &str,
            source: &str,
        ) -> Result<Arc<dyn InferenceBackend>, EngineError> {
            if let Some(entered) = &self.pause_entered {
                entered.wait();
            }
            if let Some(release) = &self.pause_release {
                release.wait();
            }
            if self.fail_source.as_deref() == Some(source) {
                return Err(EngineError::ModelNotFound(format!(
                    "source not found: {source}"
                )));
            }
            Ok(Arc::new(DummyBackend::new(model_name)))
        }
    }
}

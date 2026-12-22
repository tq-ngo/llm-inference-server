pub mod grpc;
pub mod http;

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use engine::FinishReason;
use futures::Stream;
use scheduler::{ModelRegistry, SchedulerHandle};
use tokio_util::sync::CancellationToken;

/// Default maximum tokens generated when a client omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: usize = 64;

/// Shared application state wired to both the HTTP/SSE and gRPC servers.
#[derive(Clone)]
pub struct AppState {
    pub scheduler: SchedulerHandle,
    pub registry: Arc<ModelRegistry>,
    pub default_model: String,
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
        }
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

/// Stream wrapper that cancels the associated [`CancellationToken`] if the stream is
/// dropped before reaching natural completion (e.g., on client disconnect).
pub struct CancelOnDropStream<S> {
    inner: S,
    guard: CancelOnDrop,
}

impl<S> CancelOnDropStream<S> {
    pub fn new(inner: S, token: CancellationToken) -> Self {
        Self {
            inner,
            guard: CancelOnDrop::new(token),
        }
    }
}

impl<S: Stream + Unpin> Stream for CancelOnDropStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        let poll = Pin::new(&mut this.inner).poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            this.guard.disarm();
        }
        poll
    }
}

pub(crate) fn finish_reason_as_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
    }
}

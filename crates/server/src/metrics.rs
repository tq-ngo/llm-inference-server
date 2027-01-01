use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use engine::EngineError;
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use scheduler::SchedulerError;

const TTFT_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];
const ITL_BUCKETS: &[f64] = &[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
const BATCH_SIZE_BUCKETS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Protocol {
    Http,
    Grpc,
}

impl Protocol {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Grpc => "grpc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    Ok,
    QueueFull,
    NotFound,
    Cancelled,
    ShuttingDown,
    Error,
}

impl Outcome {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::QueueFull => "queue_full",
            Self::NotFound => "not_found",
            Self::Cancelled => "cancelled",
            Self::ShuttingDown => "shutting_down",
            Self::Error => "error",
        }
    }

    pub(crate) fn from_scheduler_error(err: &SchedulerError) -> Self {
        match err {
            SchedulerError::QueueFull => Self::QueueFull,
            SchedulerError::Engine(EngineError::ModelNotFound(_)) => Self::NotFound,
            SchedulerError::ShuttingDown => Self::ShuttingDown,
            SchedulerError::Cancelled => Self::Cancelled,
            SchedulerError::ModelAlreadyLoaded(_)
            | SchedulerError::ModelLoading(_)
            | SchedulerError::ModelUnloading(_)
            | SchedulerError::LoaderUnavailable
            | SchedulerError::InvalidModelSpec(_)
            | SchedulerError::Engine(_) => Self::Error,
        }
    }
}

/// Ensures each streaming request records its final `llm_requests_total` outcome exactly once.
#[derive(Clone)]
pub(crate) struct StreamOutcomeTracker {
    protocol: Protocol,
    recorded: Arc<AtomicBool>,
}

impl StreamOutcomeTracker {
    pub(crate) fn new(protocol: Protocol) -> Self {
        Self {
            protocol,
            recorded: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn record_once(&self, outcome: Outcome) {
        if !self.recorded.swap(true, Ordering::AcqRel) {
            record_request_outcome(self.protocol, outcome);
        }
    }
}

/// Install the global Prometheus metrics recorder with LLM-appropriate histogram buckets
/// and return the handle used by `GET /metrics` to render exposition text.
pub fn init_prometheus_recorder() -> anyhow::Result<PrometheusHandle> {
    let handle = PrometheusBuilder::new()
        .set_buckets_for_metric(Matcher::Full("llm_ttft_seconds".into()), TTFT_BUCKETS)?
        .set_buckets_for_metric(Matcher::Full("llm_itl_seconds".into()), ITL_BUCKETS)?
        .set_buckets_for_metric(Matcher::Full("llm_batch_size".into()), BATCH_SIZE_BUCKETS)?
        .install_recorder()?;
    Ok(handle)
}

pub(crate) fn record_request_outcome(protocol: Protocol, outcome: Outcome) {
    ::metrics::counter!(
        "llm_requests_total",
        "protocol" => protocol.as_str(),
        "outcome" => outcome.as_str()
    )
    .increment(1);
}

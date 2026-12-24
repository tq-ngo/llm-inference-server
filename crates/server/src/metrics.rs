use engine::EngineError;
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use scheduler::SchedulerError;

const TTFT_BUCKETS: &[f64] = &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];
const ITL_BUCKETS: &[f64] = &[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
const BATCH_SIZE_BUCKETS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];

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

pub(crate) fn record_request_outcome(protocol: &'static str, outcome: &'static str) {
    ::metrics::counter!(
        "llm_requests_total",
        "protocol" => protocol,
        "outcome" => outcome
    )
    .increment(1);
}

pub(crate) fn outcome_for_error(err: &SchedulerError) -> &'static str {
    match err {
        SchedulerError::QueueFull => "queue_full",
        SchedulerError::Engine(EngineError::ModelNotFound(_)) => "not_found",
        SchedulerError::ShuttingDown => "shutting_down",
        SchedulerError::Cancelled => "cancelled",
        SchedulerError::Engine(_) => "error",
    }
}

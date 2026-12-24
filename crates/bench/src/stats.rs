use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Outcome of a single benchmark request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestOutcome {
    Ok,
    RateLimited,
    Error(String),
}

/// Per-request timing and token telemetry collected by the load generator.
#[derive(Debug, Clone)]
pub struct RequestSample {
    pub outcome: RequestOutcome,
    pub ttft: Option<Duration>,
    pub itl_samples: Vec<Duration>,
    pub total_latency: Duration,
    pub completion_tokens: usize,
}

/// p50 / p95 / p99 latency summary in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PercentilesMs {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
}

/// Aggregated summary of a completed benchmark run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchSummary {
    pub total_requests: usize,
    pub succeeded: usize,
    pub rate_limited: usize,
    pub failed: usize,
    pub total_tokens: usize,
    pub elapsed_secs: f64,
    pub requests_per_sec: f64,
    pub tokens_per_sec: f64,
    pub ttft_ms: Option<PercentilesMs>,
    pub itl_ms: Option<PercentilesMs>,
    pub latency_ms: Option<PercentilesMs>,
}

impl BenchSummary {
    /// Aggregate per-request samples and total wall-clock elapsed time into a summary.
    ///
    /// Latency percentiles (TTFT, ITL, end-to-end) are computed over successful requests only
    /// so fast `429` rejections or connection errors do not artificially skew latency downward.
    pub fn from_samples(samples: &[RequestSample], elapsed: Duration) -> Self {
        let mut succeeded = 0usize;
        let mut rate_limited = 0usize;
        let mut failed = 0usize;
        let mut total_tokens = 0usize;

        let mut ttfts_ms = Vec::new();
        let mut itls_ms = Vec::new();
        let mut latencies_ms = Vec::new();

        for sample in samples {
            match &sample.outcome {
                RequestOutcome::Ok => {
                    succeeded += 1;
                    total_tokens += sample.completion_tokens;
                    latencies_ms.push(duration_ms(sample.total_latency));
                    if let Some(ttft) = sample.ttft {
                        ttfts_ms.push(duration_ms(ttft));
                    }
                    itls_ms.extend(sample.itl_samples.iter().copied().map(duration_ms));
                }
                RequestOutcome::RateLimited => {
                    rate_limited += 1;
                }
                RequestOutcome::Error(_) => {
                    failed += 1;
                }
            }
        }

        let elapsed_secs = elapsed.as_secs_f64();
        let (requests_per_sec, tokens_per_sec) = if elapsed_secs > 0.0 {
            (
                succeeded as f64 / elapsed_secs,
                total_tokens as f64 / elapsed_secs,
            )
        } else {
            (0.0, 0.0)
        };

        Self {
            total_requests: samples.len(),
            succeeded,
            rate_limited,
            failed,
            total_tokens,
            elapsed_secs,
            requests_per_sec,
            tokens_per_sec,
            ttft_ms: compute_percentiles(&mut ttfts_ms),
            itl_ms: compute_percentiles(&mut itls_ms),
            latency_ms: compute_percentiles(&mut latencies_ms),
        }
    }
}

impl fmt::Display for BenchSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Benchmark Summary ===")?;
        writeln!(
            f,
            "Requests:   {} total ({} ok, {} rate-limited, {} failed)",
            self.total_requests, self.succeeded, self.rate_limited, self.failed
        )?;
        writeln!(
            f,
            "Throughput: {:.2} req/s | {:.2} tok/s ({} tokens in {:.2}s)",
            self.requests_per_sec, self.tokens_per_sec, self.total_tokens, self.elapsed_secs
        )?;
        if let Some(p) = self.ttft_ms {
            writeln!(
                f,
                "TTFT (ms):  p50={:.2}  p95={:.2}  p99={:.2}",
                p.p50, p.p95, p.p99
            )?;
        }
        if let Some(p) = self.itl_ms {
            writeln!(
                f,
                "ITL  (ms):  p50={:.2}  p95={:.2}  p99={:.2}",
                p.p50, p.p95, p.p99
            )?;
        }
        if let Some(p) = self.latency_ms {
            writeln!(
                f,
                "E2E  (ms):  p50={:.2}  p95={:.2}  p99={:.2}",
                p.p50, p.p95, p.p99
            )?;
        }
        Ok(())
    }
}

fn duration_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn compute_percentiles(values: &mut [f64]) -> Option<PercentilesMs> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(PercentilesMs {
        p50: nearest_rank(values, 50.0),
        p95: nearest_rank(values, 95.0),
        p99: nearest_rank(values, 99.0),
    })
}

fn nearest_rank(sorted: &[f64], percentile: f64) -> f64 {
    let n = sorted.len();
    let rank = ((percentile / 100.0) * n as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(n - 1);
    sorted[idx]
}

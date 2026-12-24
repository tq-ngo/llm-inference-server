use std::time::Duration;

use bench::stats::{BenchSummary, RequestOutcome, RequestSample};

#[test]
fn computes_percentiles_and_throughput_for_known_samples() {
    // 20 successful requests with TTFT 10ms..=200ms (step 10ms),
    // total latency 100ms..=2000ms (step 100ms), 2 ITL samples each (5ms, 15ms),
    // and 3 tokens each (60 tokens total) over 2.0s wall-clock.
    let mut samples: Vec<RequestSample> = (1..=20)
        .map(|i| RequestSample {
            outcome: RequestOutcome::Ok,
            ttft: Some(Duration::from_millis(i * 10)),
            itl_samples: vec![Duration::from_millis(5), Duration::from_millis(15)],
            total_latency: Duration::from_millis(i * 100),
            completion_tokens: 3,
        })
        .collect();

    // Add 2 rate-limited (429) and 1 error sample (must not pollute latency percentiles).
    samples.push(RequestSample {
        outcome: RequestOutcome::RateLimited,
        ttft: None,
        itl_samples: vec![],
        total_latency: Duration::from_millis(1),
        completion_tokens: 0,
    });
    samples.push(RequestSample {
        outcome: RequestOutcome::RateLimited,
        ttft: None,
        itl_samples: vec![],
        total_latency: Duration::from_millis(1),
        completion_tokens: 0,
    });
    samples.push(RequestSample {
        outcome: RequestOutcome::Error("boom".into()),
        ttft: None,
        itl_samples: vec![],
        total_latency: Duration::from_millis(1),
        completion_tokens: 0,
    });

    let summary = BenchSummary::from_samples(&samples, Duration::from_secs(2));

    assert_eq!(summary.total_requests, 23);
    assert_eq!(summary.succeeded, 20);
    assert_eq!(summary.rate_limited, 2);
    assert_eq!(summary.failed, 1);
    assert_eq!(summary.total_tokens, 60);
    assert!((summary.requests_per_sec - 10.0).abs() < 1e-6);
    assert!((summary.tokens_per_sec - 30.0).abs() < 1e-6);

    let ttft = summary.ttft_ms.expect("expected ttft percentiles");
    assert!((ttft.p50 - 100.0).abs() < 1e-6);
    assert!((ttft.p95 - 190.0).abs() < 1e-6);
    assert!((ttft.p99 - 200.0).abs() < 1e-6);

    let lat = summary.latency_ms.expect("expected latency percentiles");
    assert!((lat.p50 - 1000.0).abs() < 1e-6);
    assert!((lat.p95 - 1900.0).abs() < 1e-6);
    assert!((lat.p99 - 2000.0).abs() < 1e-6);

    let itl = summary.itl_ms.expect("expected itl percentiles");
    assert!((itl.p50 - 5.0).abs() < 1e-6);
    assert!((itl.p95 - 15.0).abs() < 1e-6);
    assert!((itl.p99 - 15.0).abs() < 1e-6);
}

#[test]
fn handles_empty_and_zero_duration_runs_without_nan() {
    let summary = BenchSummary::from_samples(&[], Duration::ZERO);

    assert_eq!(summary.total_requests, 0);
    assert_eq!(summary.succeeded, 0);
    assert_eq!(summary.rate_limited, 0);
    assert_eq!(summary.failed, 0);
    assert_eq!(summary.total_tokens, 0);
    assert_eq!(summary.requests_per_sec, 0.0);
    assert_eq!(summary.tokens_per_sec, 0.0);
    assert!(summary.ttft_ms.is_none());
    assert!(summary.itl_ms.is_none());
    assert!(summary.latency_ms.is_none());
}

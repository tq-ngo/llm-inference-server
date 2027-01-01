use std::sync::{Arc, Barrier};
use std::time::Duration;

use bench::runner::{run_benchmark, BenchConfig, Protocol};
use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
use scheduler::{ModelRegistry, SchedulerConfig};
use server::grpc::InferenceGrpcService;
use server::{http, AppState};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

struct DeterministicBackend {
    model_name: String,
    tokens: Vec<String>,
    per_token_delay: Duration,
    entered: Option<Arc<Barrier>>,
    release: Option<Arc<Barrier>>,
}

impl InferenceBackend for DeterministicBackend {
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
        if let Some(entered) = &self.entered {
            entered.wait();
        }
        if let Some(release) = &self.release {
            release.wait();
        }
        let limit = self.tokens.len().min(request.max_tokens);
        for (idx, text) in self.tokens.iter().take(limit).enumerate() {
            if is_cancelled() {
                return Ok(FinishReason::Cancelled);
            }
            if !self.per_token_delay.is_zero() {
                std::thread::sleep(self.per_token_delay);
            }
            on_token(TokenEvent {
                token_id: idx as u32 + 1,
                text: text.clone(),
                is_final: false,
                finish_reason: None,
            });
        }
        // Emit a zero-text EOS stop sentinel (must not be counted as a generated token).
        on_token(TokenEvent {
            token_id: 151_645,
            text: String::new(),
            is_final: true,
            finish_reason: Some(FinishReason::Stop),
        });
        Ok(FinishReason::Stop)
    }
}

#[tokio::test]
async fn http_sse_load_runner_collects_tokens_and_latencies() {
    let backend = Arc::new(DeterministicBackend {
        model_name: "qwen-bench".into(),
        tokens: vec!["Hello".into(), " ".into(), "world".into()],
        per_token_delay: Duration::from_millis(2),
        entered: None,
        release: None,
    });
    let registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 32,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    registry.register(backend).unwrap();

    let state = AppState::new(Arc::clone(&registry), "qwen-bench");
    let app = http::router(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move { server_shutdown.cancelled().await })
            .await
            .unwrap();
    });

    let summary = run_benchmark(BenchConfig {
        protocol: Protocol::Http,
        endpoint: format!("http://{addr}"),
        model: Some("qwen-bench".into()),
        prompt: "hi".into(),
        max_tokens: 8,
        temperature: 0.0,
        concurrency: 3,
        requests: 6,
    })
    .await
    .unwrap();

    assert_eq!(summary.total_requests, 6);
    assert_eq!(summary.succeeded, 6);
    assert_eq!(summary.rate_limited, 0);
    assert_eq!(summary.failed, 0);
    assert_eq!(summary.total_tokens, 18); // 6 requests * 3 tokens (excluding EOS sentinel)
    assert!(summary.ttft_ms.is_some());
    assert!(summary.itl_ms.is_some());
    assert!(summary.latency_ms.is_some());
    assert!(summary.tokens_per_sec > 0.0);

    shutdown.cancel();
    server_task.await.unwrap();
    drop(state);
    registry.shutdown().await;
}

#[tokio::test]
async fn grpc_stream_load_runner_collects_tokens_and_latencies() {
    let backend = Arc::new(DeterministicBackend {
        model_name: "qwen-bench".into(),
        tokens: vec!["foo".into(), "bar".into()],
        per_token_delay: Duration::from_millis(2),
        entered: None,
        release: None,
    });
    let registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 32,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    registry.register(backend).unwrap();

    let state = AppState::new(Arc::clone(&registry), "qwen-bench");
    let svc = InferenceGrpcService::new(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let server_task = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc.into_server())
            .serve_with_shutdown(addr, async move { server_shutdown.cancelled().await })
            .await
            .unwrap();
    });

    // Brief yield so tonic listener binds before the first connection attempt.
    tokio::time::sleep(Duration::from_millis(50)).await;

    let summary = run_benchmark(BenchConfig {
        protocol: Protocol::Grpc,
        endpoint: format!("http://{addr}"),
        model: Some("qwen-bench".into()),
        prompt: "hi".into(),
        max_tokens: 8,
        temperature: 0.0,
        concurrency: 2,
        requests: 4,
    })
    .await
    .unwrap();

    assert_eq!(summary.total_requests, 4);
    assert_eq!(summary.succeeded, 4);
    assert_eq!(summary.rate_limited, 0);
    assert_eq!(summary.failed, 0);
    assert_eq!(summary.total_tokens, 8); // 4 requests * 2 tokens
    assert!(summary.ttft_ms.is_some());
    assert!(summary.itl_ms.is_some());
    assert!(summary.latency_ms.is_some());

    shutdown.cancel();
    server_task.await.unwrap();
    drop(state);
    registry.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_load_runner_counts_rate_limited_responses() {
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let backend = Arc::new(DeterministicBackend {
        model_name: "qwen-bench".into(),
        tokens: vec!["x".into()],
        per_token_delay: Duration::ZERO,
        entered: Some(Arc::clone(&entered)),
        release: Some(Arc::clone(&release)),
    });
    let registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 1,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    registry.register(backend).unwrap();

    // Hold the worker busy on request 1 and fill the 1-slot queue with request 2 so HTTP gets 429.
    let mut rx1 = registry
        .submit(
            GenerationRequest {
                request_id: "inflight".into(),
                model_name: "qwen-bench".into(),
                prompt: "hi".into(),
                max_tokens: 1,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();
    entered.wait();
    let mut rx2 = registry
        .submit(
            GenerationRequest {
                request_id: "occupant".into(),
                model_name: "qwen-bench".into(),
                prompt: "hi".into(),
                max_tokens: 1,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();

    let state = AppState::new(Arc::clone(&registry), "qwen-bench");
    let app = http::router(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move { server_shutdown.cancelled().await })
            .await
            .unwrap();
    });

    let summary = run_benchmark(BenchConfig {
        protocol: Protocol::Http,
        endpoint: format!("http://{addr}"),
        model: Some("qwen-bench".into()),
        prompt: "hi".into(),
        max_tokens: 4,
        temperature: 0.0,
        concurrency: 2,
        requests: 3,
    })
    .await
    .unwrap();

    assert_eq!(summary.total_requests, 3);
    assert_eq!(summary.succeeded, 0);
    assert_eq!(summary.rate_limited, 3);
    assert_eq!(summary.failed, 0);
    assert!(summary.ttft_ms.is_none());

    shutdown.cancel();
    server_task.await.unwrap();

    release.wait();
    while rx1.recv().await.is_some() {}
    entered.wait();
    release.wait();
    while rx2.recv().await.is_some() {}
    registry.shutdown().await;
}

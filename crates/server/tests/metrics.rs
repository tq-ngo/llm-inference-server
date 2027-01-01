use std::sync::{Arc, Barrier, OnceLock};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
use futures::StreamExt;
use http_body_util::BodyExt;
use metrics_exporter_prometheus::PrometheusHandle;
use proto::inference::v1::inference_service_server::InferenceService;
use proto::inference::v1::InferRequest;
use scheduler::{ModelRegistry, SchedulerConfig};
use server::grpc::InferenceGrpcService;
use server::{http, metrics as server_metrics, AppState};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn prometheus_handle() -> PrometheusHandle {
    HANDLE
        .get_or_init(|| {
            server_metrics::init_prometheus_recorder()
                .expect("failed to install prometheus recorder")
        })
        .clone()
}

fn test_lock() -> &'static Mutex<()> {
    TEST_LOCK.get_or_init(|| Mutex::new(()))
}

fn counter_value(rendered: &str, metric_name: &str, protocol: &str, outcome: &str) -> f64 {
    rendered
        .lines()
        .find_map(|line| {
            if line.starts_with('#') || !line.starts_with(metric_name) {
                return None;
            }
            let has_protocol = line.contains(&format!("protocol=\"{protocol}\""));
            let has_outcome = line.contains(&format!("outcome=\"{outcome}\""));
            if has_protocol && has_outcome {
                line.split_whitespace().last()?.parse::<f64>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0.0)
}

struct FastBackend {
    model_name: String,
    entered: Option<Arc<Barrier>>,
    release: Option<Arc<Barrier>>,
}

impl FastBackend {
    fn new(model_name: &str) -> Self {
        Self {
            model_name: model_name.to_string(),
            entered: None,
            release: None,
        }
    }
}

impl InferenceBackend for FastBackend {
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
        _request: &GenerationRequest,
        _is_cancelled: &(dyn Fn() -> bool + Sync),
        on_token: &mut dyn FnMut(TokenEvent),
    ) -> Result<FinishReason, EngineError> {
        if let Some(entered) = &self.entered {
            entered.wait();
        }
        if let Some(release) = &self.release {
            release.wait();
        }
        on_token(TokenEvent {
            token_id: 1,
            text: "ok".into(),
            is_final: true,
            finish_reason: Some(FinishReason::Stop),
        });
        Ok(FinishReason::Stop)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_endpoint_renders_http_outcomes_and_backpressure() {
    let _guard = test_lock().lock().await;
    let prom = prometheus_handle();

    let registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 4,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    registry
        .register(Arc::new(FastBackend::new("qwen-test")))
        .unwrap();

    let state = AppState::new(Arc::clone(&registry), "qwen-test").with_metrics(prom);
    let app = http::router(state);

    let before_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(before_resp.status(), StatusCode::OK);
    let ct = before_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .expect("missing content-type")
        .to_str()
        .unwrap();
    assert!(
        ct.starts_with("text/plain"),
        "unexpected content-type: {ct}"
    );
    let before = String::from_utf8(
        before_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    let ok_before = counter_value(&before, "llm_requests_total", "http", "ok");
    let not_found_before = counter_value(&before, "llm_requests_total", "http", "not_found");
    let queue_full_before = counter_value(&before, "llm_requests_total", "http", "queue_full");

    // 1. Successful non-streaming completion
    let ok_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "prompt": "hi", "stream": false }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);

    // 2. Successful SSE streaming completion
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "prompt": "hi", "stream": true }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let _ = sse_resp.into_body().collect().await.unwrap();

    // 3. Unknown model (404)
    let nf_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "model": "nope", "prompt": "hi" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(nf_resp.status(), StatusCode::NOT_FOUND);

    // 4. Queue full (429) on a separate saturated per-model queue
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let full_registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 1,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    full_registry
        .register(Arc::new(FastBackend {
            model_name: "qwen-test".into(),
            entered: Some(Arc::clone(&entered)),
            release: Some(Arc::clone(&release)),
        }))
        .unwrap();
    let mut rx1 = full_registry
        .submit(
            GenerationRequest {
                request_id: "inflight".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();
    entered.wait();
    let mut rx2 = full_registry
        .submit(
            GenerationRequest {
                request_id: "occ".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();
    let full_app = http::router(AppState::new(Arc::clone(&full_registry), "qwen-test"));
    let full_resp = full_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "prompt": "hi" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(full_resp.status(), StatusCode::TOO_MANY_REQUESTS);

    release.wait();
    while rx1.recv().await.is_some() {}
    entered.wait();
    release.wait();
    while rx2.recv().await.is_some() {}
    full_registry.shutdown().await;

    let after_resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let after = String::from_utf8(
        after_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    assert_eq!(
        counter_value(&after, "llm_requests_total", "http", "ok") - ok_before,
        2.0,
        "expected 2 ok HTTP requests\n{after}"
    );
    assert_eq!(
        counter_value(&after, "llm_requests_total", "http", "not_found") - not_found_before,
        1.0,
        "expected 1 not_found HTTP request\n{after}"
    );
    assert_eq!(
        counter_value(&after, "llm_requests_total", "http", "queue_full") - queue_full_before,
        1.0,
        "expected 1 queue_full HTTP request\n{after}"
    );

    registry.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_records_ok_and_queue_full_outcomes() {
    let _guard = test_lock().lock().await;
    let prom = prometheus_handle();

    let before = prom.render();
    let ok_before = counter_value(&before, "llm_requests_total", "grpc", "ok");
    let full_before = counter_value(&before, "llm_requests_total", "grpc", "queue_full");

    let registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 4,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    registry
        .register(Arc::new(FastBackend::new("qwen-test")))
        .unwrap();
    let svc = InferenceGrpcService::new(AppState::new(Arc::clone(&registry), "qwen-test"));

    // 1. Unary infer
    svc.infer(tonic::Request::new(InferRequest {
        request_id: "g1".into(),
        model_name: "qwen-test".into(),
        prompt: "hi".into(),
        max_tokens: 4,
        temperature: 0.0,
    }))
    .await
    .unwrap();

    // 2. Streaming infer
    let mut stream = svc
        .stream_infer(tonic::Request::new(InferRequest {
            request_id: "g2".into(),
            model_name: "qwen-test".into(),
            prompt: "hi".into(),
            max_tokens: 4,
            temperature: 0.0,
        }))
        .await
        .unwrap()
        .into_inner();
    while let Some(chunk) = stream.next().await {
        chunk.unwrap();
    }

    // 3. Queue full
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let full_registry = Arc::new(ModelRegistry::new(SchedulerConfig {
        max_queue_size: 1,
        max_batch_size: 1,
        max_queue_delay_ms: 0,
        continuous_batching: false,
    }));
    full_registry
        .register(Arc::new(FastBackend {
            model_name: "qwen-test".into(),
            entered: Some(Arc::clone(&entered)),
            release: Some(Arc::clone(&release)),
        }))
        .unwrap();
    let mut rx1 = full_registry
        .submit(
            GenerationRequest {
                request_id: "inflight".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();
    entered.wait();
    let mut rx2 = full_registry
        .submit(
            GenerationRequest {
                request_id: "occ".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            },
            CancellationToken::new(),
        )
        .unwrap();
    let full_svc =
        InferenceGrpcService::new(AppState::new(Arc::clone(&full_registry), "qwen-test"));
    let err = full_svc
        .infer(tonic::Request::new(InferRequest {
            request_id: "g3".into(),
            model_name: "qwen-test".into(),
            prompt: "hi".into(),
            max_tokens: 4,
            temperature: 0.0,
        }))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::ResourceExhausted);

    release.wait();
    while rx1.recv().await.is_some() {}
    entered.wait();
    release.wait();
    while rx2.recv().await.is_some() {}
    full_registry.shutdown().await;

    drop(svc);
    registry.shutdown().await;

    let after = prom.render();
    assert_eq!(
        counter_value(&after, "llm_requests_total", "grpc", "ok") - ok_before,
        2.0,
        "expected 2 ok gRPC requests\n{after}"
    );
    assert_eq!(
        counter_value(&after, "llm_requests_total", "grpc", "queue_full") - full_before,
        1.0,
        "expected 1 queue_full gRPC request\n{after}"
    );
}

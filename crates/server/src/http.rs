use std::convert::Infallible;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine::{EngineError, FinishReason, GenerationRequest};
use futures::StreamExt;
use scheduler::{ModelState, SchedulerError};
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

use crate::metrics::{record_request_outcome, Outcome, Protocol, StreamOutcomeTracker};
use crate::{collect_tokens, AppState, CancelOnDropStream, DEFAULT_MAX_TOKENS};

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub stream: Option<bool>,
    pub request_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionResponse {
    pub request_id: String,
    pub model: String,
    pub text: String,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionStreamChunk {
    pub request_id: String,
    pub model: String,
    pub token_id: u32,
    pub text: String,
    pub is_final: bool,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInfoResponse {
    pub model_name: String,
    pub ready: bool,
    pub state: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ListModelsResponse {
    pub models: Vec<ModelInfoResponse>,
}

#[derive(Debug, Deserialize)]
pub struct LoadModelRequest {
    pub source: String,
    pub model_name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadModelResponse {
    pub model_name: String,
    pub ready: bool,
}

#[derive(Debug, Deserialize)]
pub struct UnloadModelRequest {
    pub model_name: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnloadModelResponse {
    pub model_name: String,
    pub unloaded: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct ErrorBody {
    error: String,
}

/// Build the HTTP/REST + SSE router backed by shared [`AppState`].
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/models/load", post(load_model))
        .route("/v1/models/unload", post(unload_model))
        .route("/v1/completions", post(completions))
        .with_state(state)
}

async fn metrics_handler(State(state): State<AppState>) -> Response {
    match &state.metrics {
        Some(handle) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            handle.render(),
        )
            .into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            "metrics recorder not configured\n",
        )
            .into_response(),
    }
}

async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(serde_json::json!({ "status": "ok" })))
}

async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    let ready_models: Vec<String> = state
        .registry
        .list_models()
        .into_iter()
        .filter(|m| m.is_ready())
        .map(|m| m.model_name)
        .collect();

    if !ready_models.is_empty() {
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ready",
                "models": ready_models,
            })),
        )
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "not_ready",
                "models": ready_models,
            })),
        )
    }
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let models = state
        .registry
        .list_models()
        .into_iter()
        .map(|m| {
            let ready = m.is_ready();
            let state = match m.state {
                ModelState::Loading => "loading".to_string(),
                ModelState::Ready => "ready".to_string(),
                ModelState::Unloading => "unloading".to_string(),
            };
            ModelInfoResponse {
                model_name: m.model_name,
                ready,
                state,
            }
        })
        .collect();

    (StatusCode::OK, Json(ListModelsResponse { models }))
}

async fn load_model(State(state): State<AppState>, Json(req): Json<LoadModelRequest>) -> Response {
    match state.registry.load_model(req.model_name, req.source).await {
        Ok(model_name) => (
            StatusCode::OK,
            Json(LoadModelResponse {
                model_name,
                ready: true,
            }),
        )
            .into_response(),
        Err(err) => scheduler_error_response(err),
    }
}

async fn unload_model(
    State(state): State<AppState>,
    Json(req): Json<UnloadModelRequest>,
) -> Response {
    match state.registry.unload_model(&req.model_name).await {
        Ok(()) => (
            StatusCode::OK,
            Json(UnloadModelResponse {
                model_name: req.model_name.trim().to_string(),
                unloaded: true,
            }),
        )
            .into_response(),
        Err(err) => scheduler_error_response(err),
    }
}

async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let request_id = req
        .request_id
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let model = req
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| state.default_model.clone());
    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    let temperature = req.temperature.unwrap_or(0.0);
    let stream = req.stream.unwrap_or(false);

    let span = tracing::info_span!("http_completion", %request_id, %model);
    let stream_span = span.clone();
    async move {
        let cancel = CancellationToken::new();
        let gen_req = GenerationRequest {
            request_id: request_id.clone(),
            model_name: model.clone(),
            prompt: req.prompt,
            max_tokens,
            temperature,
        };

        let token_rx = match state.registry.submit(gen_req, cancel.clone()) {
            Ok(rx) => rx,
            Err(err) => return map_scheduler_error(err),
        };

        if stream {
            let req_id = request_id.clone();
            let model_name = model.clone();
            let outcome = StreamOutcomeTracker::new(Protocol::Http);
            let outcome_map = outcome.clone();
            let event_stream = ReceiverStream::new(token_rx).map(move |item| {
                let event = match item {
                    Ok(token) => {
                        let chunk = CompletionStreamChunk {
                            request_id: req_id.clone(),
                            model: model_name.clone(),
                            token_id: token.token_id,
                            text: token.text,
                            is_final: token.is_final,
                            finish_reason: token.finish_reason,
                        };
                        let payload = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".into());
                        Event::default().data(payload)
                    }
                    Err(err) => {
                        outcome_map.record_once(Outcome::from_scheduler_error(&err));
                        let payload = serde_json::to_string(&ErrorBody {
                            error: err.to_string(),
                        })
                        .unwrap_or_else(|_| "{}".into());
                        Event::default().event("error").data(payload)
                    }
                };
                Ok::<Event, Infallible>(event)
            });

            let guarded = CancelOnDropStream::new(event_stream, cancel, stream_span, outcome);
            return Sse::new(guarded)
                .keep_alive(KeepAlive::default())
                .into_response();
        }

        let collected = match collect_tokens(token_rx, cancel, Protocol::Http).await {
            Ok(collected) => collected,
            Err(err) => return map_scheduler_error(err),
        };

        record_request_outcome(Protocol::Http, Outcome::Ok);

        (
            StatusCode::OK,
            Json(CompletionResponse {
                request_id,
                model,
                text: collected.text,
                completion_tokens: collected.completion_tokens,
                finish_reason: collected.finish_reason,
            }),
        )
            .into_response()
    }
    .instrument(span)
    .await
}

fn map_scheduler_error(err: SchedulerError) -> Response {
    record_request_outcome(Protocol::Http, Outcome::from_scheduler_error(&err));
    scheduler_error_response(err)
}

fn scheduler_error_response(err: SchedulerError) -> Response {
    let status = match &err {
        SchedulerError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
        SchedulerError::Engine(EngineError::ModelNotFound(_)) => StatusCode::NOT_FOUND,
        SchedulerError::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
        SchedulerError::InvalidModelSpec(_) => StatusCode::BAD_REQUEST,
        SchedulerError::ModelAlreadyLoaded(_)
        | SchedulerError::ModelLoading(_)
        | SchedulerError::ModelUnloading(_) => StatusCode::CONFLICT,
        SchedulerError::LoaderUnavailable => StatusCode::NOT_IMPLEMENTED,
        SchedulerError::Cancelled | SchedulerError::Engine(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };

    (
        status,
        Json(ErrorBody {
            error: err.to_string(),
        }),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use engine::{FinishReason, GenerationRequest, TokenEvent};
    use http_body_util::BodyExt;
    use scheduler::{ModelRegistry, SchedulerConfig};
    use tower::ServiceExt;

    use super::*;
    use crate::test_support::{DummyBackend, DummyLoader};

    fn test_state_with_backend(
        backend: DummyBackend,
        default_model: &str,
        max_queue_size: usize,
    ) -> AppState {
        let config = SchedulerConfig {
            max_queue_size,
            max_batch_size: 1,
            max_queue_delay_ms: 0,
            continuous_batching: false,
        };
        let registry = Arc::new(ModelRegistry::new(config));
        registry.register(Arc::new(backend)).unwrap();
        AppState::new(registry, default_model)
    }

    #[tokio::test]
    async fn healthz_and_readyz_endpoints() {
        let state = test_state_with_backend(DummyBackend::new("test-model"), "test-model", 4);
        let app = router(state.clone());

        let health_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health_resp.status(), StatusCode::OK);
        let body = health_resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ok");

        let ready_resp = app
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ready_resp.status(), StatusCode::OK);
        let body = ready_resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ready");
        assert_eq!(json["models"], serde_json::json!(["test-model"]));

        state.registry.shutdown().await;

        let empty_registry = Arc::new(ModelRegistry::new(SchedulerConfig::default()));
        let not_ready_resp = router(AppState::new(empty_registry, "test-model"))
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(not_ready_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn completions_non_streaming_collects_tokens() {
        let backend = DummyBackend::new("test-model").with_events(vec![
            TokenEvent {
                token_id: 1,
                text: "Hello".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 2,
                text: " world".into(),
                is_final: false,
                finish_reason: None,
            },
            // Zero-text EOS stop sentinel must not inflate completion_tokens.
            TokenEvent {
                token_id: 151_645,
                text: String::new(),
                is_final: true,
                finish_reason: Some(FinishReason::Stop),
            },
        ]);
        let seen_req = backend.last_request();
        let state = test_state_with_backend(backend, "test-model", 4);
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "request_id": "req-123",
                    "prompt": "Hi",
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": false
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let parsed: CompletionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed.request_id, "req-123");
        assert_eq!(parsed.model, "test-model");
        assert_eq!(parsed.text, "Hello world");
        assert_eq!(parsed.completion_tokens, 2);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);

        let captured = seen_req.lock().unwrap().clone().unwrap();
        assert_eq!(captured.request_id, "req-123");
        assert_eq!(captured.model_name, "test-model");
        assert_eq!(captured.prompt, "Hi");

        state.registry.shutdown().await;
    }

    #[tokio::test]
    async fn completions_sse_streaming_emits_chunks() {
        let backend = DummyBackend::new("test-model").with_events(vec![
            TokenEvent {
                token_id: 10,
                text: "foo".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 11,
                text: "bar".into(),
                is_final: true,
                finish_reason: Some(FinishReason::Length),
            },
        ]);
        let state = test_state_with_backend(backend, "test-model", 4);
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "request_id": "sse-1",
                    "prompt": "test",
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let content_type = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(content_type.starts_with("text/event-stream"));

        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();
        let chunks: Vec<CompletionStreamChunk> = body_str
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|json| serde_json::from_str(json).unwrap())
            .collect();

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "foo");
        assert!(!chunks[0].is_final);
        assert_eq!(chunks[1].text, "bar");
        assert!(chunks[1].is_final);
        assert_eq!(chunks[1].finish_reason, Some(FinishReason::Length));

        state.registry.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_returns_429_when_queue_full() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = DummyBackend::new("test-model")
            .with_barriers(Arc::clone(&entered), Arc::clone(&release));
        let state = test_state_with_backend(backend, "test-model", 1);

        // Hold the worker busy on request 1, then fill the 1-slot queue with request 2.
        let mut rx1 = state
            .registry
            .submit(
                GenerationRequest {
                    request_id: "inflight".into(),
                    model_name: "test-model".into(),
                    prompt: "hi".into(),
                    max_tokens: 4,
                    temperature: 0.0,
                },
                CancellationToken::new(),
            )
            .unwrap();
        entered.wait();

        let mut rx2 = state
            .registry
            .submit(
                GenerationRequest {
                    request_id: "occupant".into(),
                    model_name: "test-model".into(),
                    prompt: "hi".into(),
                    max_tokens: 4,
                    temperature: 0.0,
                },
                CancellationToken::new(),
            )
            .unwrap();

        let app = router(state.clone());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "prompt": "overflow"
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

        // Drain held requests cleanly.
        release.wait();
        while rx1.recv().await.is_some() {}
        entered.wait();
        release.wait();
        while rx2.recv().await.is_some() {}
        state.registry.shutdown().await;
    }

    #[tokio::test]
    async fn completions_returns_404_for_unknown_model() {
        let state = test_state_with_backend(DummyBackend::new("test-model"), "test-model", 4);
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "missing-model",
                    "prompt": "hello"
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        state.registry.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sse_stream_drop_cancels_token() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = DummyBackend::new("test-model")
            .with_events(vec![
                TokenEvent {
                    token_id: 1,
                    text: "t1".into(),
                    is_final: false,
                    finish_reason: None,
                },
                TokenEvent {
                    token_id: 2,
                    text: "t2".into(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                },
            ])
            .with_barriers(Arc::clone(&entered), Arc::clone(&release));
        let cancelled = backend.cancelled_flag();
        let state = test_state_with_backend(backend, "test-model", 4);
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "prompt": "stream cancel",
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        entered.wait();

        // Dropping the HTTP response body simulates client disconnect before the second token.
        drop(resp);
        release.wait();

        state.registry.shutdown().await;
        assert!(cancelled.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn dynamic_model_load_list_route_and_unload_endpoints() {
        let mut loader = DummyLoader::new();
        loader.fail_source = Some("bad/source".to_string());
        let registry = Arc::new(ModelRegistry::with_loader(
            SchedulerConfig {
                max_queue_size: 8,
                max_batch_size: 1,
                max_queue_delay_ms: 0,
                continuous_batching: false,
            },
            Arc::new(loader),
        ));
        let state = AppState::new(Arc::clone(&registry), "Qwen/Qwen2.5-0.5B-Instruct");
        let app = router(state);

        // Initially empty -> /readyz 503, /v1/models empty.
        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let listed: ListModelsResponse =
            serde_json::from_slice(&list_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(listed.models.is_empty());

        // Load two models: one with a slash-containing HF name, one with a custom alias.
        let load1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "source": "Qwen/Qwen2.5-0.5B-Instruct" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(load1.status(), StatusCode::OK);
        let load1_body: LoadModelResponse =
            serde_json::from_slice(&load1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(load1_body.model_name, "Qwen/Qwen2.5-0.5B-Instruct");
        assert!(load1_body.ready);

        let load2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "source": "Qwen/Qwen2.5-1.5B-Instruct",
                            "model_name": "qwen-1.5b"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(load2.status(), StatusCode::OK);
        let load2_body: LoadModelResponse =
            serde_json::from_slice(&load2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(load2_body.model_name, "qwen-1.5b");

        // Duplicate load returns 409 Conflict; empty source returns 400; missing source returns 404.
        let dup = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "source": "Qwen/Qwen2.5-0.5B-Instruct" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup.status(), StatusCode::CONFLICT);

        let bad_req = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "source": "  " }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_req.status(), StatusCode::BAD_REQUEST);

        let not_found_src = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "source": "bad/source" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(not_found_src.status(), StatusCode::NOT_FOUND);

        // Route completions to each model independently.
        let comp_a = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "Qwen/Qwen2.5-0.5B-Instruct",
                            "prompt": "hi"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(comp_a.status(), StatusCode::OK);
        let comp_a_body: CompletionResponse =
            serde_json::from_slice(&comp_a.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(comp_a_body.text, "Qwen/Qwen2.5-0.5B-Instruct:ok");

        let comp_b = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "qwen-1.5b",
                            "prompt": "hi"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(comp_b.status(), StatusCode::OK);
        let comp_b_body: CompletionResponse =
            serde_json::from_slice(&comp_b.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(comp_b_body.text, "qwen-1.5b:ok");

        // Unload the slash-containing model via JSON body -> 200, then completions -> 404,
        // while qwen-1.5b remains ready.
        let unload = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/unload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "model_name": "Qwen/Qwen2.5-0.5B-Instruct" })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unload.status(), StatusCode::OK);
        let unload_body: UnloadModelResponse =
            serde_json::from_slice(&unload.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(unload_body.model_name, "Qwen/Qwen2.5-0.5B-Instruct");
        assert!(unload_body.unloaded);

        let after_unload = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "Qwen/Qwen2.5-0.5B-Instruct",
                            "prompt": "hi"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(after_unload.status(), StatusCode::NOT_FOUND);

        let unload_missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/unload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "model_name": "does-not-exist" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unload_missing.status(), StatusCode::NOT_FOUND);

        let unload_empty = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/unload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "model_name": "   " }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unload_empty.status(), StatusCode::BAD_REQUEST);

        // Unconfigured loader returns 501 Not Implemented.
        let no_loader_app = router(AppState::new(
            Arc::new(ModelRegistry::new(SchedulerConfig::default())),
            "default",
        ));
        let unimpl = no_loader_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "source": "org/model" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unimpl.status(), StatusCode::NOT_IMPLEMENTED);

        registry.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unload_returns_409_conflict_while_model_is_loading() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let mut loader = DummyLoader::new();
        loader.pause_entered = Some(Arc::clone(&entered));
        loader.pause_release = Some(Arc::clone(&release));

        let registry = Arc::new(ModelRegistry::with_loader(
            SchedulerConfig::default(),
            Arc::new(loader),
        ));
        let app = router(AppState::new(Arc::clone(&registry), "slow-model"));

        let load_app = app.clone();
        let load_task = tokio::spawn(async move {
            load_app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/models/load")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::json!({ "source": "slow-model" }).to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
        });
        entered.wait();

        let unload_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/unload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({ "model_name": "slow-model" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unload_resp.status(), StatusCode::CONFLICT);

        release.wait();
        let load_resp = load_task.await.unwrap();
        assert_eq!(load_resp.status(), StatusCode::OK);
        registry.shutdown().await;
    }
}

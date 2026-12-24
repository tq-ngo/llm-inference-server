use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine::{EngineError, FinishReason, GenerationRequest};
use futures::StreamExt;
use scheduler::SchedulerError;
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

use crate::metrics::{outcome_for_error, record_request_outcome};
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
    if state.registry.is_ready(&state.default_model) {
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ready",
                "model": state.default_model,
            })),
        )
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "not_ready",
                "model": state.default_model,
            })),
        )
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
        if let Err(err) = state.registry.get(&model) {
            return map_scheduler_error(SchedulerError::Engine(err));
        }

        let cancel = CancellationToken::new();
        let gen_req = GenerationRequest {
            request_id: request_id.clone(),
            model_name: model.clone(),
            prompt: req.prompt,
            max_tokens,
            temperature,
        };

        let token_rx = match state.scheduler.submit(gen_req, cancel.clone()) {
            Ok(rx) => rx,
            Err(err) => return map_scheduler_error(err),
        };

        if stream {
            let req_id = request_id.clone();
            let model_name = model.clone();
            let saw_error = Arc::new(AtomicBool::new(false));
            let saw_error_map = Arc::clone(&saw_error);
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
                        if !saw_error_map.swap(true, Ordering::AcqRel) {
                            record_request_outcome("http", outcome_for_error(&err));
                        }
                        let payload = serde_json::to_string(&ErrorBody {
                            error: err.to_string(),
                        })
                        .unwrap_or_else(|_| "{}".into());
                        Event::default().event("error").data(payload)
                    }
                };
                Ok::<Event, Infallible>(event)
            });

            let guarded =
                CancelOnDropStream::new(event_stream, cancel, stream_span, "http", saw_error);
            return Sse::new(guarded)
                .keep_alive(KeepAlive::default())
                .into_response();
        }

        let collected = match collect_tokens(token_rx, cancel).await {
            Ok(collected) => collected,
            Err(err) => return map_scheduler_error(err),
        };

        record_request_outcome("http", "ok");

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
    record_request_outcome("http", outcome_for_error(&err));
    let status = match &err {
        SchedulerError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
        SchedulerError::Engine(EngineError::ModelNotFound(_)) => StatusCode::NOT_FOUND,
        SchedulerError::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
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
    use std::sync::Arc;

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use engine::{FinishReason, GenerationRequest, TokenEvent};
    use http_body_util::BodyExt;
    use scheduler::{ModelRegistry, SchedulerConfig, SchedulerHandle};
    use tower::ServiceExt;

    use super::*;
    use crate::test_support::DummyBackend;

    fn test_state(
        backend_model: &str,
        default_model: &str,
        max_queue_size: usize,
    ) -> (AppState, tokio::sync::mpsc::Receiver<scheduler::ScheduledRequest>) {
        let config = SchedulerConfig {
            max_queue_size,
            ..Default::default()
        };
        let (scheduler, rx) = SchedulerHandle::new(&config);
        let registry = Arc::new(ModelRegistry::new(Arc::new(DummyBackend::new(backend_model))));
        (AppState::new(scheduler, registry, default_model), rx)
    }

    #[tokio::test]
    async fn healthz_and_readyz_endpoints() {
        let (state, _rx) = test_state("test-model", "test-model", 4);
        let app = router(state);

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

        let (not_ready_state, _rx2) = test_state("other-model", "test-model", 4);
        let not_ready_resp = router(not_ready_state)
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
        let (state, mut rx) = test_state("test-model", "test-model", 4);
        let app = router(state);

        let worker = tokio::spawn(async move {
            let scheduled = rx.recv().await.unwrap();
            assert_eq!(scheduled.request.request_id, "req-123");
            assert_eq!(scheduled.request.model_name, "test-model");
            assert_eq!(scheduled.request.prompt, "Hi");
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 1,
                    text: "Hello".into(),
                    is_final: false,
                    finish_reason: None,
                }))
                .await
                .unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 2,
                    text: " world".into(),
                    is_final: false,
                    finish_reason: None,
                }))
                .await
                .unwrap();
            // Zero-text EOS stop sentinel must not inflate completion_tokens.
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 151_645,
                    text: String::new(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                }))
                .await
                .unwrap();
        });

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

        worker.await.unwrap();
    }

    #[tokio::test]
    async fn completions_sse_streaming_emits_chunks() {
        let (state, mut rx) = test_state("test-model", "test-model", 4);
        let app = router(state);

        let worker = tokio::spawn(async move {
            let scheduled = rx.recv().await.unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 10,
                    text: "foo".into(),
                    is_final: false,
                    finish_reason: None,
                }))
                .await
                .unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 11,
                    text: "bar".into(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Length),
                }))
                .await
                .unwrap();
        });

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

        worker.await.unwrap();
    }

    #[tokio::test]
    async fn completions_returns_429_when_queue_full() {
        let (state, _rx) = test_state("test-model", "test-model", 1);
        // Saturate the bounded queue of size 1.
        state
            .scheduler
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

        let app = router(state);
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
    }

    #[tokio::test]
    async fn completions_returns_404_for_unknown_model() {
        let (state, _rx) = test_state("test-model", "test-model", 4);
        let app = router(state);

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
    }

    #[tokio::test]
    async fn sse_stream_drop_cancels_token() {
        let (state, mut rx) = test_state("test-model", "test-model", 4);
        let app = router(state);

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

        let scheduled = rx.recv().await.unwrap();
        assert!(!scheduled.cancel.is_cancelled());

        // Dropping the HTTP response body simulates client disconnect.
        drop(resp);
        assert!(scheduled.cancel.is_cancelled());
    }
}

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use engine::{EngineError, GenerationRequest, InferenceBackend, TokenEvent};
use futures::{Stream, StreamExt};
use proto::inference::v1::inference_service_server::{InferenceService, InferenceServiceServer};
use proto::inference::v1::{
    InferRequest, InferResponse, InferStreamChunk, ModelReadyRequest, ModelReadyResponse,
    ServerLiveRequest, ServerLiveResponse,
};
use scheduler::SchedulerError;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::Instrument;
use uuid::Uuid;

use crate::metrics::{outcome_for_error, record_request_outcome};
use crate::{
    collect_tokens, finish_reason_as_str, AppState, CancelOnDropStream, DEFAULT_MAX_TOKENS,
};

struct SubmittedInfer {
    request_id: String,
    model_name: String,
    prompt: String,
    backend: Arc<dyn InferenceBackend>,
    cancel: CancellationToken,
    token_rx: mpsc::Receiver<Result<TokenEvent, SchedulerError>>,
}

/// Tonic gRPC implementation of `inference.v1.InferenceService`.
#[derive(Clone)]
pub struct InferenceGrpcService {
    state: AppState,
}

impl InferenceGrpcService {
    pub fn new(state: AppState) -> Self {
        Self { state }
    }

    pub fn into_server(self) -> InferenceServiceServer<Self> {
        InferenceServiceServer::new(self)
    }

    #[allow(clippy::result_large_err)]
    fn prepare_and_submit(&self, req: InferRequest) -> Result<SubmittedInfer, Status> {
        let request_id = if req.request_id.is_empty() {
            Uuid::new_v4().to_string()
        } else {
            req.request_id
        };
        let model_name = if req.model_name.is_empty() {
            self.state.default_model.clone()
        } else {
            req.model_name
        };
        let max_tokens = if req.max_tokens == 0 {
            DEFAULT_MAX_TOKENS
        } else {
            req.max_tokens as usize
        };

        let backend = self
            .state
            .registry
            .get(&model_name)
            .map_err(|err| map_grpc_error(SchedulerError::Engine(err)))?;

        let cancel = CancellationToken::new();
        let gen_req = GenerationRequest {
            request_id: request_id.clone(),
            model_name: model_name.clone(),
            prompt: req.prompt.clone(),
            max_tokens,
            temperature: req.temperature,
        };

        let token_rx = self
            .state
            .scheduler
            .submit(gen_req, cancel.clone())
            .map_err(map_grpc_error)?;

        Ok(SubmittedInfer {
            request_id,
            model_name,
            prompt: req.prompt,
            backend,
            cancel,
            token_rx,
        })
    }
}

#[tonic::async_trait]
impl InferenceService for InferenceGrpcService {
    async fn server_live(
        &self,
        _request: Request<ServerLiveRequest>,
    ) -> Result<Response<ServerLiveResponse>, Status> {
        Ok(Response::new(ServerLiveResponse { live: true }))
    }

    async fn model_ready(
        &self,
        request: Request<ModelReadyRequest>,
    ) -> Result<Response<ModelReadyResponse>, Status> {
        let model_name = request.into_inner().model_name;
        let ready = self.state.registry.is_ready(&model_name);
        Ok(Response::new(ModelReadyResponse { ready }))
    }

    async fn infer(
        &self,
        request: Request<InferRequest>,
    ) -> Result<Response<InferResponse>, Status> {
        let submitted = self.prepare_and_submit(request.into_inner())?;
        let span = tracing::info_span!(
            "grpc_infer",
            request_id = %submitted.request_id,
            model_name = %submitted.model_name
        );

        async move {
            let prompt_tokens = submitted
                .backend
                .encode(&submitted.prompt)
                .map(|ids| ids.len() as u32)
                .unwrap_or(0);

            let collected = collect_tokens(submitted.token_rx, submitted.cancel)
                .await
                .map_err(map_grpc_error)?;

            record_request_outcome("grpc", "ok");

            Ok(Response::new(InferResponse {
                request_id: submitted.request_id,
                model_name: submitted.model_name,
                text: collected.text,
                prompt_tokens,
                completion_tokens: u32::try_from(collected.completion_tokens).unwrap_or(u32::MAX),
                finish_reason: finish_reason_as_str(collected.finish_reason).to_string(),
            }))
        }
        .instrument(span)
        .await
    }

    type StreamInferStream =
        Pin<Box<dyn Stream<Item = Result<InferStreamChunk, Status>> + Send + 'static>>;

    #[allow(clippy::result_large_err)]
    async fn stream_infer(
        &self,
        request: Request<InferRequest>,
    ) -> Result<Response<Self::StreamInferStream>, Status> {
        let submitted = self.prepare_and_submit(request.into_inner())?;
        let span = tracing::info_span!(
            "grpc_stream_infer",
            request_id = %submitted.request_id,
            model_name = %submitted.model_name
        );
        let stream_span = span.clone();

        async move {
            let req_id = submitted.request_id;
            let saw_error = Arc::new(AtomicBool::new(false));
            let saw_error_map = Arc::clone(&saw_error);
            let chunk_stream = ReceiverStream::new(submitted.token_rx).map(move |item| match item {
                Ok(token) => Ok(InferStreamChunk {
                    request_id: req_id.clone(),
                    token_text: token.text,
                    is_final: token.is_final,
                    finish_reason: token
                        .finish_reason
                        .map(|r| finish_reason_as_str(r).to_string())
                        .unwrap_or_default(),
                }),
                Err(err) => {
                    if !saw_error_map.swap(true, Ordering::AcqRel) {
                        record_request_outcome("grpc", outcome_for_error(&err));
                    }
                    Err(map_grpc_status(&err))
                }
            });

            let guarded = CancelOnDropStream::new(
                chunk_stream,
                submitted.cancel,
                stream_span,
                "grpc",
                saw_error,
            );
            Ok(Response::new(Box::pin(guarded) as Self::StreamInferStream))
        }
        .instrument(span)
        .await
    }
}

fn map_grpc_error(err: SchedulerError) -> Status {
    record_request_outcome("grpc", outcome_for_error(&err));
    map_grpc_status(&err)
}

fn map_grpc_status(err: &SchedulerError) -> Status {
    match err {
        SchedulerError::QueueFull => Status::resource_exhausted(err.to_string()),
        SchedulerError::Engine(EngineError::ModelNotFound(_)) => Status::not_found(err.to_string()),
        SchedulerError::ShuttingDown => Status::unavailable(err.to_string()),
        SchedulerError::Cancelled => Status::cancelled(err.to_string()),
        SchedulerError::Engine(_) => Status::internal(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine::{FinishReason, GenerationRequest, TokenEvent};
    use futures::StreamExt;
    use scheduler::{ModelRegistry, SchedulerConfig, SchedulerHandle};
    use tonic::Code;

    use super::*;
    use crate::test_support::DummyBackend;

    fn test_service(
        model_name: &str,
        max_queue_size: usize,
    ) -> (
        InferenceGrpcService,
        tokio::sync::mpsc::Receiver<scheduler::ScheduledRequest>,
    ) {
        let config = SchedulerConfig {
            max_queue_size,
            ..Default::default()
        };
        let (scheduler, rx) = SchedulerHandle::new(&config);
        let registry = Arc::new(ModelRegistry::new(Arc::new(DummyBackend::new(model_name))));
        let state = AppState::new(scheduler, registry, model_name);
        (InferenceGrpcService::new(state), rx)
    }

    #[tokio::test]
    async fn server_live_and_model_ready() {
        let (svc, _rx) = test_service("qwen-test", 4);

        let live = svc
            .server_live(Request::new(ServerLiveRequest {}))
            .await
            .unwrap()
            .into_inner();
        assert!(live.live);

        let ready = svc
            .model_ready(Request::new(ModelReadyRequest {
                model_name: "qwen-test".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(ready.ready);

        let not_ready = svc
            .model_ready(Request::new(ModelReadyRequest {
                model_name: "other-model".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(!not_ready.ready);
    }

    #[tokio::test]
    async fn infer_collects_tokens_and_defaults_empty_fields() {
        let (svc, mut rx) = test_service("qwen-test", 4);

        let worker = tokio::spawn(async move {
            let scheduled = rx.recv().await.unwrap();
            assert!(!scheduled.request.request_id.is_empty());
            assert_eq!(scheduled.request.model_name, "qwen-test");
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 1,
                    text: "Rust".into(),
                    is_final: false,
                    finish_reason: None,
                }))
                .await
                .unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 2,
                    text: "!".into(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Stop),
                }))
                .await
                .unwrap();
        });

        let resp = svc
            .infer(Request::new(InferRequest {
                request_id: String::new(),
                model_name: String::new(),
                prompt: "hello".into(),
                max_tokens: 16,
                temperature: 0.0,
            }))
            .await
            .unwrap()
            .into_inner();

        assert!(!resp.request_id.is_empty());
        assert_eq!(resp.model_name, "qwen-test");
        assert_eq!(resp.text, "Rust!");
        assert_eq!(resp.prompt_tokens, 5);
        assert_eq!(resp.completion_tokens, 2);
        assert_eq!(resp.finish_reason, "stop");

        worker.await.unwrap();
    }

    #[tokio::test]
    async fn stream_infer_yields_chunks() {
        let (svc, mut rx) = test_service("qwen-test", 4);

        let worker = tokio::spawn(async move {
            let scheduled = rx.recv().await.unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 7,
                    text: "tok1".into(),
                    is_final: false,
                    finish_reason: None,
                }))
                .await
                .unwrap();
            scheduled
                .token_tx
                .send(Ok(TokenEvent {
                    token_id: 8,
                    text: "tok2".into(),
                    is_final: true,
                    finish_reason: Some(FinishReason::Length),
                }))
                .await
                .unwrap();
        });

        let mut stream = svc
            .stream_infer(Request::new(InferRequest {
                request_id: "grpc-stream-1".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap()
            .into_inner();

        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.request_id, "grpc-stream-1");
        assert_eq!(first.token_text, "tok1");
        assert!(!first.is_final);

        let second = stream.next().await.unwrap().unwrap();
        assert_eq!(second.token_text, "tok2");
        assert!(second.is_final);
        assert_eq!(second.finish_reason, "length");
        assert!(stream.next().await.is_none());

        worker.await.unwrap();
    }

    #[tokio::test]
    async fn stream_infer_drop_cancels_token() {
        let (svc, mut rx) = test_service("qwen-test", 4);

        let stream = svc
            .stream_infer(Request::new(InferRequest {
                request_id: "grpc-stream-cancel".into(),
                model_name: "qwen-test".into(),
                prompt: "cancel me".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap()
            .into_inner();

        let scheduled = rx.recv().await.unwrap();
        assert!(!scheduled.cancel.is_cancelled());
        drop(stream);
        assert!(scheduled.cancel.is_cancelled());
    }

    #[tokio::test]
    async fn infer_returns_resource_exhausted_when_queue_full() {
        let (svc, _rx) = test_service("qwen-test", 1);

        // Fill the single queue slot.
        svc.state
            .scheduler
            .submit(
                GenerationRequest {
                    request_id: "occupant".into(),
                    model_name: "qwen-test".into(),
                    prompt: "hi".into(),
                    max_tokens: 4,
                    temperature: 0.0,
                },
                CancellationToken::new(),
            )
            .unwrap();

        let err = svc
            .infer(Request::new(InferRequest {
                request_id: "overflow".into(),
                model_name: "qwen-test".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap_err();
        assert_eq!(err.code(), Code::ResourceExhausted);
    }
}

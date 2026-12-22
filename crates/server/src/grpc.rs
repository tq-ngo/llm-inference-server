use std::pin::Pin;

use engine::{EngineError, FinishReason, GenerationRequest};
use futures::{Stream, StreamExt};
use proto::inference::v1::inference_service_server::{InferenceService, InferenceServiceServer};
use proto::inference::v1::{
    InferRequest, InferResponse, InferStreamChunk, ModelReadyRequest, ModelReadyResponse,
    ServerLiveRequest, ServerLiveResponse,
};
use scheduler::SchedulerError;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::Instrument;
use uuid::Uuid;

use crate::{finish_reason_as_str, AppState, CancelOnDrop, CancelOnDropStream, DEFAULT_MAX_TOKENS};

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
        let req = request.into_inner();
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

        let span = tracing::info_span!("grpc_infer", %request_id, %model_name);
        async move {
            let backend = self
                .state
                .registry
                .get(&model_name)
                .map_err(|err| map_grpc_error(SchedulerError::Engine(err)))?;
            let prompt_tokens = backend
                .encode(&req.prompt)
                .map(|ids| ids.len() as u32)
                .unwrap_or(0);

            let cancel = CancellationToken::new();
            let gen_req = GenerationRequest {
                request_id: request_id.clone(),
                model_name: model_name.clone(),
                prompt: req.prompt,
                max_tokens,
                temperature: req.temperature,
            };

            let mut token_rx = self
                .state
                .scheduler
                .submit(gen_req, cancel.clone())
                .map_err(map_grpc_error)?;

            let mut guard = CancelOnDrop::new(cancel);
            let mut text = String::new();
            let mut completion_tokens = 0u32;
            let mut finish_reason = FinishReason::Stop;

            while let Some(item) = token_rx.recv().await {
                match item {
                    Ok(token) => {
                        text.push_str(&token.text);
                        completion_tokens = completion_tokens.saturating_add(1);
                        if let Some(reason) = token.finish_reason {
                            finish_reason = reason;
                        }
                    }
                    Err(err) => {
                        guard.disarm();
                        return Err(map_grpc_error(err));
                    }
                }
            }

            guard.disarm();
            Ok(Response::new(InferResponse {
                request_id,
                model_name,
                text,
                prompt_tokens,
                completion_tokens,
                finish_reason: finish_reason_as_str(finish_reason).to_string(),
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
        let req = request.into_inner();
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

        let span = tracing::info_span!("grpc_stream_infer", %request_id, %model_name);
        async move {
            self.state
                .registry
                .get(&model_name)
                .map_err(|err| map_grpc_error(SchedulerError::Engine(err)))?;

            let cancel = CancellationToken::new();
            let gen_req = GenerationRequest {
                request_id: request_id.clone(),
                model_name,
                prompt: req.prompt,
                max_tokens,
                temperature: req.temperature,
            };

            let token_rx = self
                .state
                .scheduler
                .submit(gen_req, cancel.clone())
                .map_err(map_grpc_error)?;

            let req_id = request_id.clone();
            let chunk_stream = ReceiverStream::new(token_rx).map(move |item| match item {
                Ok(token) => Ok(InferStreamChunk {
                    request_id: req_id.clone(),
                    token_text: token.text,
                    is_final: token.is_final,
                    finish_reason: token
                        .finish_reason
                        .map(|r| finish_reason_as_str(r).to_string())
                        .unwrap_or_default(),
                }),
                Err(err) => Err(map_grpc_error(err)),
            });

            let guarded = CancelOnDropStream::new(chunk_stream, cancel);
            Ok(Response::new(Box::pin(guarded) as Self::StreamInferStream))
        }
        .instrument(span)
        .await
    }
}

fn map_grpc_error(err: SchedulerError) -> Status {
    match &err {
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

    use engine::{EngineError, FinishReason, GenerationRequest, InferenceBackend, TokenEvent};
    use futures::StreamExt;
    use scheduler::{ModelRegistry, SchedulerConfig, SchedulerHandle};
    use tonic::Code;

    use super::*;

    struct DummyBackend {
        name: String,
    }

    impl DummyBackend {
        fn new(name: &str) -> Self {
            Self {
                name: name.to_string(),
            }
        }
    }

    impl InferenceBackend for DummyBackend {
        fn model_name(&self) -> &str {
            &self.name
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
            _on_token: &mut dyn FnMut(TokenEvent),
        ) -> Result<FinishReason, EngineError> {
            Ok(FinishReason::Stop)
        }
    }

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

use std::pin::Pin;
use std::sync::Arc;

use engine::{EngineError, GenerationRequest, InferenceBackend, TokenEvent};
use futures::{Stream, StreamExt};
use proto::inference::v1::inference_service_server::{InferenceService, InferenceServiceServer};
use proto::inference::v1::{
    InferRequest, InferResponse, InferStreamChunk, ListModelsRequest, ListModelsResponse,
    LoadModelRequest, LoadModelResponse, ModelInfo, ModelReadyRequest, ModelReadyResponse,
    ServerLiveRequest, ServerLiveResponse, UnloadModelRequest, UnloadModelResponse,
};
use scheduler::SchedulerError;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::Instrument;
use uuid::Uuid;

use crate::metrics::{record_request_outcome, Outcome, Protocol, StreamOutcomeTracker};
use crate::{
    collect_tokens, finish_reason_as_str, AppState, CancelOnDropStream, DEFAULT_MAX_TOKENS,
};

struct SubmittedInfer {
    request_id: String,
    model_name: String,
    prompt: String,
    backend: Option<Arc<dyn InferenceBackend>>,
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

        let backend = self.state.registry.get(&model_name).ok();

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
            .registry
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

    async fn list_models(
        &self,
        _request: Request<ListModelsRequest>,
    ) -> Result<Response<ListModelsResponse>, Status> {
        let models = self
            .state
            .registry
            .list_models()
            .into_iter()
            .map(|m| ModelInfo {
                ready: m.is_ready(),
                model_name: m.model_name,
            })
            .collect();
        Ok(Response::new(ListModelsResponse { models }))
    }

    async fn load_model(
        &self,
        request: Request<LoadModelRequest>,
    ) -> Result<Response<LoadModelResponse>, Status> {
        let req = request.into_inner();
        let model_name = (!req.model_name.trim().is_empty()).then_some(req.model_name);
        let loaded_name = self
            .state
            .registry
            .load_model(model_name, req.source)
            .await
            .map_err(|err| map_grpc_status(&err))?;

        Ok(Response::new(LoadModelResponse {
            model_name: loaded_name,
            ready: true,
        }))
    }

    async fn unload_model(
        &self,
        request: Request<UnloadModelRequest>,
    ) -> Result<Response<UnloadModelResponse>, Status> {
        let raw_name = request.into_inner().model_name;
        self.state
            .registry
            .unload_model(&raw_name)
            .await
            .map_err(|err| map_grpc_status(&err))?;

        Ok(Response::new(UnloadModelResponse {
            model_name: raw_name.trim().to_string(),
            unloaded: true,
        }))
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
                .as_ref()
                .and_then(|b| b.encode(&submitted.prompt).ok())
                .map(|ids| ids.len() as u32)
                .unwrap_or(0);

            let collected = collect_tokens(submitted.token_rx, submitted.cancel, Protocol::Grpc)
                .await
                .map_err(map_grpc_error)?;

            record_request_outcome(Protocol::Grpc, Outcome::Ok);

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
            let outcome = StreamOutcomeTracker::new(Protocol::Grpc);
            let outcome_map = outcome.clone();
            let chunk_stream =
                ReceiverStream::new(submitted.token_rx).map(move |item| match item {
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
                        outcome_map.record_once(Outcome::from_scheduler_error(&err));
                        Err(map_grpc_status(&err))
                    }
                });

            let guarded =
                CancelOnDropStream::new(chunk_stream, submitted.cancel, stream_span, outcome);
            Ok(Response::new(Box::pin(guarded) as Self::StreamInferStream))
        }
        .instrument(span)
        .await
    }
}

fn map_grpc_error(err: SchedulerError) -> Status {
    record_request_outcome(Protocol::Grpc, Outcome::from_scheduler_error(&err));
    map_grpc_status(&err)
}

fn map_grpc_status(err: &SchedulerError) -> Status {
    match err {
        SchedulerError::QueueFull => Status::resource_exhausted(err.to_string()),
        SchedulerError::Engine(EngineError::ModelNotFound(_)) => Status::not_found(err.to_string()),
        SchedulerError::ShuttingDown => Status::unavailable(err.to_string()),
        SchedulerError::Cancelled => Status::cancelled(err.to_string()),
        SchedulerError::ModelAlreadyLoaded(_) => Status::already_exists(err.to_string()),
        SchedulerError::ModelLoading(_) | SchedulerError::ModelUnloading(_) => {
            Status::failed_precondition(err.to_string())
        }
        SchedulerError::LoaderUnavailable => Status::unimplemented(err.to_string()),
        SchedulerError::InvalidModelSpec(_) => Status::invalid_argument(err.to_string()),
        SchedulerError::Engine(_) => Status::internal(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use engine::{FinishReason, GenerationRequest, TokenEvent};
    use futures::StreamExt;
    use scheduler::{ModelRegistry, SchedulerConfig};
    use tonic::Code;

    use super::*;
    use crate::test_support::{DummyBackend, DummyLoader};

    fn test_service_with_backend(
        backend: DummyBackend,
        default_model: &str,
        max_queue_size: usize,
    ) -> InferenceGrpcService {
        let config = SchedulerConfig {
            max_queue_size,
            max_batch_size: 1,
            max_queue_delay_ms: 0,
            continuous_batching: false,
        };
        let registry = Arc::new(ModelRegistry::new(config));
        registry.register(Arc::new(backend)).unwrap();
        let state = AppState::new(registry, default_model);
        InferenceGrpcService::new(state)
    }

    #[tokio::test]
    async fn server_live_and_model_ready() {
        let svc = test_service_with_backend(DummyBackend::new("qwen-test"), "qwen-test", 4);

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

        svc.state.registry.shutdown().await;
    }

    #[tokio::test]
    async fn infer_collects_tokens_and_defaults_empty_fields() {
        let backend = DummyBackend::new("qwen-test").with_events(vec![
            TokenEvent {
                token_id: 1,
                text: "Rust".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 2,
                text: "!".into(),
                is_final: true,
                finish_reason: Some(FinishReason::Stop),
            },
        ]);
        let svc = test_service_with_backend(backend, "qwen-test", 4);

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

        svc.state.registry.shutdown().await;
    }

    #[tokio::test]
    async fn stream_infer_yields_chunks() {
        let backend = DummyBackend::new("qwen-test").with_events(vec![
            TokenEvent {
                token_id: 7,
                text: "tok1".into(),
                is_final: false,
                finish_reason: None,
            },
            TokenEvent {
                token_id: 8,
                text: "tok2".into(),
                is_final: true,
                finish_reason: Some(FinishReason::Length),
            },
        ]);
        let svc = test_service_with_backend(backend, "qwen-test", 4);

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

        svc.state.registry.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_infer_drop_cancels_token() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = DummyBackend::new("qwen-test")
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
        let svc = test_service_with_backend(backend, "qwen-test", 4);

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

        entered.wait();
        drop(stream);
        release.wait();

        svc.state.registry.shutdown().await;
        assert!(cancelled.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn infer_returns_resource_exhausted_when_queue_full() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let backend = DummyBackend::new("qwen-test")
            .with_barriers(Arc::clone(&entered), Arc::clone(&release));
        let svc = test_service_with_backend(backend, "qwen-test", 1);

        // Hold the worker busy on request 1, then fill the 1-slot queue with request 2.
        let mut rx1 = svc
            .state
            .registry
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

        let mut rx2 = svc
            .state
            .registry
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

        release.wait();
        while rx1.recv().await.is_some() {}
        entered.wait();
        release.wait();
        while rx2.recv().await.is_some() {}
        svc.state.registry.shutdown().await;
    }

    #[tokio::test]
    async fn dynamic_load_list_infer_and_unload_rpcs() {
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
        let svc = InferenceGrpcService::new(AppState::new(Arc::clone(&registry), "model-a"));

        // Load two models: one using derived name, one with explicit alias.
        let load_a = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: String::new(),
                source: "model-a".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(load_a.model_name, "model-a");
        assert!(load_a.ready);

        let load_b = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: "alias-b".into(),
                source: "org/model-b".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(load_b.model_name, "alias-b");
        assert!(load_b.ready);

        // Duplicate load -> AlreadyExists; empty source -> InvalidArgument.
        let dup = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: "alias-b".into(),
                source: "org/model-b".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(dup.code(), Code::AlreadyExists);

        let empty_src = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: String::new(),
                source: String::new(),
            }))
            .await
            .unwrap_err();
        assert_eq!(empty_src.code(), Code::InvalidArgument);

        // ListModels returns sorted list of both models.
        let listed = svc
            .list_models(Request::new(ListModelsRequest {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(listed.models.len(), 2);
        assert_eq!(listed.models[0].model_name, "alias-b");
        assert!(listed.models[0].ready);
        assert_eq!(listed.models[1].model_name, "model-a");
        assert!(listed.models[1].ready);

        // Route Infer to each model independently.
        let resp_a = svc
            .infer(Request::new(InferRequest {
                request_id: "ga".into(),
                model_name: "model-a".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp_a.text, "model-a:ok");

        let resp_b = svc
            .infer(Request::new(InferRequest {
                request_id: "gb".into(),
                model_name: "alias-b".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp_b.text, "alias-b:ok");

        // Unload alias-b -> subsequent infer returns NotFound, empty unload -> InvalidArgument.
        let unloaded = svc
            .unload_model(Request::new(UnloadModelRequest {
                model_name: "alias-b".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(unloaded.model_name, "alias-b");
        assert!(unloaded.unloaded);

        let after_unload = svc
            .infer(Request::new(InferRequest {
                request_id: "gb2".into(),
                model_name: "alias-b".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap_err();
        assert_eq!(after_unload.code(), Code::NotFound);

        let empty_unload = svc
            .unload_model(Request::new(UnloadModelRequest {
                model_name: " ".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(empty_unload.code(), Code::InvalidArgument);

        let missing_load = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: String::new(),
                source: "bad/source".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(missing_load.code(), Code::NotFound);

        let missing_unload = svc
            .unload_model(Request::new(UnloadModelRequest {
                model_name: "does-not-exist".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(missing_unload.code(), Code::NotFound);

        // Unconfigured loader returns Unimplemented.
        let no_loader_svc = InferenceGrpcService::new(AppState::new(
            Arc::new(ModelRegistry::new(SchedulerConfig::default())),
            "default",
        ));
        let unimpl = no_loader_svc
            .load_model(Request::new(LoadModelRequest {
                model_name: String::new(),
                source: "org/model".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(unimpl.code(), Code::Unimplemented);

        // After shutdown, Infer returns Unavailable (matching HTTP 503).
        registry.shutdown().await;
        let shutting_down = svc
            .infer(Request::new(InferRequest {
                request_id: "sd".into(),
                model_name: "model-a".into(),
                prompt: "hi".into(),
                max_tokens: 4,
                temperature: 0.0,
            }))
            .await
            .unwrap_err();
        assert_eq!(shutting_down.code(), Code::Unavailable);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grpc_load_and_unload_return_failed_precondition_while_loading() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let mut loader = DummyLoader::new();
        loader.pause_entered = Some(Arc::clone(&entered));
        loader.pause_release = Some(Arc::clone(&release));

        let registry = Arc::new(ModelRegistry::with_loader(
            SchedulerConfig::default(),
            Arc::new(loader),
        ));
        let svc = InferenceGrpcService::new(AppState::new(Arc::clone(&registry), "slow-model"));

        let svc_load = svc.clone();
        let load_task = tokio::spawn(async move {
            svc_load
                .load_model(Request::new(LoadModelRequest {
                    model_name: String::new(),
                    source: "slow-model".into(),
                }))
                .await
        });
        entered.wait();

        let dup_loading = svc
            .load_model(Request::new(LoadModelRequest {
                model_name: String::new(),
                source: "slow-model".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(dup_loading.code(), Code::FailedPrecondition);

        let unload_loading = svc
            .unload_model(Request::new(UnloadModelRequest {
                model_name: "slow-model".into(),
            }))
            .await
            .unwrap_err();
        assert_eq!(unload_loading.code(), Code::FailedPrecondition);

        release.wait();
        load_task.await.unwrap().unwrap();
        registry.shutdown().await;
    }
}

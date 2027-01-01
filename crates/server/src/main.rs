use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use engine::{EngineError, InferenceBackend, Qwen2Backend};
use scheduler::{ModelLoader, ModelRegistry, SchedulerConfig};
use server::grpc::InferenceGrpcService;
use server::{http, AppState};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "llm-inference-server",
    about = "Rust LLM inference server with HTTP/SSE and gRPC ingress"
)]
struct Args {
    /// Address for HTTP/REST + SSE + /metrics
    #[arg(long, default_value = "127.0.0.1:8080")]
    http_addr: SocketAddr,

    /// Address for gRPC API
    #[arg(long, default_value = "127.0.0.1:8081")]
    grpc_addr: SocketAddr,

    /// Hugging Face model ID or local path (repeatable to preload multiple models)
    #[arg(long, default_value = "Qwen/Qwen2.5-0.5B-Instruct")]
    model_id: Vec<String>,

    /// Maximum number of requests waiting in each model's bounded scheduler queue
    #[arg(long, default_value_t = 64)]
    max_queue_size: usize,

    /// Maximum number of requests processed together in a dynamic batch (1 = FIFO)
    #[arg(long, default_value_t = 1)]
    max_batch_size: usize,

    /// Maximum wait window (ms) before dispatching a partial dynamic batch
    #[arg(long, default_value_t = 25)]
    max_queue_delay_ms: u64,

    /// Enable continuous (iteration-level) batching so finished requests exit
    /// and waiting requests enter between every decode step
    #[arg(long, default_value_t = false)]
    continuous_batching: bool,
}

struct Qwen2ModelLoader {
    device: engine::Device,
}

impl ModelLoader for Qwen2ModelLoader {
    fn load(
        &self,
        model_name: &str,
        source: &str,
    ) -> Result<Arc<dyn InferenceBackend>, EngineError> {
        let backend = Qwen2Backend::from_source(model_name, source, self.device.clone())?;
        Ok(Arc::new(backend))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let device = engine::select_device()?;

    info!(
        http_addr = %args.http_addr,
        grpc_addr = %args.grpc_addr,
        model_ids = ?args.model_id,
        max_queue_size = args.max_queue_size,
        max_batch_size = args.max_batch_size,
        max_queue_delay_ms = args.max_queue_delay_ms,
        continuous_batching = args.continuous_batching,
        device = ?device,
        "starting model registry"
    );

    let metrics_handle = server::metrics::init_prometheus_recorder()
        .context("failed to install Prometheus metrics recorder")?;

    let scheduler_config = SchedulerConfig {
        max_queue_size: args.max_queue_size,
        max_batch_size: args.max_batch_size,
        max_queue_delay_ms: args.max_queue_delay_ms,
        continuous_batching: args.continuous_batching,
    };
    let loader = Arc::new(Qwen2ModelLoader { device });
    let registry = Arc::new(ModelRegistry::with_loader(scheduler_config, loader));

    let mut default_model = String::new();
    for source in args.model_id {
        let loaded_name = registry
            .load_model(None, source.clone())
            .await
            .with_context(|| format!("failed to load startup model {source}"))?;
        info!(model = %loaded_name, source = %source, "startup model ready");
        if default_model.is_empty() {
            default_model = loaded_name;
        }
    }

    let state = AppState::new(Arc::clone(&registry), default_model).with_metrics(metrics_handle);
    let http_router = http::router(state.clone());
    let grpc_service = InferenceGrpcService::new(state.clone());

    let http_listener = TcpListener::bind(args.http_addr)
        .await
        .with_context(|| format!("failed to bind HTTP listener on {}", args.http_addr))?;

    let shutdown = CancellationToken::new();
    let signal_task = tokio::spawn({
        let shutdown = shutdown.clone();
        async move {
            shutdown_signal().await;
            info!("shutdown signal received, draining in-flight requests");
            shutdown.cancel();
        }
    });

    info!(
        http_addr = %args.http_addr,
        grpc_addr = %args.grpc_addr,
        "LLM Inference Server listening"
    );

    let http_shutdown = shutdown.clone();
    let http_server = async move {
        axum::serve(http_listener, http_router)
            .with_graceful_shutdown(async move {
                http_shutdown.cancelled().await;
            })
            .await
            .context("HTTP server failed")
    };

    let grpc_shutdown = shutdown.clone();
    let grpc_addr = args.grpc_addr;
    let grpc_server = async move {
        tonic::transport::Server::builder()
            .add_service(grpc_service.into_server())
            .serve_with_shutdown(grpc_addr, async move {
                grpc_shutdown.cancelled().await;
            })
            .await
            .context("gRPC server failed")
    };

    let serve_result = tokio::try_join!(http_server, grpc_server);
    signal_task.abort();

    drop(state);
    registry.shutdown().await;

    serve_result?;
    info!("LLM Inference Server stopped cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            error!(error = %err, "failed to install Ctrl+C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(err) => {
                error!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

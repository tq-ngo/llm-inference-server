use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use engine::Qwen2Backend;
use scheduler::{ModelRegistry, SchedulerConfig, SchedulerHandle, SchedulerWorker};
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

    /// Hugging Face model ID or local path
    #[arg(long, default_value = "Qwen/Qwen2.5-0.5B-Instruct")]
    model_id: String,

    /// Maximum number of requests waiting in the bounded scheduler queue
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
        model_id = %args.model_id,
        max_queue_size = args.max_queue_size,
        max_batch_size = args.max_batch_size,
        max_queue_delay_ms = args.max_queue_delay_ms,
        continuous_batching = args.continuous_batching,
        device = ?device,
        "loading model"
    );

    let model_id = args.model_id.clone();
    let backend = tokio::task::spawn_blocking(move || {
        let local_path = Path::new(&model_id);
        if local_path.is_dir() {
            let model_name = local_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&model_id);
            Qwen2Backend::from_local_dir(model_name, local_path, device)
        } else {
            Qwen2Backend::from_hf(&model_id, device)
        }
    })
    .await
    .context("model loader task panicked")?
    .context("failed to load Qwen2 backend")?;

    let registry = Arc::new(ModelRegistry::new(Arc::new(backend)));
    let default_model = registry.model_name().to_string();

    let scheduler_config = SchedulerConfig {
        max_queue_size: args.max_queue_size,
        max_batch_size: args.max_batch_size,
        max_queue_delay_ms: args.max_queue_delay_ms,
        continuous_batching: args.continuous_batching,
    };
    let (scheduler, rx) = SchedulerHandle::new(&scheduler_config);
    let worker_handle =
        SchedulerWorker::spawn_with_config(rx, Arc::clone(&registry), scheduler_config);

    let metrics_handle = server::metrics::init_prometheus_recorder()
        .context("failed to install Prometheus metrics recorder")?;

    let state = AppState::new(scheduler, registry, default_model).with_metrics(metrics_handle);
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

    // Drop the final SchedulerHandle clones so the worker channel closes and drains cleanly.
    drop(state);

    if let Err(err) = worker_handle.await {
        error!(error = %err, "scheduler worker task failed during shutdown");
    }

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

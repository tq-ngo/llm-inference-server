use std::net::SocketAddr;

use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "llm-inference-server", about = "Triton-inspired Rust LLM inference server")]
struct Args {
    /// Address for HTTP/REST + SSE + /metrics
    #[arg(long, default_value = "127.0.0.1:8080")]
    http_addr: SocketAddr,

    /// Address for Triton-inspired gRPC API
    #[arg(long, default_value = "127.0.0.1:8081")]
    grpc_addr: SocketAddr,

    /// Hugging Face model ID or local path
    #[arg(long, default_value = "Qwen/Qwen2.5-0.5B-Instruct")]
    model_id: String,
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
        device = ?device,
        "LLM Inference Server scaffold initialized (ready for Milestone 0/1)"
    );

    Ok(())
}

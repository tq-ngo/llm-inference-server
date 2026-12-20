use clap::{Parser, ValueEnum};

#[derive(Debug, Clone, ValueEnum)]
enum Protocol {
    Http,
    Grpc,
}

#[derive(Debug, Parser)]
#[command(name = "bench", about = "Load generator for llm-inference-server")]
struct Args {
    /// Target protocol
    #[arg(long, value_enum, default_value = "http")]
    protocol: Protocol,

    /// Server base URL or gRPC endpoint
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    endpoint: String,

    /// Number of concurrent requests
    #[arg(long, default_value_t = 4)]
    concurrency: usize,

    /// Total number of requests to send
    #[arg(long, default_value_t = 20)]
    requests: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    println!(
        "bench scaffold ready: protocol={:?}, endpoint={}, concurrency={}, requests={}",
        args.protocol, args.endpoint, args.concurrency, args.requests
    );
    Ok(())
}

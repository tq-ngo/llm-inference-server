use bench::runner::{run_benchmark, BenchConfig, Protocol};
use clap::Parser;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "bench", about = "Load generator for llm-inference-server")]
struct Args {
    /// Target protocol (http or grpc)
    #[arg(long, value_enum, default_value = "http")]
    protocol: Protocol,

    /// Server base URL or gRPC endpoint
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    endpoint: String,

    /// Optional model name (uses server default when omitted)
    #[arg(long)]
    model: Option<String>,

    /// Prompt sent with each request
    #[arg(long, default_value = "Explain Rust ownership in two sentences.")]
    prompt: String,

    /// Maximum tokens to generate per request
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,

    /// Sampling temperature (0.0 = greedy)
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Number of concurrent requests in flight
    #[arg(long, default_value_t = 4)]
    concurrency: usize,

    /// Total number of requests to send
    #[arg(long, default_value_t = 20)]
    requests: usize,

    /// Emit machine-readable JSON instead of human-readable text
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let args = Args::parse();
    tracing::info!(
        protocol = ?args.protocol,
        endpoint = %args.endpoint,
        concurrency = args.concurrency,
        requests = args.requests,
        max_tokens = args.max_tokens,
        "starting benchmark"
    );

    let summary = run_benchmark(BenchConfig {
        protocol: args.protocol,
        endpoint: args.endpoint,
        model: args.model,
        prompt: args.prompt,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        concurrency: args.concurrency,
        requests: args.requests,
    })
    .await?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        print!("{summary}");
    }

    Ok(())
}

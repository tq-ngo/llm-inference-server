# LLM Inference Server (Rust)

An LLM inference server written in Rust.
The project focuses on the **serving, scheduling, and batching plane**—with both **HTTP/SSE** and **gRPC** ingress—backed by an inspectable, real LLM execution loop powered by [`candle`](https://github.com/huggingface/candle).

## Architecture

```text
HTTP/SSE (axum :8080) ──┐
                        ├──► Bounded Queue ──► Scheduler (FIFO | Dynamic | Continuous Batching)
gRPC    (tonic :8081) ──┘                          │
                                                   ▼
                                            ModelRegistry
                                                   │
                                                   ▼
                                      candle Engine (cpu | metal | cuda)
                                      Stateless Qwen2Model + Per-Sequence KV Cache
```

See [docs/architecture.md](docs/architecture.md) for the design blueprint and LLM serving glossary, and [docs/benchmarks.md](docs/benchmarks.md) for recorded GCP benchmarks across FIFO, dynamic, and continuous batching.

## Workspace Layout

| Path | Responsibility |
| --- | --- |
| `crates/proto` | Protocol Buffers definitions and generated gRPC service code |
| `crates/engine` | `InferenceBackend`, `ContinuousSession`, stateless `Qwen2Model` with per-sequence KV caches (`cpu`, `metal`, `cuda`) |
| `crates/scheduler` | Bounded queue, backpressure, cancellation, FIFO / dynamic / continuous batching, `ModelRegistry` |
| `crates/server` | `axum` HTTP/SSE + `tonic` gRPC servers, `/healthz`, `/readyz`, `/metrics`, graceful shutdown |
| `crates/bench` | Companion load-generator CLI measuring TTFT, ITL, E2E latency, and tokens/sec |
| `deploy/` | Multi-stage CPU & CUDA Dockerfiles, Docker Compose + Prometheus + Grafana stack, and GCP deployment guide |
| `docs/` | Architecture notes, Candle technical research, and benchmark logs |

## Quick Start

### Prerequisites (macOS Apple Silicon / Linux)

1. **Install Rust (`rustup`)** and **Protocol Buffers compiler (`protoc`)** (`brew install protobuf` on macOS or `apt-get install protobuf-compiler` on Debian/Ubuntu).
2. **Verify the workspace:**
   ```bash
   cargo check --workspace
   cargo test --workspace
   ```

### Run Locally

```bash
# Continuous (iteration-level) batching on CPU
cargo run --release -p server -- \
  --max-batch-size 4 \
  --continuous-batching

# Apple Silicon GPU acceleration (Metal, macOS 14+)
MACOSX_DEPLOYMENT_TARGET=14.0 cargo run --release --features metal -p server -- \
  --max-batch-size 4 \
  --continuous-batching
```

### Run with Docker Compose (Server + Prometheus + Grafana)

```bash
# Pull pre-built CPU image from GHCR and launch server (:8080/:8081), Prometheus (:9090), and Grafana (:3000)
docker compose -f deploy/docker-compose.yml pull
docker compose -f deploy/docker-compose.yml up -d
```

See [deploy/gcp/README.md](deploy/gcp/README.md) for GCP Compute Engine (CPU, NVIDIA T4, and L4) deployment instructions.

## Capabilities

- **Engine:** Pure Rust `candle` runner for `Qwen2.5-0.5B-Instruct` (HF Hub or local directory) with a stateless `Qwen2Model` and per-sequence KV caches (`cpu`, `metal`, `cuda`).
- **Dual-Protocol Ingress:** HTTP/SSE (`axum`) and gRPC (`tonic`) feeding a shared bounded scheduler queue, with graceful `SIGTERM` drain.
- **Scheduling & Backpressure:** Bounded queue (`429` / `RESOURCE_EXHAUSTED`), client-disconnect cancellation, FIFO baseline, dynamic batching, and continuous (iteration-level) batching.
- **Observability & Benchmarking:** Structured `tracing` logs, Prometheus `/metrics` (TTFT, ITL, tokens/sec, queue depth, active requests, batch size), pre-provisioned Grafana dashboard, and `crates/bench` concurrent load generator.
- **CI & Cloud Deployment:** GitHub Actions CI (`rustfmt`, `clippy`, `cargo test --workspace`) with automated GHCR container builds and GCP CPU/CUDA deployment guides.

## Roadmap

- **Multi-Model Registry:** Model repository configuration, dynamic load/unload endpoints, and per-model routing/batching queues.

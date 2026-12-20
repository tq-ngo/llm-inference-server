# LLM Inference Server (Rust)

A build-to-learn, NVIDIA Triton–inspired LLM inference server written in Rust.
The project focuses on the **serving, scheduling, and batching plane**—with both **HTTP/SSE** and **gRPC** ingress—backed by an inspectable, real LLM execution loop powered by [`candle`](https://github.com/huggingface/candle).

## Architecture

```text
HTTP/SSE (axum :8080) ──┐
                        ├──► Bounded Queue ──► Scheduler (Dynamic → Continuous Batching)
gRPC    (tonic :8081) ──┘                          │
                                                   ▼
                                            ModelRegistry
                                                   │
                                                   ▼
                                      candle Engine (cpu | metal | cuda)
                                      Qwen2.5-0.5B (M1) → 1.5B–7B (AWS GPU)
```

See [docs/architecture.md](docs/architecture.md) for the full design blueprint and LLM serving glossary.

## Workspace Layout

| Path | Responsibility |
| --- | --- |
| `crates/proto` | Triton/KServe-inspired `.proto` definitions and generated gRPC code |
| `crates/engine` | `InferenceBackend` trait and `candle` Qwen2.5 runner (`cpu`, `metal`, `cuda` features) |
| `crates/scheduler` | Bounded queue, backpressure, cancellation, dynamic & continuous batching, `ModelRegistry` |
| `crates/server` | `axum` HTTP/SSE + `tonic` gRPC servers, `/healthz`, `/readyz`, `/metrics`, graceful shutdown |
| `crates/bench` | Companion load-generator CLI measuring TTFT, ITL, and tokens/sec |
| `deploy/` | Multi-stage Dockerfile, Prometheus config, and AWS ECR/EC2 deployment guides |
| `docs/` | Architecture notes, glossary, and benchmark logs |

## Prerequisites (macOS Apple Silicon)

1. **Install Rust (`rustup`):**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   ```
2. **Install Protocol Buffers compiler (`protoc`)** (needed by `crates/proto`):
   ```bash
   brew install protobuf
   ```
3. **Verify the workspace compiles:**
   ```bash
   cargo check --workspace
   cargo test --workspace
   ```
4. **Enable Apple Silicon GPU acceleration (Metal) when running the engine:**
   ```bash
   cargo run -p server --features metal
   ```

## Planned Capabilities

- **Engine:** Pure Rust `candle` runner for `Qwen2.5-0.5B-Instruct` on Apple Silicon (`cpu`/`metal`) and `1.5B–7B` on NVIDIA GPUs (`cuda`)
- **Dual-Protocol Ingress:** HTTP/SSE (`axum`) and Triton-inspired gRPC (`tonic`) feeding a shared scheduler channel, with graceful `SIGTERM` drain
- **Observability & Benchmarking:** Structured `tracing` logs, Prometheus `/metrics` (TTFT, ITL, tokens/sec, queue depth, batch size), and `crates/bench` load generator
- **Backpressure & Batching:** Bounded queue (`429` / `RESOURCE_EXHAUSTED`), disconnect cancellation, dynamic batching, and continuous (iteration-level) batching
- **Cloud Deployment:** Multi-stage CUDA Docker image deployed to AWS ECR and EC2 GPU instances
- **Multi-Model Registry:** Model repository configuration, dynamic load/unload API, and per-model routing

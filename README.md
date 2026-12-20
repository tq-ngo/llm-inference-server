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
| `docs/` | Architecture notes, glossary, and milestone benchmark logs |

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

## Milestone Roadmap

- [ ] **M0 — Foundations:** Workspace scaffold + minimal `candle` runner for `Qwen2.5-0.5B-Instruct` on M1 (`cpu`/`metal`)
- [ ] **M1 — Single-Request Dual-Protocol Server:** HTTP SSE + gRPC streaming wired through one shared channel + `SIGTERM` drain
- [ ] **M2 — Observability & Load Generator:** Prometheus `/metrics` (TTFT, ITL, tok/s, queue depth) + `crates/bench` baseline
- [ ] **M3 — Bounded Queue & Dynamic Batching:** `429`/`RESOURCE_EXHAUSTED` backpressure, disconnect cancellation, Triton-style dynamic batcher
- [ ] **M4 — Continuous (Iteration-Level) Batching:** Upgrade scheduler so finished requests leave and new requests join every decode step
- [ ] **M5 — AWS Cloud Deployment & GPU Scale-Up:** Multi-stage CUDA Docker image → AWS ECR → EC2 GPU benchmark (`1.5B–7B`) + teardown
- [ ] **M6 — Multi-Model Registry:** Model repository config, dynamic load/unload API, and per-model routing

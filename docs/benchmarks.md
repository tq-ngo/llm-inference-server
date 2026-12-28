# Benchmarks

This document tracks serving latency and throughput across scheduling strategies (FIFO baseline → dynamic batching → continuous batching) and hardware targets (macOS CPU/Metal, GCP CPU, GCP NVIDIA T4/L4).

## 1. Running a Benchmark

Start the server (CPU example; add `--features metal` on Apple Silicon or `--features cuda` on NVIDIA GPUs):

```bash
# FIFO baseline (max_batch_size = 1)
cargo run --release -p server -- \
  --http-addr 127.0.0.1:8080 \
  --grpc-addr 127.0.0.1:8081 \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --max-queue-size 64 \
  --max-batch-size 1

# Dynamic batching (batch up to 8 requests within 25 ms)
cargo run --release -p server -- \
  --http-addr 127.0.0.1:8080 \
  --grpc-addr 127.0.0.1:8081 \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --max-queue-size 64 \
  --max-batch-size 8 \
  --max-queue-delay-ms 25
```

Run the load generator against HTTP/SSE (`:8080`) or gRPC (`:8081`):

```bash
# HTTP/SSE streaming benchmark
cargo run --release -p bench -- \
  --protocol http \
  --endpoint http://127.0.0.1:8080 \
  --concurrency 4 \
  --requests 20 \
  --max-tokens 32

# gRPC streaming benchmark (pass --json for machine-readable output)
cargo run --release -p bench -- \
  --protocol grpc \
  --endpoint http://127.0.0.1:8081 \
  --concurrency 4 \
  --requests 20 \
  --max-tokens 32
```

Inspect live Prometheus metrics at any time:

```bash
curl -s http://127.0.0.1:8080/metrics
```

### Key Exported Metrics
- `llm_requests_total{protocol, outcome}` — request outcomes (`ok`, `queue_full`, `not_found`, `cancelled`, `shutting_down`, `error`)
- `llm_tokens_generated_total` — emitted completion tokens (excluding zero-text EOS sentinels)
- `llm_queue_depth` — requests currently waiting in the bounded scheduler queue
- `llm_active_requests` — requests currently executing inference
- `llm_batch_size` — histogram of execution batch sizes
- `llm_ttft_seconds` — histogram of Time to First Token (enqueue → first emitted token)
- `llm_itl_seconds` — histogram of Inter-Token Latency (consecutive decode tokens)

---

## 2. Recorded Runs

| Date | Scheduler Mode | Hardware / Feature | Model | Protocol | Concurrency | Requests | Max Tokens | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Throughput (tok/s) | 429s / Errors |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| 2026-12-27 | FIFO (`max_batch_size=1`) | GCP `e2-standard-4` (`cpu`, F32) | `Qwen/Qwen2.5-0.5B-Instruct` | HTTP/SSE | 4 | 8 | 16 | 10755.6 / 11175.2 / 11175.2 | 210.8 / 311.3 / 343.5 | 4.47 | 0 / 0 |
| 2026-12-27 | FIFO (`max_batch_size=1`) | GCP `e2-standard-4` (`cpu`, F32) | `Qwen/Qwen2.5-0.5B-Instruct` | gRPC | 4 | 8 | 16 | 10975.1 / 11193.2 / 11193.2 | 210.1 / 314.4 / 345.6 | 4.51 | 0 / 0 |
| 2026-12-27 | Dynamic (`max_batch_size=4`, `delay=25ms`) | GCP `e2-standard-4` (`cpu`, F32) | `Qwen/Qwen2.5-0.5B-Instruct` | HTTP/SSE | 4 | 8 | 16 | 1548.8 / 9493.4 / 9493.4 | 613.4 / 739.0 / 795.8 | 5.33 | 0 / 0 |
| 2026-12-27 | Dynamic (`max_batch_size=4`, `delay=25ms`) | GCP `e2-standard-4` (`cpu`, F32) | `Qwen/Qwen2.5-0.5B-Instruct` | gRPC | 4 | 8 | 16 | 1165.1 / 1227.6 / 1227.6 | 692.3 / 816.4 / 819.7 | 5.55 | 0 / 0 |

### Observations (GCP `e2-standard-4` CPU: FIFO vs. Dynamic Batching)
- **Throughput:** Dynamic batching (`max_batch_size=4`) improved aggregate output throughput by **+19.2%** on HTTP/SSE (`4.47 → 5.33 tok/s`) and **+23.1%** on gRPC (`4.51 → 5.55 tok/s`), cutting end-to-end p50 latency from `~14.1s` to `~11.4s`.
- **TTFT vs. ITL trade-off:** Under FIFO, queued requests wait behind full completions (`TTFT p50 ~10.8s`). Dynamic batching runs prefill for all 4 concurrent requests together, slashing `TTFT p50` by **7–9×** (`~1.2–1.5s`), at the expected cost of higher per-step `ITL p50` (`210ms → 613–692ms`) since each decode step computes 4 sequences at once.
- **Prometheus `/metrics`:** Confirmed `llm_batch_size` avg `1.0` (`16/16`) in FIFO vs. `3.2` (`16/5`) in dynamic mode, with `llm_tokens_generated_total = 256` and zero gauge leaks (`llm_queue_depth = 0`, `llm_active_requests = 0`).

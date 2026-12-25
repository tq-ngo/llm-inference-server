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
| _TBD_ | FIFO | _e.g. GCP T4 (`cuda`)_ | `Qwen/Qwen2.5-0.5B-Instruct` | HTTP/SSE | 4 | 20 | 32 | _—_ | _—_ | _—_ | _—_ |

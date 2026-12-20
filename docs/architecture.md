# Architecture & Learning Blueprint

## 1. High-Level Request Flow

```text
Client (HTTP/SSE :8080 or gRPC :8081)
  │
  ▼
Ingress Layer (crates/server)
  ├─ Assigns request_id & tracing span
  ├─ Creates CancellationToken (triggered on client disconnect)
  └─ Submits to Bounded Queue (returns 429 / RESOURCE_EXHAUSTED if full)
  │
  ▼
Scheduler (crates/scheduler)
  ├─ M1: FIFO single-request loop
  ├─ M3: Dynamic batching (max_batch_size + max_queue_delay_ms)
  └─ M4: Continuous (iteration-level) batching
  │
  ▼
ModelRegistry → InferenceBackend (crates/engine)
  ├─ Pure Rust `candle` runner (`cpu` | `metal` | `cuda`)
  ├─ Local starter: Qwen2.5-0.5B-Instruct (Apple M1, 8 GB RAM)
  └─ AWS GPU scale-up: Qwen2.5-1.5B–7B
```

## 2. Core LLM Serving Glossary (Quick Reference)

- **Prefill:** Processing all prompt tokens in parallel to produce the first output token and populate the KV cache. Compute-bound.
- **Decode:** Generating one output token at a time using the cached past keys/values. Memory-bandwidth-bound.
- **KV Cache:** Cached attention keys and values from previous tokens so decode steps avoid recomputing the entire prompt.
- **TTFT (Time to First Token):** Latency from request arrival until the first generated token reaches the client.
- **ITL (Inter-Token Latency):** Time between consecutive output tokens during streaming.
- **Dynamic Batching:** Collects incoming requests up to `max_batch_size` or `max_queue_delay_ms` and runs them together until the *longest* request finishes.
- **Continuous (Iteration-Level) Batching:** Re-evaluates the active batch on every single decode step—finished requests exit immediately and waiting requests enter without waiting for stragglers.
- **Backpressure:** Rejecting excess load early (`429 Too Many Requests` / `RESOURCE_EXHAUSTED`) using a bounded queue so latency stays predictable and memory doesn't explode.

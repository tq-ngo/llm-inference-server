# Architecture & Learning Blueprint

## 1. High-Level Request Flow

```text
Client (HTTP/SSE :8080 or gRPC :8081)
  │
  ▼
Ingress Layer (crates/server)
  ├─ Assigns request_id & tracing span
  ├─ Creates CancellationToken (triggered on client disconnect)
  └─ Routes completions & dynamic load/unload calls to ModelRegistry
  │
  ▼
ModelRegistry (crates/scheduler)
  ├─ Tracks Loading / Ready models & dynamic ModelLoader seam
  ├─ Routes each model to its own bounded queue (429 / RESOURCE_EXHAUSTED if full)
  └─ Runs a dedicated SchedulerWorker per model:
       ├─ FIFO single-request mode
       ├─ Dynamic batching (max_batch_size + max_queue_delay_ms)
       └─ Continuous (iteration-level) batching (per-model ContinuousSession)
  │
  ▼
InferenceBackend (crates/engine)
  ├─ Pure Rust `candle` runner (`cpu` | `metal` | `cuda`)
  ├─ Starter model: Qwen2.5-0.5B-Instruct
  └─ GCP NVIDIA T4 (16 GB VRAM, F16): Qwen2.5-0.5B–7B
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

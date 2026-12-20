# Benchmark Log

Record results from `crates/bench` to compare single-request serving, dynamic batching, continuous batching, and AWS GPU runs.

| Configuration | Hardware / Feature | Model | Concurrency | p50 TTFT (ms) | p95 TTFT (ms) | p50 ITL (ms) | Throughput (tok/s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single-request baseline | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Baseline |
| Dynamic batching | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Measure head-of-line blocking |
| Continuous batching | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Compare TTFT/ITL vs. dynamic batching |
| AWS GPU | EC2 GPU (`cuda`) | Qwen2.5-1.5B / 7B | — | — | — | — | — | Cloud scale-up benchmark |

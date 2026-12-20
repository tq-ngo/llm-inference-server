# Benchmark Log

Record results from `crates/bench` after each milestone so you can directly compare single-request vs. dynamic batching vs. continuous batching vs. AWS GPU.

| Milestone | Hardware / Feature | Model | Concurrency | p50 TTFT (ms) | p95 TTFT (ms) | p50 ITL (ms) | Throughput (tok/s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 (Baseline) | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Single-request baseline |
| M3 (Dynamic Batch) | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Measure head-of-line blocking |
| M4 (Continuous Batch) | M1 8GB (`metal`) | Qwen2.5-0.5B-Instruct | — | — | — | — | — | Compare TTFT/ITL vs. M3 |
| M5 (AWS GPU) | EC2 GPU (`cuda`) | Qwen2.5-1.5B / 7B | — | — | — | — | — | Cloud scale-up benchmark |

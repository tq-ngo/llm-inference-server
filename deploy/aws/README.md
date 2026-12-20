# AWS Deployment Plan (Milestone 5)

Target architecture for cloud deployment and GPU benchmarking:

1. **Container Registry (Amazon ECR):** Push versioned Docker images built from `deploy/Dockerfile`.
2. **Compute (Amazon EC2):**
   - Smoke test on a small CPU instance (`t3.medium` or `c7g.large`).
   - GPU scale-up on `g4dn.xlarge` (NVIDIA T4, 16 GB VRAM) or `g5.xlarge` (NVIDIA A10G, 24 GB VRAM) using `--features cuda` and `Qwen2.5-1.5B`–`7B`.
3. **Security & Networking:** Dedicated IAM role with least-privilege ECR pull permissions, Security Group restricting ports `8080` (HTTP) and `8081` (gRPC) to your IP.
4. **Cost Guardrails:** Set an AWS Budget alert before launching any GPU instance and always run the teardown/stop script after benchmarking.

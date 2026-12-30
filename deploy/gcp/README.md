# GCP Setup & Deployment Guide (Console Website)

Step-by-step guide to set up and run the Rust LLM inference server on **Google Cloud Platform (GCP)** using the **GCP Console website** (no `gcloud` CLI required).

The server automatically adapts to whichever Compute Engine VM you pick:
- **CPU VMs** build with `deploy/Dockerfile` (`--features cpu`, `F32`).
- **NVIDIA GPU VMs** build with `deploy/Dockerfile.cuda` (`--features cuda`, `F16`, which runs natively on T4, L4, A100, and H100).

---

## Choose Your Compute Engine VM

Pick any option below based on your current stage, budget, and GPU quota availability:

| Option | Machine Type | Accelerator / VRAM | Est. Cost (us-central1) | Best For | Quota Needed | Docker Build |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU Smoke Test** | `e2-standard-4` (4 vCPU, 16 GB) | None (CPU) | ~$0.13/hr (~$0.04/hr Spot) | Testing HTTP/SSE, gRPC, `/metrics`, and `Qwen2.5-0.5B` with zero GPU quota wait | None | `deploy/Dockerfile` |
| **NVIDIA T4 (Budget GPU)** | `n1-standard-4` (4 vCPU, 15 GB) | 1× NVIDIA T4 (16 GB) | ~$0.50/hr (~$0.18/hr Spot) | Real CUDA inference & batching benchmarks (`Qwen2.5-0.5B`–`7B`) | `NVIDIA_T4_GPUS` = 1 | `deploy/Dockerfile.cuda` (`CUDA_COMPUTE_CAP=75`) |
| **NVIDIA L4 (Fast Inference GPU)** | `g2-standard-4` (4 vCPU, 16 GB) | 1× NVIDIA L4 (24 GB) | ~$0.71/hr (~$0.42/hr Spot) | Faster prefill/decode, larger continuous batches, `7B` with extra KV-cache headroom | `NVIDIA_L4_GPUS` = 1 | `deploy/Dockerfile.cuda` (`CUDA_COMPUTE_CAP=89`) |

> **Tip (Spot VMs):** In Step 5, under **Advanced → Provisioning model**, you can choose **Spot** to cut hourly VM costs by ~40–65%. Spot VMs can be preempted if GCP needs capacity, so they are great for dev/benchmarking sessions and easy to restart.

---

## Step 1: Create a GCP Project

1. Open [Create a Project](https://console.cloud.google.com/projectcreate) in the Google Cloud Console.
2. Enter a **Project name** (e.g., `llm-inference-server`).
3. Note the globally unique **Project ID** shown underneath (e.g., `llm-inference-server-518520`).
4. Click **Create** and wait ~10 seconds, then select the new project from the project picker in the top bar.

---

## Step 2: Link Billing & Upgrade Free Trial

1. Open [Billing → Account Management](https://console.cloud.google.com/billing).
2. Link a billing account to your project (new GCP accounts receive **$300 in 90-day Free Trial credits**; Google AI Pro subscribers can also link their monthly Google Developer Program credit).
3. If you plan to use a **GPU VM** and see a **Free Trial** banner at the top of the Console, click **Activate** / **Upgrade** to convert to a paid billing account.
   - *Why:* Free Trial accounts have a hard GPU quota of `0`. Upgrading unlocks GPU quota requests while **still spending your $300 free credits first** before charging your card.

---

## Step 3: Set a Monthly Budget Alert (Cost Guardrail)

Set this **before** creating any VM:

1. Open [Billing → Budgets & alerts](https://console.cloud.google.com/billing/budgets).
2. Click **+ Create budget**.
3. **Scope:** Name it (e.g., `llm-server-monthly-cap`), select your project under **Projects**, and click **Next**.
4. **Amount:** Choose **Specified amount**, enter `$20` (or your preferred monthly cap), and click **Next**.
5. **Actions:** Keep the default email alerts at **50%**, **90%**, and **100%** of budget, then click **Finish**.

---

## Step 4: Enable APIs & Request GPU Quota (GPU VMs Only)

1. **Enable Compute Engine API:**
   - Open [Compute Engine API](https://console.cloud.google.com/apis/library/compute.googleapis.com) and click **Enable**.
2. **Request GPU Quota** *(skip this if using a CPU VM)*:
   - Open [IAM & Admin → Quotas & System Limits](https://console.cloud.google.com/iam-admin/quotas).
   - In the **Filter** bar at the top, type the quota metric for your chosen GPU and press **Enter**:
     - For **T4:** `NVIDIA_T4_GPUS`
     - For **L4:** `NVIDIA_L4_GPUS`
   - Check the box for your preferred region (e.g., `us-central1` or `us-west1`).
   - Click **Edit Quotas** (top right) → set **New limit** to `1` → add a short description → click **Submit request**.
   - Wait for the approval email (usually 1–15 minutes; occasionally a few hours) before creating a GPU VM.

---

## Step 5: Create the VM in the Console

1. Open [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances) and click **Create instance**.
2. **Name & Location:**
   - **Name:** `llm-server` (or `llm-server-t4` / `llm-server-l4`)
   - **Region / Zone:** Match your approved quota region (e.g., `us-central1` / `us-central1-a`; if a zone reports a stockout, pick `-b` or `-c`).
3. **Machine configuration:**
   - **CPU VM:** **General-purpose** tab → Series `E2` → Machine type `e2-standard-4` (4 vCPU, 16 GB).
   - **NVIDIA T4:** **GPUs** tab → GPU type `NVIDIA T4` (1 GPU) → Machine type `n1-standard-4`.
   - **NVIDIA L4:** **GPUs** tab → GPU type `NVIDIA L4` (1 GPU) → Machine type `g2-standard-4`.
4. **OS and storage (Boot disk):**
   - Click **Change** under **Boot disk** → **Public images**:
     - **For GPU VMs (T4 or L4):** Operating system `Deep Learning on Linux` → Version `Deep Learning VM with CUDA 12.9` (Ubuntu 22.04, NVIDIA driver, CUDA & Docker pre-installed) → `Balanced persistent disk`, **100 GB**.
     - **For CPU VMs:** Operating system `Ubuntu` → Version `Ubuntu 22.04 LTS` → `Balanced persistent disk`, **50 GB** (install Docker after SSHing in).
   - Click **Select**.
5. **Networking (for Step 6):**
   - Expand **Networking** → **Network tags** → add `llm-inference-server`.
6. **Advanced:**
   - *(GPU VMs only)* Under **Availability policies → On host maintenance**, confirm **Terminate VM instance** is selected.
   - *(Optional cost saver)* Under **Provisioning model**, pick **Spot** for cheaper dev/benchmark runs.
7. Click **Create** and wait ~2–3 minutes for first boot.

---

## Step 6: Create an IP-Restricted Firewall Rule

Restrict HTTP (`8080`) and gRPC (`8081`) to **only your current public IPv4 address**:

1. Find your public IPv4 address at <https://ipv4.icanhazip.com> (copy the `x.x.x.x` address).
2. Open [VPC Network → Firewall](https://console.cloud.google.com/networking/firewalls/list) and click **Create firewall rule**.
3. Fill in:
   - **Name:** `allow-llm-server-from-my-ip`
   - **Direction of traffic:** `Ingress`
   - **Action on match:** `Allow`
   - **Targets:** `Specified target tags` → **Target tags:** `llm-inference-server`
   - **Source filter:** `IPv4 ranges` → **Source IPv4 ranges:** `<YOUR_IPV4>/32` (e.g., `203.0.113.10/32`)
   - **Protocols and ports:** Check **Specified protocols and ports** → check **TCP** → enter `8080, 8081`
4. Click **Create**.

---

## Step 7: Connect to Your VM & Run the Server

1. Go to [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances) and click **SSH** on your VM row.
   - *(GPU VMs)* If prompted on first login to install NVIDIA drivers, type `y` and press **Enter**, then verify with `nvidia-smi`.
2. Clone the repository:
   ```bash
   git clone https://github.com/tq-ngo/llm-inference-server.git
   cd llm-inference-server
   ```
3. Build & run the container matching your VM:

   **On NVIDIA T4 (`CUDA_COMPUTE_CAP=75`):**
   ```bash
   # Pull pre-built image from GHCR (triggered via Actions -> Run workflow -> build_cuda=true, cap=75)
   docker pull ghcr.io/tq-ngo/llm-inference-server:cuda-sm75-latest
   docker run --rm --gpus all -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     ghcr.io/tq-ngo/llm-inference-server:cuda-sm75-latest \
     --http-addr 0.0.0.0:8080 --grpc-addr 0.0.0.0:8081 \
     --max-batch-size 8 --continuous-batching

   # Or build locally on the VM:
   docker build -f deploy/Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=75 -t llm-inference-server:cuda .
   docker run --rm --gpus all -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     llm-inference-server:cuda
   ```

   **On NVIDIA L4 (`CUDA_COMPUTE_CAP=89`):**
   ```bash
   # Pull pre-built image from GHCR (triggered via Actions -> Run workflow -> build_cuda=true, cap=89)
   docker pull ghcr.io/tq-ngo/llm-inference-server:cuda-sm89-latest
   docker run --rm --gpus all -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     ghcr.io/tq-ngo/llm-inference-server:cuda-sm89-latest \
     --http-addr 0.0.0.0:8080 --grpc-addr 0.0.0.0:8081 \
     --max-batch-size 8 --continuous-batching

   # Or build locally on the VM:
   docker build -f deploy/Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=89 -t llm-inference-server:cuda .
   docker run --rm --gpus all -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     llm-inference-server:cuda
   ```

   **On a CPU VM (fast deploy using pre-built GHCR image — no local Rust build):**
   ```bash
   docker pull ghcr.io/tq-ngo/llm-inference-server:cpu-latest
   docker run --rm -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     ghcr.io/tq-ngo/llm-inference-server:cpu-latest \
     --http-addr 0.0.0.0:8080 --grpc-addr 0.0.0.0:8081 \
     --max-batch-size 4 --continuous-batching
   ```

   **On a CPU VM (build locally on VM):**
   ```bash
   docker build -f deploy/Dockerfile -t llm-inference-server:cpu .
   docker run --rm -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     llm-inference-server:cpu \
     --http-addr 0.0.0.0:8080 --grpc-addr 0.0.0.0:8081 \
     --max-batch-size 4 --continuous-batching
   ```

   **One-command observability stack (Server + Prometheus + Grafana):**
   ```bash
   # Pull pre-built image from GHCR and start all 3 services (or pass --build to compile locally)
   docker compose -f deploy/docker-compose.yml pull
   docker compose -f deploy/docker-compose.yml up -d
   ```
   - Opens HTTP/SSE on `:8080`, gRPC on `:8081`, Prometheus on `:9090`, and a pre-provisioned Grafana dashboard on `:3000` (anonymous viewer enabled).
   - To view Grafana from your laptop, add port `3000` to your IP-restricted `allow-llm-server-from-my-ip` firewall rule (or use an SSH tunnel: `ssh -L 3000:localhost:3000 <VM>`).
   - Stop the stack with `docker compose -f deploy/docker-compose.yml down`.

4. Test from your laptop using the VM's **External IP**:
   ```bash
   curl http://<VM_EXTERNAL_IP>:8080/healthz
   curl http://<VM_EXTERNAL_IP>:8080/readyz
   curl -X POST http://<VM_EXTERNAL_IP>:8080/v1/completions \
     -H "Content-Type: application/json" \
     -d '{"prompt": "Explain Rust ownership in one sentence.", "max_tokens": 64, "temperature": 0.0}'
   ```

---

## Step 8: Stop or Delete the VM When Done (Avoid Idle Charges!)

- **Stop after every session (recommended):**
  1. Open [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances).
  2. Check your VM and click **Stop** (top bar).
  - While stopped, **GPU and CPU billing drop to $0/hr** (only persistent disk storage remains). Click **Start / Resume** when you return.
- **Full teardown (zero ongoing cost):**
  1. On **VM instances**, check your VM → click **Delete**.
  2. On **VPC Network → Firewall**, check `allow-llm-server-from-my-ip` → click **Delete**.

# GCP Setup & Deployment Guide (Console Website — NVIDIA T4)

Step-by-step guide to set up and run the Rust LLM inference server on **Google Cloud Platform (GCP)** using the **GCP Console website** (no `gcloud` CLI required).

- **VM:** `n1-standard-4` (4 vCPU, 15 GB RAM) + **1× NVIDIA T4 (16 GB VRAM)** (~$0.50/hr while running; $0 compute when stopped).
- **Precision & Models:** `DType::F16` on CUDA (`sm_75` Turing Tensor Cores)—fits `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB), `1.5B` (~3 GB), up to `7B` (~14 GB) in 16 GB VRAM.
- **Ports:** `8080` (HTTP/SSE + `/healthz`, `/readyz`, `/metrics`) and `8081` (gRPC).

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
3. If you see a **Free Trial** banner at the top of the Console, click **Activate** / **Upgrade** to convert to a paid billing account.
   - *Why:* Free Trial accounts have a hard GPU quota of `0`. Upgrading unlocks GPU quota requests while **still spending your $300 free credits first** before charging your card.

---

## Step 3: Set a Monthly Budget Alert (Cost Guardrail)

Set this **before** creating any GPU VM:

1. Open [Billing → Budgets & alerts](https://console.cloud.google.com/billing/budgets).
2. Click **+ Create budget**.
3. **Scope:** Name it (e.g., `llm-server-monthly-cap`), select your project under **Projects**, and click **Next**.
4. **Amount:** Choose **Specified amount**, enter `$20` (or your preferred monthly cap), and click **Next**.
5. **Actions:** Keep the default email alerts at **50%**, **90%**, and **100%** of budget, then click **Finish**.

---

## Step 4: Enable Required APIs & Request NVIDIA T4 GPU Quota

1. **Enable Compute Engine API:**
   - Open [Compute Engine API](https://console.cloud.google.com/apis/library/compute.googleapis.com) and click **Enable**.
2. **Enable Artifact Registry API** *(optional, only if you plan to push Docker images)*:
   - Open [Artifact Registry API](https://console.cloud.google.com/apis/library/artifactregistry.googleapis.com) and click **Enable**.
3. **Request 1× NVIDIA T4 GPU Quota:**
   - Open [IAM & Admin → Quotas & System Limits](https://console.cloud.google.com/iam-admin/quotas).
   - In the **Filter** bar at the top, type `NVIDIA_T4_GPUS` and press **Enter**.
   - Check the box next to **NVIDIA T4 GPUs** in your preferred region (recommended: `us-central1` or `us-west1`).
   - Click **Edit Quotas** (top right) → set **New limit** to `1` → add a short description (e.g., `"LLM inference server development and benchmarking"`) → click **Submit request**.
   - Wait for the approval email (usually 1–15 minutes; occasionally a few hours) before creating the VM.

---

## Step 5: Create the NVIDIA T4 VM in the Console

1. Open [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances) and click **Create instance**.
2. **Name & Location:**
   - **Name:** `llm-server-t4`
   - **Region / Zone:** `us-central1` / `us-central1-a` *(must match your approved T4 quota region; if `us-central1-a` reports a stockout, pick `us-central1-b` or `us-central1-c`)*.
3. **Machine configuration:**
   - Select the **GPUs** tab.
   - **GPU type:** `NVIDIA T4` — **Number of GPUs:** `1`.
   - **Machine type:** `n1-standard-4` (4 vCPU, 15 GB memory).
4. **OS and storage (Boot disk):**
   - Click **Change** under **Boot disk**.
   - Switch to the **Public images** tab and choose:
     - **Operating system:** `Deep Learning on Linux`
     - **Version:** `Deep Learning VM with CUDA 12.9 M129` (Ubuntu 22.04, NVIDIA 580 driver, CUDA & Docker pre-installed)
     - **Boot disk type:** `Balanced persistent disk`
     - **Size (GB):** `100`
   - Click **Select**.
5. **Networking (for the firewall rule in Step 6):**
   - Expand **Networking** → **Network tags** → add `llm-inference-server`.
6. **Observability / Advanced (Maintenance policy):**
   - Under **Advanced → Availability policies → On host maintenance**, confirm it is set to **Terminate VM instance** (required for GPU VMs).
7. Click **Create** and wait ~2–3 minutes for first-boot driver initialization.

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

1. Go back to [Compute Engine → VM instances](https://console.cloud.google.com/compute/instances).
2. Click the **SSH** button on the `llm-server-t4` row to open a browser terminal directly on your VM.
   - If prompted on first login to install NVIDIA drivers, type `y` and press **Enter**.
3. Verify the T4 GPU is visible:
   ```bash
   nvidia-smi
   ```
4. Clone the repository and build/run the CUDA Docker image directly on the VM:
   ```bash
   git clone https://github.com/tquang92/llm-inference-server.git
   cd llm-inference-server

   docker build -f deploy/Dockerfile.cuda -t llm-inference-server:cuda .

   docker run --rm --gpus all \
     -p 8080:8080 -p 8081:8081 \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     llm-inference-server:cuda
   ```
5. Test from your laptop using the VM's **External IP** (shown on the VM instances page):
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
  2. Check `llm-server-t4` and click **Stop** (top bar).
  - While stopped, **GPU and CPU billing drop to $0/hr** (only ~$10/month prorated for the 100 GB disk remains). Click **Start / Resume** next time you need it.
- **Full teardown (zero ongoing cost):**
  1. On **VM instances**, check `llm-server-t4` → click **Delete**.
  2. On **VPC Network → Firewall**, check `allow-llm-server-from-my-ip` → click **Delete**.

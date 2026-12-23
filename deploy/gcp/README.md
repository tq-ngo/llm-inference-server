# GCP Deployment Guide (NVIDIA T4)

Target architecture for cloud development, GPU benchmarking, and deployment on **Google Cloud Platform (GCP)**:

- **Compute:** Compute Engine `n1-standard-4` (4 vCPU, 15 GB RAM) + **1× NVIDIA T4 (16 GB VRAM)** (~$0.50/hr on-demand; $0 compute when stopped).
- **Container Registry:** GCP **Artifact Registry** (Docker format).
- **Precision & Models:** `DType::F16` on CUDA (`sm_75` Turing Tensor Cores)—fits `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB), `1.5B` (~3 GB), up to `7B` (~14 GB) inside 16 GB VRAM.

> **First time on GCP?** Run the interactive setup wizard to walk through all steps below (billing, budget alert, T4 GPU quota, Artifact Registry, VM creation, and firewall rules) and save your config to `.env.gcp`:
>
> ```bash
> ./deploy/gcp/setup-wizard.sh
> ```

---

## 1. One-Time GCP Account & Cost Guardrails

1. **Create a GCP Project** in the [Google Cloud Console](https://console.cloud.google.com/) (e.g., `llm-inference-server`).
2. **Billing & Credits:**
   - Enable Billing on the project (new GCP accounts receive $300 in 90-day credits; Google AI Pro subscribers can also link their monthly Google Developer Program credit).
   - **Upgrade from Free Trial to a paid billing account** so GPU quotas can be approved (your free credits still apply before your card is charged).
3. **Set a Budget Alert first:**
   - Go to **Billing → Budgets & alerts → Create budget** (e.g., $20/month with email alerts at 50%, 90%, 100%).
4. **Request NVIDIA T4 GPU Quota:**
   - Go to **IAM & Admin → Quotas & System Limits**.
   - Filter by `NVIDIA_T4_GPUS` in a T4-available region (e.g., `us-central1` or `us-west1`).
   - Request an increase from `0` to `1` (usually approved within minutes to a few hours).

---

## 2. Create the T4 GPU VM (Deep Learning VM Image)

Using Google's Deep Learning VM image gives you NVIDIA drivers, CUDA toolkit, and Docker pre-installed:

```bash
export PROJECT_ID="your-gcp-project-id"
export ZONE="us-central1-a"
export INSTANCE_NAME="llm-server-t4"

gcloud config set project "$PROJECT_ID"

gcloud compute instances create "$INSTANCE_NAME" \
  --zone="$ZONE" \
  --machine-type=n1-standard-4 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --maintenance-policy=TERMINATE \
  --image-family=common-cu129-ubuntu-2204-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True" \
  --tags=llm-inference-server
```

Verify the GPU after SSHing in (`gcloud compute ssh "$INSTANCE_NAME" --zone="$ZONE"`):

```bash
nvidia-smi
```

---

## 3. Firewall Rules (Least Privilege)

Restrict HTTP (`8080`) and gRPC (`8081`) to **your current public IP** (or tunnel them over SSH port forwarding instead of opening public ports):

```bash
MY_IP="$(curl -s https://ifconfig.me)/32"

gcloud compute firewall-rules create allow-llm-server-from-my-ip \
  --allow=tcp:8080,tcp:8081 \
  --source-ranges="$MY_IP" \
  --target-tags=llm-inference-server
```

---

## 4. Artifact Registry & CUDA Container Build

Create a Docker repository in Artifact Registry and push the CUDA image built with `deploy/Dockerfile.cuda`:

```bash
export REGION="us-central1"
export REPO="llm-inference"

gcloud artifacts repositories create "$REPO" \
  --repository-format=docker \
  --location="$REGION"

gcloud auth configure-docker "${REGION}-docker.pkg.dev"

docker build -f deploy/Dockerfile.cuda \
  -t "${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/server:cuda" .

docker push "${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/server:cuda"
```

Run on the T4 VM:

```bash
docker run --rm --gpus all \
  -p 8080:8080 -p 8081:8081 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  "${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/server:cuda"
```

---

## 5. Stop & Teardown (Avoid Idle Charges!)

**Stop the VM** whenever you finish a session (you stop paying for the GPU + CPU immediately; only ~$10/mo prorated for the 100 GB disk remains):

```bash
gcloud compute instances stop "$INSTANCE_NAME" --zone="$ZONE"
```

**Start it back up** for your next session:

```bash
gcloud compute instances start "$INSTANCE_NAME" --zone="$ZONE"
```

**Full teardown** when you no longer need the VM:

```bash
gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE"
gcloud compute firewall-rules delete allow-llm-server-from-my-ip
```

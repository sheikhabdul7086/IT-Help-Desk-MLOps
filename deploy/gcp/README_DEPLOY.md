# Deploying IT Helpdesk AI to GCP (Free-Tier Guide)

This directory contains ready-to-use deployment artifacts for running the **IT Helpdesk AI** FastAPI service on **Google Cloud Run** (or a **GCE `e2-micro` / `e2-small` VM**) paired with a free-tier **PostgreSQL** database.

---

## 1. Prerequisites

1. Install and authenticate the Google Cloud CLI:
   ```bash
   gcloud auth login
   gcloud config set project YOUR_GCP_PROJECT_ID
   ```
2. Enable required GCP APIs:
   ```bash
   gcloud services enable \
     run.googleapis.com \
     cloudbuild.googleapis.com \
     artifactregistry.googleapis.com \
     secretmanager.googleapis.com
   ```
3. Verify `.dockerignore` at the repository root excludes `.git`, `.venv`, `mlruns`, `.dvc/cache`, `data/raw`, `data/interim`, `data/helpdesk.db`, `models/distilbert_*/checkpoints`, and `.env`, while retaining:
   - `src/`, `configs/`
   - `models/distilbert_*/` (final ONNX/model weights + `label_classes.npy`)
   - `models/baseline_*.joblib`, `models/security_detector.joblib`
   - `data/vector_store/`, `data/processed/`, `data/security/`

---

## 2. Choose a Free-Tier PostgreSQL Database

Cloud Run containers are ephemeral—local SQLite (`data/helpdesk.db`) resets on cold starts/redeployments. Set `DATABASE_URL` to a persistent PostgreSQL instance:

- **Option A — Neon (Serverless Free Tier, Recommended for Zero Ops)**
  1. Create a free project at [neon.tech](https://neon.tech).
  2. Copy the connection string:
     `postgresql://USER:PASSWORD@ep-xxxx.us-east-2.aws.neon.tech/neondb?sslmode=require`
- **Option B — GCE `e2-micro` Free-Tier VM with Docker Postgres**
  1. Provision an `e2-micro` VM in `us-central1`, `us-west1`, or `us-east1` (eligible for GCP Always Free tier).
  2. Run Postgres in a persistent container:
     ```bash
     docker run -d --name helpdesk-postgres \
       --restart unless-stopped \
       -e POSTGRES_USER=helpdesk \
       -e POSTGRES_PASSWORD=STRONG_PASSWORD \
       -e POSTGRES_DB=helpdesk \
       -v helpdesk_pgdata:/var/lib/postgresql/data \
       -p 5432:5432 \
       postgres:16-alpine
     ```
  3. Restrict firewall ingress on port `5432` to trusted VPC/Cloud Run ranges.
- **Option C — Cloud SQL for PostgreSQL**
  - Create a `db-f1-micro` instance (note: Cloud SQL is billed, not Always Free, so stop/delete when not demoing).

---

## 3. Deploy to GCP Cloud Run

### Method A: Automated Bash Script (`deploy_cloud_run.sh`)

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/helpdesk?sslmode=require"
export GROQ_API_KEY="gsk_..."
export AUTH_SECRET_KEY="$(openssl rand -hex 32)"
# Optional:
# export XAI_API_KEYS="..."
# export MLFLOW_TRACKING_URI="..."

chmod +x deploy/gcp/deploy_cloud_run.sh
./deploy/gcp/deploy_cloud_run.sh
```

> **Note:** If ONNX DistilBERT + `all-MiniLM-L6-v2` embeddings exceed `1Gi` under concurrent load, increase `--memory 2Gi` in `deploy_cloud_run.sh` (already set to `2Gi` in `cloudrun-service.yaml`).

### Method B: Declarative Knative YAML (`cloudrun-service.yaml`)

1. Build and push the image:
   ```bash
   gcloud builds submit --tag gcr.io/YOUR_GCP_PROJECT_ID/helpdesk-api:latest .
   ```
2. Replace `PROJECT_ID` and placeholder environment values in `deploy/gcp/cloudrun-service.yaml` (or store secrets in Secret Manager).
3. Apply the service manifest:
   ```bash
   gcloud run services replace deploy/gcp/cloudrun-service.yaml --region us-central1
   gcloud run services add-iam-policy-binding helpdesk-api \
     --region us-central1 \
     --member="allUsers" \
     --role="roles/run.invoker"
   ```

---

## 4. Alternative: Single-VM Deployment on GCE (`e2-micro` / `e2-small`)

If you want the **FastAPI API + Prometheus + Grafana + PostgreSQL** stack running together on one VM:

1. Create a GCE instance (`e2-small` recommended for 2 GB RAM; `e2-micro` has 1 GB RAM so configure 2 GB swap first).
2. Copy the repo (or pull the built image from `gcr.io/PROJECT_ID/helpdesk-api:latest`).
3. Create `.env` on the VM with `DATABASE_URL`, `GROQ_API_KEY`, `AUTH_SECRET_KEY`, etc.
4. Start the full stack with Docker Compose:
   ```bash
   docker compose up -d
   ```
5. Access services (after opening firewall rules or SSH port-forwarding):
   - FastAPI & Web UI: `http://VM_IP:8000`
   - Prometheus: `http://VM_IP:9090`
   - Grafana: `http://VM_IP:3000` (auto-provisions `monitoring/grafana/dashboards/helpdesk_observability.json`)

---

## 5. Post-Deployment Verification

```bash
SERVICE_URL=$(gcloud run services describe helpdesk-api --region us-central1 --format 'value(status.url)')

# Health check
curl -fsS "${SERVICE_URL}/health"

# Prometheus metrics endpoint
curl -fsS "${SERVICE_URL}/metrics" | head -n 20
```

#!/usr/bin/env bash
# Deploy the IT Helpdesk AI API to Google Cloud Run (free-tier friendly defaults).
#
# Usage:
#   export PROJECT_ID="my-gcp-project"
#   export REGION="us-central1"
#   export DATABASE_URL="postgresql://..."
#   export GROQ_API_KEY="..."
#   export AUTH_SECRET_KEY="..."
#   ./deploy/gcp/deploy_cloud_run.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-helpdesk-api}"
IMAGE_NAME="gcr.io/${PROJECT_ID}/${SERVICE_NAME}:latest"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: PROJECT_ID is not set and no default gcloud project is configured." >&2
  echo "Run: export PROJECT_ID=your-gcp-project-id" >&2
  exit 1
fi

echo "==> Building container image via Cloud Build: ${IMAGE_NAME}"
gcloud builds submit \
  --project "${PROJECT_ID}" \
  --tag "${IMAGE_NAME}" \
  .

# Collect optional runtime environment variables if exported locally.
# For production, prefer Google Secret Manager (--set-secrets) over plain env vars.
ENV_ARGS=()
[[ -n "${DATABASE_URL:-}" ]] && ENV_ARGS+=("DATABASE_URL=${DATABASE_URL}")
[[ -n "${GROQ_API_KEY:-}" ]] && ENV_ARGS+=("GROQ_API_KEY=${GROQ_API_KEY}")
[[ -n "${XAI_API_KEYS:-}" ]] && ENV_ARGS+=("XAI_API_KEYS=${XAI_API_KEYS}")
[[ -n "${AUTH_SECRET_KEY:-}" ]] && ENV_ARGS+=("AUTH_SECRET_KEY=${AUTH_SECRET_KEY}")
[[ -n "${MLFLOW_TRACKING_URI:-}" ]] && ENV_ARGS+=("MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI}")

DEPLOY_FLAGS=(
  --project "${PROJECT_ID}"
  --region "${REGION}"
  --image "${IMAGE_NAME}"
  --platform managed
  --memory 1Gi
  --cpu 1
  --min-instances 0
  --max-instances 2
  --port 8000
  --allow-unauthenticated
)

if [[ ${#ENV_ARGS[@]} -gt 0 ]]; then
  IFS=,
  DEPLOY_FLAGS+=(--set-env-vars "${ENV_ARGS[*]}")
  unset IFS
fi

echo "==> Deploying ${SERVICE_NAME} to Cloud Run (${REGION})..."
gcloud run deploy "${SERVICE_NAME}" "${DEPLOY_FLAGS[@]}"

echo "==> Deployment complete. Service URL:"
gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format "value(status.url)"

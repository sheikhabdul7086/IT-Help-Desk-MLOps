#!/usr/bin/env bash
# Prepare and launch the full Docker Compose stack on a GCP Compute Engine VM (e2-small / e2-micro).
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
ZONE="${ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-helpdesk-mlops-vm}"
MACHINE_TYPE="${MACHINE_TYPE:-e2-small}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: Set PROJECT_ID (e.g. export PROJECT_ID=my-gcp-project)" >&2
  exit 1
fi

echo "==> Creating GCE VM ${VM_NAME} (${MACHINE_TYPE}) in ${ZONE}..."
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --boot-disk-size=30GB \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud \
  --tags=http-server

gcloud compute firewall-rules create allow-helpdesk-ports \
  --project="${PROJECT_ID}" \
  --allow=tcp:8000,tcp:3000,tcp:5000,tcp:9090 \
  --target-tags=http-server || true

echo "==> VM ready. SSH in, clone repo, copy .env, and run: docker compose up --build -d"

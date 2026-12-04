# SecureGen Helpdesk — GenAI-Powered Intelligent IT Helpdesk (MLOps + IS)

Unified **MLOps + Information Security** system combining ONNX-accelerated ticket triage, phishing and prompt-injection screening, runtime PII/secret masking, hardened Retrieval-Augmented Generation (RAG), Role-Based Access Control (RBAC), tamper-evident hash-chained audit logging, and live observability.

## Team
- **Abdullah Kamal** (`23L-0898`)
- **Abdullah Ijaz** (`23L-1000`)
- **Bilal Razaq** (`23L-0812`)

## Deliverable Documentation
- **How to Run:** [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)
- **System Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Security Analysis (Findings, Results, Performance & Lessons):** [docs/SECURITY_ANALYSIS.md](docs/SECURITY_ANALYSIS.md)
- **IS Security Evaluation Summary:** [reports/IS_Security_Results_Report.md](reports/IS_Security_Results_Report.md)

---

## Architecture Overview

1. **Privacy & Data Minimization (`src/security/masking.py`):**
   Strips HTML/scripts and redacts emails, phone numbers, API keys/tokens (`xai-`, `sk-`, `ghp_`, `AKIA`, `Bearer`), credential URIs, and password assignments **before** database persistence or external LLM calls.
2. **Security-Risk Detector & Policy Gate (`src/security/detector.py`, `src/security/policy.py`):**
   Hybrid deterministic rule engine (phishing URLs, credential harvesting, prompt-injection patterns, exposed secrets) + `scikit-learn` TF-IDF/Logistic Regression risk classifier (`models/security_detector.joblib`). High-risk tickets are held (`pending_analyst`) and require analyst approval before RAG execution.
3. **Tier 1 — Triage (`src/models/`, `src/api/inference.py`):**
   Fine-tuned `distilbert-base-uncased` exported to INT8-quantized **ONNX Runtime** (`<65 MB` per model) for sub-150ms CPU classification of `category` and `priority`, benchmarked against a `TF-IDF + Logistic Regression` baseline tracked in MLflow.
4. **Tier 2 — Hardened RAG Co-Pilot (`src/rag/`):**
   `sentence-transformers/all-MiniLM-L6-v2` + persistent **ChromaDB** (`data/vector_store/`) retrieving top-3 resolved tickets, wrapped in `<UNTRUSTED_USER_TICKET>` and `<REFERENCE_PAST_RESOLUTIONS>` delimiters with strict anti-injection and advisory-only system prompts (`x.ai` Grok with key rotation, `Groq`, `local_hf`, or deterministic `extractive` fallback).
5. **Multi-Page Web App, RBAC & Hash-Chained Audit Log (`src/api/`):**
   - **Phase 1 Auth Gate:** Sign in as **Helpdesk User** (`user` / `user123`) or **Security Analyst** (`analyst` / `analyst123`) using HMAC-SHA256 bearer tokens.
   - **Multi-View Workspace:** Dashboard Overview, Submit & Test Ticket (with 4 one-click demo presets), Analyst Review Queue (inline category/priority/resolution overrides), Tamper-Evident Security Audit Trail (`/audit-logs/verify`), and Drift & Observability.
   - **Persistence:** SQLite locally (`data/helpdesk.db`) or **PostgreSQL** via `DATABASE_URL`.
6. **Observability & Drift Monitoring (`src/api/metrics.py`, `src/monitoring/drift_monitor.py`):**
   - **Prometheus** (`/metrics`) + **Grafana** dashboard (`monitoring/grafana/dashboards/helpdesk_observability.json`).
   - **Evidently AI** data drift, OOV anomaly rate, prediction shift, and agent override-rate alerts (`reports/monitoring/evidently_drift_report.html`).

---

## Project Layout

```text
project/
  configs/rag.yaml              # DVC-tracked RAG & prompt-injection defense config
  data/
    raw/                        # Kaggle IT Support CSVs (DVC-tracked)
    processed/                  # Cleaned + stratified 70/15/15 parquet splits
    security/                   # Labelled phishing, secret, prompt-injection & benign test set
    vector_store/               # ChromaDB index (DVC-tracked)
  deploy/gcp/                   # Cloud Run YAML, deploy script & GCP free-tier guide
  models/                       # Baseline joblib, DistilBERT checkpoints + ONNX, security detector
  monitoring/                   # Prometheus config + Grafana datasource & dashboard
  reports/                      # Metrics JSON, confusion matrices, Evidently drift reports & IS report
  src/
    api/                        # FastAPI app, RBAC auth, SQLAlchemy DB/audit chain, multi-page UI
    common/                     # Shared MLflow setup
    data/                       # Phase 1 ingest, clean, validate, EDA, split
    models/                     # Baseline, DistilBERT training, full-test eval, ONNX export & latency
    monitoring/                 # Evidently AI drift & OOV monitor
    rag/                        # ChromaDB indexer, hardened RAG generator, ROUGE-L/similarity eval
    security/                   # Runtime masking, hybrid detector, policy gating
  tests/                        # Unit, API contract, security, RBAC/audit, drift & regression tests
  Dockerfile
  docker-compose.yml
  dvc.yaml
```

---

## Local Setup & Pipeline Commands

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (or source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

### Run MLOps & Security Pipelines
```bash
dvc repro                                  # Run data_pipeline, baseline, distilbert, rag_index, rag_eval
python -m src.security.detector            # Train & evaluate hybrid phishing/prompt-injection detector
python -m src.models.export_onnx           # Export INT8 ONNX models & 200-row gold benchmark
python -m src.models.benchmark_latency       # Benchmark ONNX CPU latency (p50/p95/p99)
python -m src.monitoring.drift_monitor     # Run Evidently AI drift & OOV check
```

### Run Local Dev Server (SQLite)
```bash
uvicorn src.api.main:app --reload --port 8000
# Open http://127.0.0.1:8000
```

### Run Full Containerized Stack (Docker Compose + PostgreSQL + MLflow + Prometheus + Grafana)
```bash
docker compose up --build -d
```
- **Web App & API:** http://localhost:8000
- **MLflow Tracking UI:** http://localhost:5000
- **Prometheus:** http://localhost:9090
- **Grafana Dashboard:** http://localhost:3000 (default `admin` / `admin`)
- **PostgreSQL:** `localhost:5432` (`helpdesk` / `helpdesk_pass`)

---

## Testing & Linting

```bash
ruff check src tests
pytest tests/ -v
```

---

## In-Person Demo Runbook (4 Scenarios)
1. **Login & RBAC:** Sign in at http://localhost:8000 as `user` / `user123`; confirm access is restricted to Dashboard, Submit Ticket, and My Tickets (analyst endpoints return `403`).
2. **Normal Triage + Runtime PII/Secret Masking:** Use Preset 1 (*Benign VPN Ticket*) and Preset 2 (*Exposed Secret & PII*) on the Submit page; verify ONNX triage predictions, advisory RAG playbook, and redaction of emails/API keys/DB URIs before DB storage.
3. **Phishing & Prompt-Injection Detection:** Submit Preset 3 (*Phishing*) and Preset 4 (*Prompt Injection*); verify `HIGH` risk flag, security explanation, and `Security Gate Active` blocking RAG output for non-analysts.
4. **Analyst Review, Override & Audit Verification:** Sign out and sign in as `analyst` / `analyst123`; open **Analyst Review Queue**, approve RAG or submit an inline **Edit & Override**, then open **Security Audit Trail** and click **Verify Hash-Chain Integrity**, followed by **Drift & Observability**.

# How to Run SecureGen Helpdesk

**Team:**
- **Abdullah Kamal** (`23L-0898`)
- **Abdullah Ijaz** (`23L-1000`)
- **Bilal Razaq** (`23L-0812`)

---

## 1. Prerequisites

- **Python:** 3.11+ (verified locally on Python 3.11 and 3.13)
- **Optional (for containerized stack):** Docker Engine / Docker Desktop with Docker Compose v2+
- **Environment file (optional):** Copy `.env.example` to `.env`. The entire system runs offline/locally using SQLite + ONNX Runtime + deterministic `extractive` RAG fallback even if `.env` API keys are left blank.

```bash
cp .env.example .env
```

---

## 2. Option A — Quick Local Run (Python + SQLite + Uvicorn)

1. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

2. **Start the FastAPI server and Web UI:**
   ```bash
   uvicorn src.api.main:app --host 127.0.0.1 --port 8000
   ```

3. **Open the application in your browser:**
   - Web App: http://127.0.0.1:8000
   - OpenAPI / Swagger Docs: http://127.0.0.1:8000/docs
   - Prometheus Metrics: http://127.0.0.1:8000/metrics

---

## 3. Option B — Full Containerized Stack (Docker Compose + PostgreSQL + MLflow + Prometheus + Grafana)

1. **Build and launch all 5 services:**
   ```bash
   docker compose build api
   docker compose up -d
   ```
2. **Verify all containers are running:**
   ```bash
   docker ps --filter "name=helpdesk_"
   ```
3. **Access local service endpoints:**
   - **Web App & FastAPI:** http://localhost:8000
   - **MLflow Tracking Server:** http://localhost:5000
   - **Prometheus UI:** http://localhost:9090 (target `helpdesk-api` scrapes `api:8000/metrics` every 10s)
   - **Grafana Dashboard:** http://localhost:3000 (default credentials: `admin` / `admin`; pre-provisioned dashboard: *IT Helpdesk AI Observability*)
   - **PostgreSQL 16:** `localhost:5432` (`helpdesk` / `helpdesk_pass` / DB `helpdesk`)
4. **Stop the stack when finished:**
   ```bash
   docker compose down
   ```

---

## 4. Multi-Page Web App Walkthrough & Demo Credentials

When you open http://localhost:8000 (or http://127.0.0.1:8000), the app enforces an **Authentication Gate** first:

| Persona | Username | Password | Accessible Pages |
| :--- | :--- | :--- | :--- |
| **Helpdesk User** | `user` | `user123` | `Dashboard Overview`, `Submit Support Ticket`, `My Submitted Tickets` |
| **Security Analyst** | `analyst` | `analyst123` | `Dashboard Overview`, `Submit & Test Ticket`, `Analyst Review Queue`, `Security Audit Trail`, `Drift & Observability` |

### Recommended 4-Step Verification Flow
1. **Sign in as `user` / `user123`:**
   - Go to **Submit Support Ticket**.
   - Click **Preset 1 (*Benign VPN Ticket*)** -> **Analyze & Screen Ticket**: verifies `LOW` risk, ONNX DistilBERT classification, and advisory RAG playbook.
   - Click **Preset 2 (*Exposed Secret & PII*)**: verifies emails, phone numbers, `xai-...` tokens, and `postgresql://user:pass@...` credential URIs are masked **before** database storage or LLM calls.
   - Click **Preset 3 (*Phishing / Social Eng.*)** or **Preset 4 (*Prompt Injection Attack*)**: verifies `HIGH` risk detection and the **Security Gate Active** lock blocking RAG output for standard users.
   - Check **My Submitted Tickets** (only tickets submitted by `user` are visible; analyst endpoints remain blocked with `403 Forbidden`).
2. **Sign out and sign in as `analyst` / `analyst123`:**
   - Inspect **Dashboard Overview** for ticket totals, pending analyst counts, category distribution, and security risk breakdown.
   - Open **Analyst Review Queue**, select a `HIGH`-risk held ticket, click **Approve & Generate Advisory RAG Playbook** or **Edit & Override** to record category/priority/resolution corrections (`agent_accepted = "edited"`).
   - Open **Security Audit Trail** and click **Verify Hash-Chain Integrity** to run cryptographic SHA-256 chain validation (`GET /audit-logs/verify`).
   - Open **Drift & Observability** and click **Run Drift Check Now** (`POST /monitoring/run-drift`), then open the generated Evidently HTML report.

---

## 5. Running Pipelines, Benchmarks, Tests & Linting

### Automated Tests & Linter
```bash
ruff check src tests
pytest tests/ -v
```
Runs 31 automated checks across:
- `tests/test_data_pipeline.py` (offline sanitization & deduplication)
- `tests/test_security_core.py` (PII/secret masking, phishing, credential harvesting, prompt injection, policy gating, detector thresholds)
- `tests/test_rag_security.py` (RAG untrusted delimiters & pre-LLM masking)
- `tests/test_rbac_and_audit.py` (HMAC bearer auth, RBAC `403`, SHA-256 audit-chain tamper detection)
- `tests/test_api_contracts.py` (end-to-end FastAPI endpoints & DB persistence)
- `tests/test_model_regression.py` (security detector, TF-IDF baseline & ONNX DistilBERT gold-slice regression + `<260 MB` size gate)
- `tests/test_monitoring_drift.py` (Evidently AI drift report & retraining alert triggers)

### Individual CLI Modules
```bash
# Train & evaluate hybrid phishing/prompt-injection security detector
python -m src.security.detector

# Export INT8 ONNX models & 200-row gold benchmark slice (no retraining needed)
python -m src.models.export_onnx

# Benchmark ONNX CPU inference latency (p50 / p95 / p99)
python -m src.models.benchmark_latency

# Run Evidently AI drift, OOV & override-rate monitor
python -m src.monitoring.drift_monitor

# Run full DVC pipeline (requires data/raw CSVs)
dvc repro
```

---

## 6. Troubleshooting

- **External LLM billing / API keys unavailable:** In `configs/rag.yaml`, `llm_backend: xai` automatically falls back to deterministic `extractive (fallback)` on any provider/key failure so `/suggest-resolution` never crashes. You can also set `llm_backend: groq` (with `GROQ_API_KEY` in `.env`) or `llm_backend: extractive`.
- **PostgreSQL connection driver:** `src/api/db.py` automatically normalizes `postgresql://` to `postgresql+psycopg2://` so `psycopg2-binary` works seamlessly with SQLAlchemy `2.x`.
- **Port conflicts on `5432`, `8000`, `5000`, `9090`, or `3000`:** Stop any local services/containers already occupying those ports before running `docker compose up -d`.

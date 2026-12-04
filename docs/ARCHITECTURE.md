# Project Architecture — SecureGen Helpdesk (MLOps + IS)

**Team:**
- **Abdullah Kamal** (`23L-0898`)
- **Abdullah Ijaz** (`23L-1000`)
- **Bilal Razaq** (`23L-0812`)

---

## 1. Architectural Overview

![SecureGen Helpdesk Architecture](../reports/figures/architecture_diagram.png)

SecureGen Helpdesk unifies a **Two-Tier GenAI MLOps pipeline** with a **security-first defense-in-depth wrapper** for enterprise IT support ticket triage and advisory resolution drafting. Every incoming ticket passes through runtime privacy masking, hybrid threat screening, policy gating, ONNX-accelerated Transformer classification, and hardened Retrieval-Augmented Generation (RAG), backed by Role-Based Access Control (RBAC), a SHA-256 hash-chained audit trail, and live observability.

```mermaid
flowchart TD
    UI["Multi-Page Web App<br/>(Auth Gate -> Role Views)"] -->|Bearer Token + JSON| API["FastAPI Gateway (src/api/main.py)"]
    API --> AUTH["RBAC & HMAC Auth<br/>(src/api/auth.py)"]
    API --> RISK["1. Hybrid Security-Risk Detector<br/>Rules + TF-IDF/LogReg (src/security/detector.py)"]
    API --> MASK["2. Runtime PII & Secret Masker<br/>(src/security/masking.py)"]
    MASK --> ONNX["3. Tier-1 Triage (ONNX Runtime INT8)<br/>DistilBERT Category & Priority (src/api/inference.py)"]
    RISK --> POL["4. Security Policy Gate<br/>(src/security/policy.py)"]
    ONNX --> DB["PostgreSQL / SQLite + Hash-Chained AuditLog<br/>(src/api/db.py)"]
    POL -->|Low/Med or Analyst Approved| RAG["5. Hardened RAG Co-Pilot<br/>ChromaDB + Untrusted Delimiters + LLM/Fallback (src/rag/generate.py)"]
    POL -->|High Risk & Non-Approved| HOLD["Blocked: Held for Analyst Review"]
    API -->|/metrics| PROM["Prometheus (:9090)"] --> GRAF["Grafana (:3000)"]
    DB --> EVID["Evidently AI Drift & OOV Monitor<br/>(src/monitoring/drift_monitor.py)"]
```

---

## 2. Component Architecture

### 2.1 Multi-Page Web Application (`src/api/static/`)
Implemented across [index.html](file:///e:/D%20data/Semester%207/MLOps/project/src/api/static/index.html), [styles.css](file:///e:/D%20data/Semester%207/MLOps/project/src/api/static/styles.css), and [app.js](file:///e:/D%20data/Semester%207/MLOps/project/src/api/static/app.js) as a multi-phase client application:
1. **Authentication Gate (`#authGate`):** Blocks workspace access until `POST /auth/login` issues a signed bearer token (`user` or `analyst`).
2. **Role-Scoped App Shell (`#appShell`):**
   - **Helpdesk User views:** `Dashboard Overview`, `Submit Support Ticket` (with 4 security/MLOps presets), and `My Submitted Tickets`.
   - **Security Analyst views:** `Dashboard Overview`, `Submit & Test Ticket`, `Analyst Review Queue` (filtering, high-risk approval, and inline category/priority/resolution override form), `Security Audit Trail` (live table + cryptographic hash-chain verification), and `Drift & Observability` (ONNX latency, security metrics, RAG metrics, Evidently AI trigger, and links to Prometheus/Grafana/MLflow).

### 2.2 Authentication & RBAC (`src/api/auth.py`)
- Issues HMAC-SHA256 signed bearer tokens (`payload_b64.sig_b64`) with expiry (`exp`).
- FastAPI dependencies (`get_current_user`, `require_analyst`) enforce least-privilege access:

| Endpoint | `user` | `analyst` | Unauthenticated |
| :--- | :---: | :---: | :---: |
| `GET /health`, `GET /metrics`, `POST /auth/login` | Allowed | Allowed | Allowed |
| `POST /predict` | Allowed | Allowed | `401` |
| `GET /my-tickets` | Own tickets only | Own tickets | `401` |
| `POST /suggest-resolution` (low/medium own ticket) | Allowed | Allowed | `401` |
| `POST /suggest-resolution?approve_high_risk=true` | `403` | Allowed | `401` |
| `GET /tickets`, `GET /stats`, `POST /feedback` | `403` | Allowed | `401` |
| `GET /audit-logs`, `GET /audit-logs/verify`, `/monitoring/*` | `403` | Allowed | `401` |

### 2.3 Privacy Masking & Hybrid Threat Detection (`src/security/`)
- **`masking.py` (`mask_sensitive_data`, `mask_ticket`):**
  1. Strips `<script>`, `<style>`, HTML comments, and tags.
  2. Redacts credential URIs (`postgres://user:pass@...` -> `[REDACTED_CREDENTIAL_URI]`).
  3. Redacts API/Bearer tokens (`xai-`, `sk-`, `ghp_`, `AKIA`, `Bearer ...` -> `[REDACTED_TOKEN]`).
  4. Redacts explicit secret assignments (`password=...`, `api_key:...` -> `[REDACTED_SECRET]`).
  5. Redacts email addresses (`[EMAIL]`) and phone numbers (`[PHONE]`) while avoiding IPv4 false positives.
- **`detector.py` (`SecurityDetector`, `assess_security_risk`):**
  - Inspects **raw** text + extracted URLs *before* masking so phishing URLs and secrets are accurately detected even though the stored/forwarded copy is sanitized.
  - Combines deterministic rules (`prompt_injection`, `phishing_link`, `credential_harvesting`, `exposed_secret`) with a `FeatureUnion` (word 1–2 gram + `char_wb` 3–5 gram TF-IDF) + balanced `LogisticRegression` pipeline (`models/security_detector.joblib`).
- **`policy.py` (`evaluate_ticket_policy`):**
  - `high` risk -> `review_status = "pending_analyst"`, `allow_rag = False` unless `actor_role == "analyst"` and `analyst_approved == True`.
  - `medium` risk -> `review_status = "advisory_warning"`, `allow_rag = True` with masked text and warning banner.
  - `low` risk -> `review_status = "auto"`, `allow_rag = True`.
  - Always sets `advisory_only = True`.

### 2.4 Tier-1 Classification & ONNX Serving (`src/models/`, `src/api/inference.py`)
- **Training Pipeline:**
  - Baseline: `TF-IDF (20k, 1-2 ngrams)` + `LogisticRegression(class_weight="balanced")` (`src/models/baseline.py`).
  - Transformer: Fine-tuned `distilbert-base-uncased` with `WeightedTrainer` class-weighted cross-entropy and `EarlyStoppingCallback` (`src/models/distilbert_train.py`), evaluated on the full 4,287-row test split (`src/models/eval_full_test.py`).
- **ONNX Runtime Optimization (`src/models/export_onnx.py`):**
  - Exports both `category` and `priority` models to ONNX and applies dynamic INT8 quantization (`64.24 MB` each).
  - `src/api/inference.py` loads `onnxruntime.InferenceSession` (`intra_op_num_threads=4`, `ORT_ENABLE_ALL`) first, falling back to PyTorch DistilBERT or TF-IDF if `.onnx` is absent.

### 2.5 Tier-2 Hardened RAG Co-Pilot (`src/rag/`, `configs/rag.yaml`)
- **Vector Index (`build_index.py`):** Embeds 5,000 resolved training tickets using `sentence-transformers/all-MiniLM-L6-v2` into a persistent ChromaDB collection (`data/vector_store/`).
- **Prompt Hardening (`configs/rag.yaml`, `generate.py`):**
  - Re-runs `mask_sensitive_data()` on both the query ticket and retrieved resolutions before embedding/prompt construction.
  - Wraps ticket content inside `<UNTRUSTED_USER_TICKET>` and retrieved chunks inside `<REFERENCE_PAST_RESOLUTIONS>`.
  - System prompt instructs the LLM to treat all enclosed text strictly as untrusted data and produce only an advisory troubleshooting checklist.
- **Resilient Backends:** Supports `xai` (with multi-key round-robin rotation in `key_rotation.py`), `groq`, `local_hf` (`flan-t5-base`), and automatic `extractive` fallback on provider/network/billing failures.

### 2.6 Persistence & Tamper-Evident Audit Trail (`src/api/db.py`)
- Uses SQLAlchemy ORM supporting SQLite locally (`data/helpdesk.db`) and PostgreSQL in Docker/production (normalizing `postgresql://` -> `postgresql+psycopg2://`).
- **`tickets` table:** Stores masked `subject`/`description`, `submitted_by`, predictions + confidences, `risk_level`, `risk_score`, `security_flags`, `risk_explanation`, `review_status`, and `redactions_json`.
- **`feedback` table:** Stores analyst decisions (`yes` / `no` / `edited`), `corrected_category`, `corrected_priority`, `corrected_resolution`, and `notes`.
- **`audit_logs` table:** Implements a cryptographic SHA-256 hash chain (`prev_hash` + ticket ID + actor + role + action + sorted `details_json` + UTC timestamp -> `entry_hash`). `verify_audit_chain()` recomputes every link from `GENESIS_HASH = "0"*64` to detect any post-hoc modification.

### 2.7 MLOps Lifecycle, Containerization & Observability
- **DVC (`dvc.yaml`, `dvc.lock`):** Tracks `data_pipeline -> baseline / distilbert / rag_index -> rag_eval` + DagsHub remote.
- **MLflow (`src/common/mlflow_utils.py`):** Tracks parameters, metrics, confusion matrices, and registers `it-helpdesk-distilbert-category` (`Staging`).
- **Prometheus & Grafana (`src/api/metrics.py`, `monitoring/`):** Exports request counts, predict/RAG latency histograms, category/priority distributions, security risk counts, feedback outcomes, and PII redactions to Prometheus (`:9090`) and Grafana (`:3000`).
- **Evidently AI (`src/monitoring/drift_monitor.py`):** Compares production DB tickets against the training reference distribution for feature drift, prediction shift, OOV rate, and agent override rate, generating HTML reports and raising retraining alerts.
- **Docker Compose (`Dockerfile`, `docker-compose.yml`):** Orchestrates `postgres`, `mlflow`, `api`, `prometheus`, and `grafana`; `deploy/gcp/` contains Cloud Run deployment manifests (`cloudrun-service.yaml`, `deploy_cloud_run.sh`) ready for future cloud rollout.

# SecureGen Helpdesk — Information Security & Unified MLOps Evaluation Report

**Project:** SecureGen Helpdesk (Unified MLOps + Information Security Prototype)  
**Team:**
- **Abdullah Kamal** (`23L-0898`)
- **Abdullah Ijaz** (`23L-1000`)
- **Bilal Razaq** (`23L-0812`)

For the full in-depth security analysis (threat model, findings, performance trade-offs, and lessons learned), see [docs/SECURITY_ANALYSIS.md](../docs/SECURITY_ANALYSIS.md).

---

## 1. Security Controls Implemented

1. **Runtime Privacy & Data Minimization (`src/security/masking.py`):**
   - Strips `<script>` / `<style>` / HTML tags before processing.
   - Masks database/service credential URIs (`[REDACTED_CREDENTIAL_URI]`), API/Bearer tokens (`[REDACTED_TOKEN]`), explicit secret/password assignments (`[REDACTED_SECRET]`), email addresses (`[EMAIL]`), and phone numbers (`[PHONE]`) **before** saving tickets to the database/logs or sending text to retrieval/LLM APIs.
2. **Hybrid Security-Risk Screening (`src/security/detector.py`):**
   - Evaluates raw incoming tickets and extracted URLs **before** masking using deterministic security rules (`prompt_injection`, `phishing_link`, `credential_harvesting`, `exposed_secret`) combined with a `FeatureUnion` (word 1–2 gram + char_wb 3–5 gram TF-IDF) + `LogisticRegression(class_weight="balanced")` model (`models/security_detector.joblib`).
3. **Prompt-Injection Mitigations & Advisory-Only Guardrails (`configs/rag.yaml`, `src/rag/generate.py`, `src/security/policy.py`):**
   - Wraps user input in `<UNTRUSTED_USER_TICKET>` and retrieved resolutions in `<REFERENCE_PAST_RESOLUTIONS>` delimiters.
   - Enforces non-negotiable system instructions treating ticket text strictly as untrusted data and prohibiting rule overrides, secret/prompt exfiltration, or automatic command/account execution.
   - High-risk tickets (`phishing_social_eng`, `prompt_injection`) are assigned `review_status="pending_analyst"` and blocked from routine RAG output (`gated=True`) until an authenticated Analyst explicitly approves override (`approve_high_risk=true`).
4. **Role-Based Access Control (`src/api/auth.py`):**
   - HMAC-SHA256 signed bearer tokens separating `user` and `analyst` roles.
   - `user` accounts can submit tickets, request non-held RAG playbooks, and inspect only their own tickets (`/my-tickets`); analyst-only routes (`/tickets`, `/stats`, `/feedback`, `/audit-logs`, `/audit-logs/verify`, `/monitoring/*`, and `approve_high_risk=true`) return `403 Forbidden` to `user` accounts.
5. **Tamper-Evident Hash-Chained Audit Trail (`src/api/db.py`):**
   - Appends SHA-256 hash-linked rows (`prev_hash -> entry_hash`) to `audit_logs` across ticket submissions, risk flags, blocked RAG attempts, analyst approvals, overrides, and drift alerts, verifiable via `GET /audit-logs/verify`.

---

## 2. Security Detection Evaluation Metrics

Evaluated on the curated 96-ticket labelled security dataset (`data/security/security_eval_tickets.jsonl`: `benign`: 28, `phishing_social_eng`: 24, `exposed_secret`: 20, `prompt_injection`: 24) using both 5-fold Stratified Cross-Validation and an 80/20 Stratified Holdout Split (`76 train / 20 test`), recorded in `reports/metrics/security_metrics.json`:

| Evaluation Split | Accuracy | Macro-F1 | Binary Threat Precision | Binary Threat Recall | Binary Threat F1 | Benign False-Positive Rate (FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV (ML Only)** | 0.9062 | 0.9056 | 0.9688 | 0.9118 | 0.9394 | 0.0714 |
| **5-Fold CV (Hybrid Rules + ML)** | **0.9583** | **0.9606** | **0.9714** | **1.0000** | **0.9855** | **0.0714** |
| **80/20 Holdout Test (Hybrid)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |

*Per-class 5-fold CV F1-scores (Hybrid):* `benign = 0.9630`, `exposed_secret = 1.0000`, `phishing_social_eng = 0.9231`, `prompt_injection = 0.9565`.

---

## 3. Unified MLOps Performance & Latency Metrics

| Component | Artifact / Model | Key Measured Result |
| :--- | :--- | :--- |
| **Baseline Classifier** | TF-IDF + Logistic Regression | Category `macro-F1 = 0.4641`, Priority `macro-F1 = 0.5429` (`n=4,287`) |
| **DistilBERT (PyTorch)** | `distilbert-base-uncased` | Category `macro-F1 = 0.2751`, Priority `macro-F1 = 0.4306` (`n=4,287`) |
| **DistilBERT ONNX (INT8)** | `models/distilbert_*/model.onnx` | **`64.24 MB`** each (`<260 MB`), parity `0.88` (cat) / `0.98` (prio) |
| **CPU Inference Latency** | ONNX Runtime (`n=100`, both models) | **`p50 = 90.49 ms`**, **`p95 = 114.59 ms`** (`<150 ms` SLA met), `mean = 82.00 ms` |
| **Hardened RAG Eval** | ChromaDB + `all-MiniLM-L6-v2` (`n=30`) | `ROUGE-L = 0.2428`, embedding cosine similarity `= 0.5148` (extractive fallback) |
| **Evidently AI Drift Monitor** | `src/monitoring/drift_monitor.py` | Native `evidently` engine (`mean_oov_rate = 0.0812`), HTML report + retraining alerts |

---

## 4. Verification Summary & Prototype Boundaries

- **Containerized Stack (`docker-compose.yml`):** Verified live across all 5 containers (`helpdesk_postgres` PostgreSQL 16, `helpdesk_api`, `helpdesk_mlflow`, `helpdesk_prometheus` scraping `helpdesk-api: up`, and `helpdesk_grafana` provisioned with `Prometheus` datasource and `IT Helpdesk AI Observability` dashboard).
- **Automated Verification:** `ruff check src tests` (0 errors) and `pytest tests/ -v` (**31 passed** across data, security, RAG hardening, RBAC/audit, API contracts, regression, and drift).
- **Prototype Boundaries:** Text-only IT helpdesk prototype; does not scan endpoints, detonate attachments, automatically block network traffic, or integrate with live enterprise identity providers. Detection quality depends on rule coverage and labelled security examples.

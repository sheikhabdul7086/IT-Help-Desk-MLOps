"""Phase 5+: FastAPI serving layer with RBAC, runtime PII/secret masking,
security-risk gating, hash-chained audit logging, Prometheus metrics, and
Evidently AI drift monitoring endpoints.
"""
import json
import time
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import auth, db
from .inference import predict_ticket
from .metrics import (
    FEEDBACK_TOTAL,
    PII_REDACTIONS_TOTAL,
    PREDICT_LATENCY,
    PREDICTIONS_BY_CATEGORY,
    PREDICTIONS_BY_PRIORITY,
    RAG_LATENCY,
    REQUESTS_TOTAL,
    SECURITY_RISK_TOTAL,
    render_metrics,
)
from .schemas import (
    AuditLogOut,
    AuditVerifyOut,
    FeedbackIn,
    FeedbackOut,
    LoginIn,
    PredictionOut,
    StatsOut,
    SuggestResolutionOut,
    TicketIn,
    TicketSummary,
    TokenOut,
)
from ..rag.config import load_config
from ..rag.generate import suggest_resolution
from ..security.detector import assess_security_risk
from ..security.masking import mask_ticket
from ..security.policy import evaluate_ticket_policy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
MONITORING_DIR = PROJECT_ROOT / "reports" / "monitoring"

app = FastAPI(
    title="SecureGen Helpdesk API",
    description="ONNX ticket classification, phishing/prompt-injection screening, hardened RAG & MLOps observability",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    db.init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def prometheus_metrics():
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)


@app.post("/auth/login", response_model=TokenOut)
def login(creds: LoginIn):
    user = auth.authenticate_user(creds.username, creds.password)
    if user is None:
        REQUESTS_TOTAL.labels(endpoint="/auth/login", status="401").inc()
        raise HTTPException(401, "Invalid username or password")
    token = auth.create_access_token(user)
    REQUESTS_TOTAL.labels(endpoint="/auth/login", status="200").inc()
    return TokenOut(
        access_token=token,
        username=user["username"],
        role=user["role"],
        display_name=user["display_name"],
    )


@app.get("/auth/me")
def me(current_user: dict = Depends(auth.get_current_user)):
    return current_user


@app.post("/predict", response_model=PredictionOut)
def predict(
    ticket: TicketIn,
    session: Session = Depends(db.get_session),
    current_user: dict = Depends(auth.get_current_user),
):
    raw_subject = ticket.subject or ""
    raw_description = ticket.description or ""
    if not f"{raw_subject} {raw_description}".strip():
        REQUESTS_TOTAL.labels(endpoint="/predict", status="400").inc()
        raise HTTPException(400, "Ticket description cannot be empty")

    t0 = time.perf_counter()

    # 1. Screen raw text (including URLs/secrets) before masking
    risk = assess_security_risk(raw_subject, raw_description)

    # 2. Mask PII & secrets BEFORE persisting or calling downstream models/LLMs
    masked = mask_ticket(raw_subject, raw_description)
    masked_subject = masked["masked_subject"]
    masked_description = masked["masked_description"]
    masked_text = masked["masked_text"] or "[EMPTY_AFTER_SANITIZATION]"
    redactions = masked["redactions"]

    for rtype, count in redactions.items():
        PII_REDACTIONS_TOTAL.labels(redaction_type=rtype).inc(count)

    # 3. Evaluate security policy
    policy = evaluate_ticket_policy(risk, actor_role=current_user["role"], analyst_approved=False)

    # 4. Run Tier 1 triage (ONNX DistilBERT -> PyTorch -> TF-IDF fallback)
    try:
        preds = predict_ticket(masked_text)
    except RuntimeError as e:
        REQUESTS_TOTAL.labels(endpoint="/predict", status="503").inc()
        raise HTTPException(503, str(e))

    elapsed = time.perf_counter() - t0
    PREDICT_LATENCY.observe(elapsed)
    PREDICTIONS_BY_CATEGORY.labels(category=preds["category"]["label"]).inc()
    PREDICTIONS_BY_PRIORITY.labels(priority=preds["priority"]["label"]).inc()
    SECURITY_RISK_TOTAL.labels(risk_level=risk["risk_level"]).inc()

    model_used = {"category": preds["category"]["model"], "priority": preds["priority"]["model"]}

    # 5. Persist masked ticket + risk metadata
    row = db.Ticket(
        subject=masked_subject,
        description=masked_description,
        submitted_by=current_user["username"],
        predicted_category=preds["category"]["label"],
        predicted_priority=preds["priority"]["label"],
        category_confidence=preds["category"]["confidence"],
        priority_confidence=preds["priority"]["confidence"],
        model_used_json=json.dumps(model_used),
        risk_level=risk["risk_level"],
        risk_score=risk["risk_score"],
        security_flags=json.dumps(risk["flags"]),
        risk_explanation=risk["explanation"],
        review_status=policy["review_status"],
        redactions_json=json.dumps(redactions),
    )
    session.add(row)
    session.commit()
    session.refresh(row)

    # 6. Append hash-chained audit logs
    db.append_audit_log(
        session=session,
        ticket_id=row.id,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="ticket_submitted",
        details={
            "category": row.predicted_category,
            "priority": row.predicted_priority,
            "risk_level": row.risk_level,
            "redactions": redactions,
        },
    )
    if risk["risk_level"] in ("medium", "high"):
        db.append_audit_log(
            session=session,
            ticket_id=row.id,
            actor_username="security_detector",
            actor_role="system",
            action="risk_flagged",
            details={
                "risk_level": risk["risk_level"],
                "risk_score": risk["risk_score"],
                "flags": risk["flags"],
                "review_status": policy["review_status"],
            },
        )

    REQUESTS_TOTAL.labels(endpoint="/predict", status="200").inc()
    return PredictionOut(
        ticket_id=row.id,
        category=preds["category"]["label"],
        category_confidence=preds["category"]["confidence"],
        priority=preds["priority"]["label"],
        priority_confidence=preds["priority"]["confidence"],
        model_used=model_used,
        risk_level=risk["risk_level"],
        risk_score=risk["risk_score"],
        security_flags=risk["flags"],
        risk_explanation=risk["explanation"],
        review_status=policy["review_status"],
        masked_subject=masked_subject,
        masked_description=masked_description,
        redactions=redactions,
    )


@app.post("/suggest-resolution", response_model=SuggestResolutionOut)
def suggest(
    ticket_id: int,
    approve_high_risk: bool = False,
    session: Session = Depends(db.get_session),
    current_user: dict = Depends(auth.get_current_user),
):
    row = session.get(db.Ticket, ticket_id)
    if row is None:
        REQUESTS_TOTAL.labels(endpoint="/suggest-resolution", status="404").inc()
        raise HTTPException(404, f"Ticket {ticket_id} not found. Call /predict first.")

    if current_user["role"] not in auth.PRIVILEGED_ANALYST_ROLES and row.submitted_by != current_user["username"]:
        REQUESTS_TOTAL.labels(endpoint="/suggest-resolution", status="403").inc()
        raise HTTPException(403, "You can only access your own tickets.")

    if approve_high_risk and current_user["role"] not in auth.PRIVILEGED_ANALYST_ROLES:
        REQUESTS_TOTAL.labels(endpoint="/suggest-resolution", status="403").inc()
        raise HTTPException(403, "Only an Analyst or Admin can approve high-risk tickets for RAG generation.")

    risk_info = {
        "risk_level": row.risk_level or "low",
        "flags": json.loads(row.security_flags or "[]"),
        "explanation": row.risk_explanation or "",
    }
    is_already_approved = row.review_status in ("analyst_approved", "approved", "edited")
    policy = evaluate_ticket_policy(
        risk_info,
        actor_role=current_user["role"],
        analyst_approved=approve_high_risk or is_already_approved,
    )

    if not policy["allow_rag"]:
        db.append_audit_log(
            session=session,
            ticket_id=ticket_id,
            actor_username=current_user["username"],
            actor_role=current_user["role"],
            action="rag_blocked",
            details={"risk_level": row.risk_level, "flags": risk_info["flags"]},
        )
        REQUESTS_TOTAL.labels(endpoint="/suggest-resolution", status="200").inc()
        return SuggestResolutionOut(
            ticket_id=ticket_id,
            suggestion=policy["warning_banner"],
            backend="security_gate",
            retrieved_count=0,
            gated=True,
            review_status=row.review_status or "pending_analyst",
            risk_level=row.risk_level or "high",
            advisory_only=True,
        )

    if approve_high_risk and row.risk_level == "high":
        row.review_status = "analyst_approved"
        db.append_audit_log(
            session=session,
            ticket_id=ticket_id,
            actor_username=current_user["username"],
            actor_role=current_user["role"],
            action="analyst_approved_rag",
            details={"risk_level": row.risk_level},
        )

    t0 = time.perf_counter()
    text = f"{row.subject or ''} {row.description}".strip()
    cfg = load_config()
    result = suggest_resolution(
        text,
        category=row.predicted_category or "General Inquiry",
        priority=row.predicted_priority or "medium",
        cfg=cfg,
    )
    RAG_LATENCY.observe(time.perf_counter() - t0)

    row.suggested_resolution = result["suggestion"]
    row.rag_backend = result["backend"]
    session.commit()

    db.append_audit_log(
        session=session,
        ticket_id=ticket_id,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="rag_generated",
        details={"backend": result["backend"], "retrieved_count": len(result["retrieved"])},
    )

    REQUESTS_TOTAL.labels(endpoint="/suggest-resolution", status="200").inc()
    return SuggestResolutionOut(
        ticket_id=ticket_id,
        suggestion=result["suggestion"],
        backend=result["backend"],
        retrieved_count=len(result["retrieved"]),
        gated=False,
        review_status=row.review_status or "auto",
        risk_level=row.risk_level or "low",
        advisory_only=True,
    )


@app.post("/feedback", response_model=FeedbackOut)
def feedback(
    fb: FeedbackIn,
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_analyst),
):
    ticket = session.get(db.Ticket, fb.ticket_id)
    if ticket is None:
        raise HTTPException(404, f"Ticket {fb.ticket_id} not found")

    row = db.Feedback(
        ticket_id=fb.ticket_id,
        reviewer_username=analyst["username"],
        agent_accepted=fb.agent_accepted,
        corrected_category=fb.corrected_category,
        corrected_priority=fb.corrected_priority,
        corrected_resolution=fb.corrected_resolution,
        notes=fb.notes,
    )
    session.add(row)

    status_map = {"yes": "approved", "no": "rejected", "edited": "edited"}
    ticket.review_status = status_map[fb.agent_accepted]
    session.commit()
    session.refresh(row)

    FEEDBACK_TOTAL.labels(decision=fb.agent_accepted).inc()
    db.append_audit_log(
        session=session,
        ticket_id=fb.ticket_id,
        actor_username=analyst["username"],
        actor_role=analyst["role"],
        action=f"analyst_{ticket.review_status}",
        details={
            "decision": fb.agent_accepted,
            "corrected_category": fb.corrected_category,
            "corrected_priority": fb.corrected_priority,
            "has_corrected_resolution": bool(fb.corrected_resolution),
            "notes": fb.notes,
        },
    )
    REQUESTS_TOTAL.labels(endpoint="/feedback", status="200").inc()
    return FeedbackOut(
        id=row.id,
        ticket_id=row.ticket_id,
        agent_accepted=row.agent_accepted,
        review_status=ticket.review_status,
        reviewer_username=analyst["username"],
    )


@app.get("/my-tickets", response_model=List[TicketSummary])
def list_my_tickets(
    limit: int = 20,
    session: Session = Depends(db.get_session),
    current_user: dict = Depends(auth.get_current_user),
):
    return (
        session.query(db.Ticket)
        .filter(db.Ticket.submitted_by == current_user["username"])
        .order_by(db.Ticket.id.desc())
        .limit(limit)
        .all()
    )


@app.get("/tickets", response_model=List[TicketSummary])
def list_tickets(
    limit: int = 50,
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_auditor_or_analyst),
):
    return session.query(db.Ticket).order_by(db.Ticket.id.desc()).limit(limit).all()


@app.get("/tickets/{ticket_id}", response_model=TicketSummary)
def get_ticket(
    ticket_id: int,
    session: Session = Depends(db.get_session),
    current_user: dict = Depends(auth.get_current_user),
):
    row = session.get(db.Ticket, ticket_id)
    if row is None:
        raise HTTPException(404, f"Ticket {ticket_id} not found")
    if current_user["role"] not in auth.AUDIT_READ_ROLES and row.submitted_by != current_user["username"]:
        raise HTTPException(403, "Privileged role or ticket ownership required.")
    return row


@app.get("/stats", response_model=StatsOut)
def stats(
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_auditor_or_analyst),
):
    total = session.query(func.count(db.Ticket.id)).scalar() or 0
    by_category = dict(
        session.query(db.Ticket.predicted_category, func.count(db.Ticket.id))
        .filter(db.Ticket.predicted_category.isnot(None))
        .group_by(db.Ticket.predicted_category)
        .all()
    )
    by_priority = dict(
        session.query(db.Ticket.predicted_priority, func.count(db.Ticket.id))
        .filter(db.Ticket.predicted_priority.isnot(None))
        .group_by(db.Ticket.predicted_priority)
        .all()
    )
    by_risk_level = dict(
        session.query(db.Ticket.risk_level, func.count(db.Ticket.id))
        .filter(db.Ticket.risk_level.isnot(None))
        .group_by(db.Ticket.risk_level)
        .all()
    )
    pending_count = (
        session.query(func.count(db.Ticket.id))
        .filter(db.Ticket.review_status == "pending_analyst")
        .scalar()
        or 0
    )
    total_fb = session.query(func.count(db.Feedback.id)).scalar() or 0
    accepted_fb = (
        session.query(func.count(db.Feedback.id))
        .filter(db.Feedback.agent_accepted == "yes")
        .scalar()
        or 0
    )
    accept_rate = (accepted_fb / total_fb) if total_fb else None

    return StatsOut(
        total_tickets=total,
        by_category=by_category,
        by_priority=by_priority,
        by_risk_level=by_risk_level,
        pending_analyst_count=pending_count,
        feedback_accept_rate=accept_rate,
        total_feedback=total_fb,
    )


@app.get("/audit-logs", response_model=List[AuditLogOut])
def get_audit_logs(
    limit: int = 100,
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_auditor_or_analyst),
):
    return session.query(db.AuditLog).order_by(db.AuditLog.id.desc()).limit(limit).all()


@app.get("/audit-logs/verify", response_model=AuditVerifyOut)
def verify_audit(
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_auditor_or_analyst),
):
    return db.verify_audit_chain(session)


def _read_json_if_exists(path: Path) -> Optional[dict]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@app.get("/monitoring/status")
def monitoring_status(analyst: dict = Depends(auth.require_auditor_or_analyst)):
    sec_raw = _read_json_if_exists(METRICS_DIR / "security_metrics.json") or {}
    triggers_path = MONITORING_DIR / "retrain_triggers.jsonl"
    recent_triggers = []
    if triggers_path.exists():
        for line in triggers_path.read_text(encoding="utf-8").splitlines()[-5:]:
            if line.strip():
                try:
                    recent_triggers.append(json.loads(line))
                except Exception:
                    pass
    return {
        "latency": _read_json_if_exists(METRICS_DIR / "latency_metrics.json"),
        "rag": _read_json_if_exists(METRICS_DIR / "rag_metrics.json"),
        "security": {
            "f1_macro": sec_raw.get("macro_f1"),
            "f1_binary": sec_raw.get("f1"),
            "precision": sec_raw.get("precision"),
            "recall": sec_raw.get("recall"),
            "false_positive_rate": sec_raw.get("false_positive_rate_benign"),
        },
        "drift_status": _read_json_if_exists(MONITORING_DIR / "drift_status.json"),
        "retrain_triggers": list(reversed(recent_triggers)),
    }


@app.post("/monitoring/trigger-retrain")
def manual_retrain_trigger(
    reason: str = "Manual analyst retraining hook trigger",
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_analyst),
):
    from ..monitoring.retrain_hook import trigger_retraining

    return trigger_retraining(
        session=session,
        reason=reason,
        actor_username=analyst["username"],
        actor_role=analyst["role"],
    )


@app.post("/monitoring/run-drift")
def trigger_drift_check(
    session: Session = Depends(db.get_session),
    analyst: dict = Depends(auth.require_analyst),
):
    from ..monitoring.drift_monitor import run_drift_check

    result = run_drift_check(session=session)
    if result.get("retraining_alert"):
        db.append_audit_log(
            session=session,
            ticket_id=None,
            actor_username=analyst["username"],
            actor_role=analyst["role"],
            action="drift_retraining_alert",
            details=result,
        )
    return result


@app.get("/monitoring/evidently-report")
def get_evidently_report(token: Optional[str] = Query(default=None)):
    # Allow browser tab open when report already generated, or verify token if passed
    if token:
        user = auth.decode_access_token(token)
        if user.get("role") not in auth.AUDIT_READ_ROLES:
            raise HTTPException(403, "Auditor, Analyst, or Admin role required")
    report_path = MONITORING_DIR / "evidently_drift_report.html"
    if not report_path.exists():
        raise HTTPException(404, "Evidently drift report has not been generated yet. Run drift check first.")
    return FileResponse(str(report_path), media_type="text/html")


STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

"""Active retraining trigger / pipeline hook driven by drift or analyst overrides."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from sqlalchemy.orm import Session

from ..api import db

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MONITORING_DIR = PROJECT_ROOT / "reports" / "monitoring"


def export_feedback_batch(session: Session) -> dict[str, Any]:
    """Export analyst-reviewed/edited tickets into a JSONL active-learning batch."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "feedback_retrain_batch.jsonl"

    feedbacks = session.query(db.Feedback).order_by(db.Feedback.id.asc()).all()
    rows = []
    for fb in feedbacks:
        ticket = session.get(db.Ticket, fb.ticket_id)
        if ticket is None:
            continue
        rows.append(
            {
                "ticket_id": ticket.id,
                "subject": ticket.subject or "",
                "description": ticket.description,
                "predicted_category": ticket.predicted_category,
                "predicted_priority": ticket.predicted_priority,
                "agent_accepted": fb.agent_accepted,
                "target_category": fb.corrected_category or ticket.predicted_category,
                "target_priority": fb.corrected_priority or ticket.predicted_priority,
                "corrected_resolution": fb.corrected_resolution,
                "notes": fb.notes,
                "reviewer": fb.reviewer_username,
            }
        )

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    return {"batch_path": str(out_path), "exported_records": len(rows)}


def trigger_retraining(
    session: Session,
    reason: str,
    actor_username: str = "system",
    actor_role: str = "system",
    dispatch_github: bool = True,
) -> Dict[str, Any]:
    """Materialize active-learning feedback and invoke the retraining pipeline hook.

    If `GITHUB_RETRAIN_TOKEN` and `GITHUB_REPOSITORY` are set, dispatches the
    GitHub Actions `retrain.yml` / `ci.yml` workflow via `workflow_dispatch`;
    otherwise logs a ready-to-run `dvc repro baseline distilbert` hook event.
    """
    batch_info = export_feedback_batch(session)
    hook_mode = "local_dvc_hook"
    remote_dispatched = False
    remote_status: Optional[int] = None

    gh_token = os.environ.get("GITHUB_RETRAIN_TOKEN", "").strip()
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    gh_workflow = os.environ.get("GITHUB_RETRAIN_WORKFLOW", "ci.yml").strip()

    if dispatch_github and gh_token and gh_repo:
        url = f"https://api.github.com/repos/{gh_repo}/actions/workflows/{gh_workflow}/dispatches"
        try:
            resp = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {gh_token}",
                    "Accept": "application/vnd.github+json",
                },
                json={"ref": os.environ.get("GITHUB_REF_NAME", "main")},
                timeout=10.0,
            )
            remote_status = resp.status_code
            remote_dispatched = resp.status_code in (200, 201, 204)
            hook_mode = "github_workflow_dispatch"
        except Exception:
            hook_mode = "local_dvc_hook_fallback"

    event = {
        "triggered_at": datetime.now(timezone.utc).isoformat(),
        "actor": actor_username,
        "reason": reason,
        "hook_mode": hook_mode,
        "command": "dvc repro baseline distilbert",
        "remote_dispatched": remote_dispatched,
        "remote_status": remote_status,
        **batch_info,
    }

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    log_path = MONITORING_DIR / "retrain_triggers.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")

    db.append_audit_log(
        session=session,
        ticket_id=None,
        actor_username=actor_username,
        actor_role=actor_role,
        action="retraining_triggered",
        details=event,
    )
    return event

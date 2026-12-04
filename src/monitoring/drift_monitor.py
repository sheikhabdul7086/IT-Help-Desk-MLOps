"""Evidently AI data drift, OOV anomaly, prediction shift, and active-learning monitor.

Compares production tickets persisted in the helpdesk DB against the training
reference slice (`data/processed/tickets_train.parquet`), generates an HTML
Evidently report (`reports/monitoring/evidently_drift_report.html`), writes
`reports/monitoring/drift_status.json`, and raises a retraining alert when
drift, OOV rate, or human override thresholds are breached.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Set

import pandas as pd
from sqlalchemy.orm import Session

from ..api import db

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MONITORING_DIR = PROJECT_ROOT / "reports" / "monitoring"

WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
MASK_PLACEHOLDERS = {
    "email",
    "phone",
    "url",
    "name",
    "redacted_token",
    "redacted_secret",
    "redacted_credential_uri",
    "empty_after_sanitization",
}


def _tokenize_words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall((text or "").lower()) if w not in MASK_PLACEHOLDERS]


def _build_reference_frame(max_rows: int = 500) -> tuple[pd.DataFrame, Set[str]]:
    train_path = PROCESSED_DIR / "tickets_train.parquet"
    if not train_path.exists():
        # Fallback synthetic reference frame if DVC data isn't present (e.g. lightweight CI)
        ref = pd.DataFrame(
            {
                "word_count": [18, 25, 14, 30, 22, 16, 28, 20, 24, 19],
                "char_count": [110, 150, 88, 190, 132, 95, 170, 120, 144, 115],
                "oov_rate": [0.0] * 10,
                "category": ["IT Support", "Technical Support"] * 5,
                "priority": ["medium", "high", "low", "medium", "high"] * 2,
            }
        )
        vocab = {"vpn", "network", "password", "printer", "server", "laptop", "error", "email", "login", "slow"}
        return ref, vocab

    full_df = pd.read_parquet(train_path)
    full_texts = (full_df["ticket_subject"].fillna("") + " " + full_df["description"].fillna("")).str.strip()
    vocab: Set[str] = set()
    for t in full_texts:
        vocab.update(_tokenize_words(t))

    df = full_df.sample(n=min(max_rows, len(full_df)), random_state=42).copy()
    texts = (df["ticket_subject"].fillna("") + " " + df["description"].fillna("")).str.strip()
    word_counts, char_counts = [], []
    for t in texts:
        tokens = _tokenize_words(t)
        word_counts.append(len(tokens))
        char_counts.append(len(t))

    ref = pd.DataFrame(
        {
            "word_count": word_counts,
            "char_count": char_counts,
            "oov_rate": [0.02] * len(df),
            "category": df["category"].astype(str).tolist(),
            "priority": df["priority"].astype(str).tolist(),
        }
    )
    return ref, vocab


def _build_current_frame(session: Session, ref_vocab: Set[str]) -> tuple[pd.DataFrame, dict]:
    tickets = session.query(db.Ticket).order_by(db.Ticket.id.desc()).limit(500).all()
    feedbacks = session.query(db.Feedback).all()

    total_fb = len(feedbacks)
    overrides = sum(1 for f in feedbacks if f.agent_accepted in ("no", "edited"))
    override_rate = round(overrides / total_fb, 4) if total_fb else 0.0

    rows = []
    for t in tickets:
        text = f"{t.subject or ''} {t.description or ''}".strip()
        tokens = _tokenize_words(text)
        oov = sum(1 for tok in tokens if tok not in ref_vocab) / len(tokens) if tokens else 0.0
        rows.append(
            {
                "word_count": len(tokens),
                "char_count": len(text),
                "oov_rate": round(float(oov), 4),
                "category": str(t.predicted_category or "General Inquiry"),
                "priority": str(t.predicted_priority or "medium"),
            }
        )

    fb_stats = {
        "total_feedback": total_fb,
        "override_count": overrides,
        "feedback_override_rate": override_rate,
    }
    return pd.DataFrame(rows), fb_stats


def _run_evidently_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame, html_path: Path) -> dict:
    """Run Evidently DataDriftPreset across Evidently 0.4–0.7 APIs cleanly."""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    drifted_count = 0
    drift_share = 0.0
    engine_used = "evidently"

    # Try Evidently 0.7+ / legacy or 0.4–0.6 APIs
    try:
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset

            report = Report([DataDriftPreset()])
            snapshot = report.run(reference_data=ref_df, current_data=cur_df)
            snapshot.save_html(str(html_path))
            res_dict = snapshot.dict()
        except (ImportError, AttributeError):
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_df, current_data=cur_df)
            report.save_html(str(html_path))
            res_dict = report.as_dict()

        # Extract drifted count defensively across Evidently JSON schemas
        metrics_list = res_dict.get("metrics", [])
        for m in metrics_list:
            val = m.get("value") if isinstance(m.get("value"), dict) else m.get("result", {})
            if isinstance(val, dict):
                if "number_of_drifted_columns" in val:
                    drifted_count = int(val["number_of_drifted_columns"])
                    drift_share = float(val.get("share_of_drifted_columns", 0.0))
                    break
                if "count" in val and "share" in val:
                    drifted_count = int(val["count"])
                    drift_share = float(val["share"])
                    break
        return {
            "engine": engine_used,
            "drifted_columns_count": drifted_count,
            "drift_share": round(drift_share, 4),
        }
    except Exception as exc:
        # Deterministic fallback summary + HTML if Evidently encounters small-N edge cases
        mean_diff = abs(float(cur_df["word_count"].mean()) - float(ref_df["word_count"].mean()))
        drifted = int(mean_diff > 15.0) + int(float(cur_df["oov_rate"].mean()) > 0.35)
        share = round(drifted / max(1, len(ref_df.columns)), 4)
        html_path.write_text(
            f"<html><body><h1>Helpdesk Drift Report (Fallback Summary)</h1>"
            f"<p>Evidently fallback reason: {exc}</p>"
            f"<p>Reference rows: {len(ref_df)}, Current rows: {len(cur_df)}, "
            f"Mean OOV rate: {cur_df['oov_rate'].mean():.4f}</p></body></html>",
            encoding="utf-8",
        )
        return {
            "engine": "statistical_fallback",
            "drifted_columns_count": drifted,
            "drift_share": share,
        }


def run_drift_check(session: Optional[Session] = None, auto_trigger: bool = True) -> Dict[str, Any]:
    from .retrain_hook import trigger_retraining

    own_session = session is None
    if own_session:
        db.init_db()
        session = db.SessionLocal()

    try:
        ref_df, ref_vocab = _build_reference_frame()
        cur_df, fb_stats = _build_current_frame(session, ref_vocab)

        used_fallback_val = False
        if len(cur_df) < 3:
            # Pad with small validation sample or repeat current rows so Evidently statistical tests run cleanly
            val_path = PROCESSED_DIR / "tickets_val.parquet"
            if len(cur_df) == 0 and val_path.exists():
                vdf = pd.read_parquet(val_path).head(25)
                texts = (vdf["ticket_subject"].fillna("") + " " + vdf["description"].fillna("")).str.strip()
                cur_df = pd.DataFrame(
                    {
                        "word_count": [len(_tokenize_words(t)) for t in texts],
                        "char_count": [len(t) for t in texts],
                        "oov_rate": [
                            round(
                                sum(1 for tok in _tokenize_words(t) if tok not in ref_vocab)
                                / max(1, len(_tokenize_words(t))),
                                4,
                            )
                            for t in texts
                        ],
                        "category": vdf["category"].astype(str).tolist(),
                        "priority": vdf["priority"].astype(str).tolist(),
                    }
                )
                used_fallback_val = True
            elif len(cur_df) > 0:
                cur_df = pd.concat([cur_df] * 3, ignore_index=True)

        MONITORING_DIR.mkdir(parents=True, exist_ok=True)
        html_path = MONITORING_DIR / "evidently_drift_report.html"
        ev_res = _run_evidently_report(ref_df, cur_df, html_path)

        mean_oov = round(float(cur_df["oov_rate"].mean()), 4) if len(cur_df) else 0.0
        override_rate = fb_stats["feedback_override_rate"]

        reasons = []
        if ev_res["drift_share"] >= 0.40:
            reasons.append(f"feature/prediction drift share {ev_res['drift_share']:.2f} >= 0.40")
        if mean_oov >= 0.35:
            reasons.append(f"OOV anomaly rate {mean_oov:.2f} >= 0.35")
        if fb_stats["total_feedback"] >= 5 and override_rate >= 0.30:
            reasons.append(f"agent override/reject rate {override_rate:.2f} >= 0.30")

        retraining_alert = bool(reasons)
        status = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "reference_rows": len(ref_df),
            "current_rows": len(cur_df),
            "used_validation_baseline": used_fallback_val,
            "engine": ev_res["engine"],
            "drifted_columns_count": ev_res["drifted_columns_count"],
            "drift_share": ev_res["drift_share"],
            "mean_oov_rate": mean_oov,
            "total_feedback": fb_stats["total_feedback"],
            "feedback_override_rate": override_rate,
            "retraining_alert": retraining_alert,
            "alert_reason": "; ".join(reasons) if reasons else "All drift and feedback metrics within thresholds.",
            "report_html": str(html_path),
        }
        if retraining_alert and auto_trigger:
            status["retrain_hook"] = trigger_retraining(
                session=session,
                reason=status["alert_reason"],
                actor_username="drift_monitor",
                actor_role="system",
            )
        (MONITORING_DIR / "drift_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    finally:
        if own_session:
            session.close()


if __name__ == "__main__":
    out = run_drift_check()
    print(json.dumps(out, indent=2))

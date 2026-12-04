"""Tests for Phase G: Evidently AI drift monitor and active retraining hook."""
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api import db
from src.monitoring.drift_monitor import run_drift_check


def test_drift_monitor_generates_report_and_triggers_alert(tmp_path, monkeypatch):
    test_db = tmp_path / "drift_test.db"
    test_engine = create_engine(f"sqlite:///{test_db}")
    TestingSession = sessionmaker(bind=test_engine)
    db.Base.metadata.create_all(test_engine)

    mon_dir = tmp_path / "monitoring"
    proc_dir = tmp_path / "processed"
    monkeypatch.setattr("src.monitoring.drift_monitor.MONITORING_DIR", mon_dir)
    monkeypatch.setattr("src.monitoring.retrain_hook.MONITORING_DIR", mon_dir)
    monkeypatch.setattr("src.monitoring.retrain_hook.PROCESSED_DIR", proc_dir)

    with TestingSession() as session:
        for i in range(6):
            t = db.Ticket(
                subject=f"Zqxwvkj anomaly {i}",
                description="qweasdzxc_unknown_token_alpha xyzzy_plugh_oov_term_beta " * 3,
                predicted_category="IT Support",
                predicted_priority="high",
                risk_level="low",
            )
            session.add(t)
            session.flush()
            session.add(
                db.Feedback(
                    ticket_id=t.id,
                    reviewer_username="analyst",
                    agent_accepted="edited" if i % 2 == 0 else "no",
                )
            )
        session.commit()

        result = run_drift_check(session=session)
        audit_actions = {row.action for row in session.query(db.AuditLog).all()}

    assert Path(result["report_html"]).exists()
    assert (mon_dir / "drift_status.json").exists()
    assert (mon_dir / "retrain_triggers.jsonl").exists()
    assert (proc_dir / "feedback_retrain_batch.jsonl").exists()
    assert result["mean_oov_rate"] >= 0.35
    assert result["feedback_override_rate"] == 1.0
    assert result["retraining_alert"] is True
    assert result["retrain_hook"]["exported_records"] == 6
    assert "retraining_triggered" in audit_actions

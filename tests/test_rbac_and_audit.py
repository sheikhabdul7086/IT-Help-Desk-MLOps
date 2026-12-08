"""Tests for Phase D: RBAC authentication and hash-chained audit trail."""
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api import auth, db


def test_auth_login_and_rbac():
    user = auth.authenticate_user("user", "user123")
    alice = auth.authenticate_user("alice", "alice123")
    bob = auth.authenticate_user("bob", "bob123")
    charlie = auth.authenticate_user("charlie", "charlie123")
    auditor = auth.authenticate_user("auditor", "auditor123")
    analyst = auth.authenticate_user("analyst", "analyst123")
    admin = auth.authenticate_user("admin", "admin123")

    assert user is not None and user["role"] == "user"
    assert alice is not None and alice["role"] == "user"
    assert bob is not None and bob["role"] == "user"
    assert charlie is not None and charlie["role"] == "user"
    assert auditor is not None and auditor["role"] == "auditor"
    assert analyst is not None and analyst["role"] == "analyst"
    assert admin is not None and admin["role"] == "admin"
    assert auth.authenticate_user("analyst", "wrong-pass") is None

    user_token = auth.create_access_token(user)
    auditor_token = auth.create_access_token(auditor)
    analyst_token = auth.create_access_token(analyst)
    admin_token = auth.create_access_token(admin)

    decoded_user = auth.decode_access_token(user_token)
    assert decoded_user["role"] == "user"

    # Tampered token rejected
    with pytest.raises(HTTPException) as exc:
        auth.decode_access_token(user_token + "tamper")
    assert exc.value.status_code == 401

    # User blocked from both auditor read-only and analyst write dependencies
    with pytest.raises(HTTPException) as exc_rbac:
        auth.require_analyst(decoded_user)
    assert exc_rbac.value.status_code == 403
    with pytest.raises(HTTPException) as exc_aud_user:
        auth.require_auditor_or_analyst(decoded_user)
    assert exc_aud_user.value.status_code == 403

    # Auditor allowed read-only audit, blocked from analyst write actions
    decoded_auditor = auth.decode_access_token(auditor_token)
    assert auth.require_auditor_or_analyst(decoded_auditor)["role"] == "auditor"
    with pytest.raises(HTTPException) as exc_aud_write:
        auth.require_analyst(decoded_auditor)
    assert exc_aud_write.value.status_code == 403

    # Analyst & Admin allowed
    decoded_analyst = auth.decode_access_token(analyst_token)
    decoded_admin = auth.decode_access_token(admin_token)
    assert auth.require_analyst(decoded_analyst)["role"] == "analyst"
    assert auth.require_analyst(decoded_admin)["role"] == "admin"


def test_audit_hash_chain_and_tamper_detection(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'audit_test.db'}")
    db.Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    with Session() as session:
        db.append_audit_log(session, 1, "user", "user", "ticket_submitted", {"risk_level": "low"})
        db.append_audit_log(session, 1, "analyst", "analyst", "analyst_approved", {"decision": "yes"})
        res_ok = db.verify_audit_chain(session)
        assert res_ok["valid"] is True
        assert res_ok["total_entries"] == 2

        # Tamper directly with first audit row
        row1 = session.query(db.AuditLog).filter(db.AuditLog.id == 1).one()
        row1.action = "tampered_action"
        session.commit()

        res_bad = db.verify_audit_chain(session)
        assert res_bad["valid"] is False
        assert res_bad["broken_at_id"] == 1

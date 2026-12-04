"""Tests for Phase D: RBAC authentication and hash-chained audit trail."""
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api import auth, db


def test_auth_login_and_rbac():
    user = auth.authenticate_user("user", "user123")
    analyst = auth.authenticate_user("analyst", "analyst123")
    assert user is not None and user["role"] == "user"
    assert analyst is not None and analyst["role"] == "analyst"
    assert auth.authenticate_user("analyst", "wrong-pass") is None

    user_token = auth.create_access_token(user)
    analyst_token = auth.create_access_token(analyst)

    decoded_user = auth.decode_access_token(user_token)
    assert decoded_user["role"] == "user"

    # Tampered token rejected
    with pytest.raises(HTTPException) as exc:
        auth.decode_access_token(user_token + "tamper")
    assert exc.value.status_code == 401

    # User blocked from analyst-only dependency
    with pytest.raises(HTTPException) as exc_rbac:
        auth.require_analyst(decoded_user)
    assert exc_rbac.value.status_code == 403

    # Analyst allowed
    decoded_analyst = auth.decode_access_token(analyst_token)
    assert auth.require_analyst(decoded_analyst)["role"] == "analyst"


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

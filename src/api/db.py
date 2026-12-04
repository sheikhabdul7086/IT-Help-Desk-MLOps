"""Persistence layer with security risk metadata and hash-chained audit logs.

Uses SQLite locally by default (`data/helpdesk.db`) and switches cleanly to
PostgreSQL when DATABASE_URL=postgresql://... is provided.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "helpdesk.db"
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

GENESIS_HASH = "0" * 64


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    subject = Column(String(500))
    description = Column(Text, nullable=False)
    submitted_by = Column(String(100), default="user")
    predicted_category = Column(String(100))
    predicted_priority = Column(String(50))
    category_confidence = Column(Float)
    priority_confidence = Column(Float)
    model_used_json = Column(Text)
    suggested_resolution = Column(Text)
    rag_backend = Column(String(50))
    risk_level = Column(String(20), default="low")
    risk_score = Column(Float, default=0.0)
    security_flags = Column(Text, default="[]")
    risk_explanation = Column(Text, default="")
    review_status = Column(String(30), default="auto")
    redactions_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Feedback(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticket_id = Column(Integer, nullable=False)
    reviewer_username = Column(String(100), default="analyst")
    agent_accepted = Column(String(10))  # "yes" / "no" / "edited"
    corrected_category = Column(String(100))
    corrected_priority = Column(String(50))
    corrected_resolution = Column(Text)
    notes = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticket_id = Column(Integer, nullable=True)
    actor_username = Column(String(100), nullable=False)
    actor_role = Column(String(30), nullable=False)
    action = Column(String(80), nullable=False)
    details_json = Column(Text, nullable=False, default="{}")
    created_at_iso = Column(String(64), nullable=False)
    prev_hash = Column(String(64), nullable=False)
    entry_hash = Column(String(64), nullable=False)


def _compute_audit_hash(
    prev_hash: str,
    ticket_id: Optional[int],
    actor_username: str,
    actor_role: str,
    action: str,
    details_json: str,
    created_at_iso: str,
) -> str:
    payload = "|".join(
        [
            prev_hash,
            "" if ticket_id is None else str(ticket_id),
            actor_username,
            actor_role,
            action,
            details_json,
            created_at_iso,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def append_audit_log(
    session: Session,
    ticket_id: Optional[int],
    actor_username: str,
    actor_role: str,
    action: str,
    details: Optional[dict[str, Any]] = None,
) -> AuditLog:
    last_entry = session.query(AuditLog).order_by(AuditLog.id.desc()).first()
    prev_hash = last_entry.entry_hash if last_entry else GENESIS_HASH
    created_at_iso = datetime.now(timezone.utc).isoformat()
    details_json = json.dumps(details or {}, sort_keys=True)
    entry_hash = _compute_audit_hash(
        prev_hash, ticket_id, actor_username, actor_role, action, details_json, created_at_iso
    )
    row = AuditLog(
        ticket_id=ticket_id,
        actor_username=actor_username,
        actor_role=actor_role,
        action=action,
        details_json=details_json,
        created_at_iso=created_at_iso,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def verify_audit_chain(session: Session) -> dict[str, Any]:
    rows = session.query(AuditLog).order_by(AuditLog.id.asc()).all()
    expected_prev = GENESIS_HASH
    for row in rows:
        if row.prev_hash != expected_prev:
            return {
                "valid": False,
                "total_entries": len(rows),
                "broken_at_id": row.id,
                "message": f"Chain break at audit entry #{row.id}: prev_hash mismatch.",
            }
        recomputed = _compute_audit_hash(
            row.prev_hash,
            row.ticket_id,
            row.actor_username,
            row.actor_role,
            row.action,
            row.details_json,
            row.created_at_iso,
        )
        if row.entry_hash != recomputed:
            return {
                "valid": False,
                "total_entries": len(rows),
                "broken_at_id": row.id,
                "message": f"Tampering detected at audit entry #{row.id}: hash mismatch.",
            }
        expected_prev = row.entry_hash

    return {
        "valid": True,
        "total_entries": len(rows),
        "broken_at_id": None,
        "message": f"All {len(rows)} audit log entries verified intact.",
    }


def _ensure_missing_columns() -> None:
    """Add new columns to pre-existing SQLite/Postgres tables without losing rows."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    migrations = {
        "tickets": {
            "submitted_by": "VARCHAR(100) DEFAULT 'user'",
            "model_used_json": "TEXT",
            "risk_level": "VARCHAR(20) DEFAULT 'low'",
            "risk_score": "FLOAT DEFAULT 0.0",
            "security_flags": "TEXT DEFAULT '[]'",
            "risk_explanation": "TEXT DEFAULT ''",
            "review_status": "VARCHAR(30) DEFAULT 'auto'",
            "redactions_json": "TEXT DEFAULT '{}'",
        },
        "feedback": {
            "reviewer_username": "VARCHAR(100) DEFAULT 'analyst'",
        },
    }

    with engine.begin() as conn:
        for table_name, cols in migrations.items():
            if table_name not in existing_tables:
                continue
            current = {c["name"] for c in inspector.get_columns(table_name)}
            for col_name, col_ddl in cols.items():
                if col_name not in current:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"))


def init_db():
    if DATABASE_URL.startswith("sqlite"):
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    _ensure_missing_columns()


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

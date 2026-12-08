"""Role-based access control (RBAC) with HMAC-SHA256 signed bearer tokens.

Supports four roles matching the SecureGen Helpdesk RBAC model:
  - "user": complaining end-users (``user``, ``alice``, ``bob``, ``charlie``) who can
            submit tickets (/predict), request safe RAG playbooks (/suggest-resolution)
            for low/medium-risk tickets, and view only tickets they submitted.
  - "auditor": read-only governance oversight across /tickets, /stats, /audit-logs,
               /audit-logs/verify, and /monitoring/status; blocked from mutating state.
  - "analyst": full review access to high-risk ticket approval, feedback/overrides,
               all tickets, aggregate stats, audit logs, and drift triggers.
  - "admin": platform/MLOps administrator with full analyst + retraining privileges.
"""
import base64
import hashlib
import hmac
import json
import os
import time
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

AUTH_SECRET_KEY = os.environ.get("AUTH_SECRET_KEY", "securegen-helpdesk-local-dev-secret-change-in-prod")
TOKEN_TTL_SECONDS = int(os.environ.get("AUTH_TOKEN_TTL_SECONDS", "86400"))

# Demo user directory for classroom/local prototype (passwords hashed with SHA-256 + salt)
_SALT = "securegen_salt_2026"


def _hash_pw(password: str) -> str:
    return hashlib.sha256(f"{_SALT}:{password}".encode("utf-8")).hexdigest()


PRIVILEGED_ANALYST_ROLES = {"analyst", "admin"}
AUDIT_READ_ROLES = {"auditor", "analyst", "admin"}

DEMO_USERS = {
    "user": {
        "username": "user",
        "password_hash": _hash_pw(os.environ.get("DEMO_USER_PASSWORD", "user123")),
        "role": "user",
        "display_name": "Helpdesk User",
    },
    "alice": {
        "username": "alice",
        "password_hash": _hash_pw(os.environ.get("DEMO_ALICE_PASSWORD", "alice123")),
        "role": "user",
        "display_name": "Alice Chen (Finance)",
    },
    "bob": {
        "username": "bob",
        "password_hash": _hash_pw(os.environ.get("DEMO_BOB_PASSWORD", "bob123")),
        "role": "user",
        "display_name": "Bob Patel (Engineering)",
    },
    "charlie": {
        "username": "charlie",
        "password_hash": _hash_pw(os.environ.get("DEMO_CHARLIE_PASSWORD", "charlie123")),
        "role": "user",
        "display_name": "Charlie Khan (Sales Ops)",
    },
    "auditor": {
        "username": "auditor",
        "password_hash": _hash_pw(os.environ.get("DEMO_AUDITOR_PASSWORD", "auditor123")),
        "role": "auditor",
        "display_name": "Compliance Auditor",
    },
    "analyst": {
        "username": "analyst",
        "password_hash": _hash_pw(os.environ.get("DEMO_ANALYST_PASSWORD", "analyst123")),
        "role": "analyst",
        "display_name": "Security Analyst",
    },
    "admin": {
        "username": "admin",
        "password_hash": _hash_pw(os.environ.get("DEMO_ADMIN_PASSWORD", "admin123")),
        "role": "admin",
        "display_name": "Platform Admin",
    },
}

bearer_scheme = HTTPBearer(auto_error=False)


def authenticate_user(username: str, password: str) -> Optional[dict]:
    record = DEMO_USERS.get(username.strip().lower())
    if not record:
        return None
    if not hmac.compare_digest(record["password_hash"], _hash_pw(password)):
        return None
    return {
        "username": record["username"],
        "role": record["role"],
        "display_name": record["display_name"],
    }


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    padding = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + padding)


def create_access_token(user: dict, ttl_seconds: int = TOKEN_TTL_SECONDS) -> str:
    payload = {
        "sub": user["username"],
        "role": user["role"],
        "name": user.get("display_name", user["username"]),
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(AUTH_SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> dict:
    try:
        payload_b64, sig_b64 = token.split(".", 1)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed bearer token")

    expected_sig = hmac.new(
        AUTH_SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token encoding")

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token payload")

    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")

    return {
        "username": payload["sub"],
        "role": payload["role"],
        "display_name": payload.get("name", payload["sub"]),
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in via POST /auth/login.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_analyst(current_user: dict = Depends(get_current_user)) -> dict:
    if current_user.get("role") not in PRIVILEGED_ANALYST_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or Admin role required for this action.",
        )
    return current_user


def require_auditor_or_analyst(current_user: dict = Depends(get_current_user)) -> dict:
    if current_user.get("role") not in AUDIT_READ_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Auditor, Analyst, or Admin role required for this resource.",
        )
    return current_user

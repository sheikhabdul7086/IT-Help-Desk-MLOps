"""Security policy gating for IT helpdesk AI/RAG execution."""
from __future__ import annotations

from typing import Any, Dict


def evaluate_ticket_policy(
    risk_assessment: Dict[str, Any],
    actor_role: str = "user",
    analyst_approved: bool = False,
) -> Dict[str, Any]:
    """Enforce IS security guardrails before allowing RAG or automated triage.

    Args:
        risk_assessment: Output dictionary from ``assess_security_risk``.
        actor_role: Caller role (``"user"`` or ``"analyst"``).
        analyst_approved: Explicit analyst override approval for risky tickets.

    Returns:
        Policy decision dictionary including ``review_status``, ``allow_rag``,
        ``requires_analyst_review``, ``advisory_only``, and ``warning_banner``.
    """
    risk_level = str(risk_assessment.get("risk_level", "low")).strip().lower()
    role = str(actor_role or "user").strip().lower()
    is_approved_analyst = role in ("analyst", "admin") and bool(analyst_approved)
    flags = list(risk_assessment.get("flags", []))
    reason = str(risk_assessment.get("explanation", ""))

    if risk_level == "high":
        if is_approved_analyst:
            review_status = "analyst_approved"
            allow_rag = True
            requires_analyst_review = False
            warning_banner = (
                "High-risk ticket approved by analyst. AI output remains advisory only."
            )
        else:
            review_status = "pending_analyst"
            allow_rag = False
            requires_analyst_review = True
            warning_banner = (
                "Blocked: high-risk security signal detected. Analyst review and "
                "explicit approval are required before running AI/RAG resolution."
            )
    elif risk_level == "medium":
        if is_approved_analyst:
            review_status = "analyst_approved"
            requires_analyst_review = False
            warning_banner = (
                "Medium-risk ticket reviewed by analyst. Sensitive values were masked; "
                "AI output remains advisory only."
            )
        else:
            review_status = "advisory_warning"
            requires_analyst_review = True
            warning_banner = (
                "Warning: sensitive secrets were redacted or borderline risk signals were "
                "detected. Proceeding with masked input; AI output is advisory only."
            )
        allow_rag = True
    else:
        review_status = "auto"
        allow_rag = True
        requires_analyst_review = False
        warning_banner = None

    return {
        "risk_level": risk_level,
        "review_status": review_status,
        "allow_rag": allow_rag,
        "requires_analyst_review": requires_analyst_review,
        "advisory_only": True,
        "warning_banner": warning_banner,
        "flags": flags,
        "reason": reason,
    }

"""Prometheus instrumentation for FastAPI serving, inference latency, and security flags."""
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "helpdesk_requests_total",
    "Total HTTP requests by endpoint and status code",
    ["endpoint", "status"],
)

PREDICT_LATENCY = Histogram(
    "helpdesk_predict_latency_seconds",
    "Latency of ticket classification + security screening",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5),
)

RAG_LATENCY = Histogram(
    "helpdesk_rag_latency_seconds",
    "Latency of RAG retrieval and LLM playbook generation",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0),
)

PREDICTIONS_BY_CATEGORY = Counter(
    "helpdesk_predictions_by_category_total",
    "Predicted ticket categories",
    ["category"],
)

PREDICTIONS_BY_PRIORITY = Counter(
    "helpdesk_predictions_by_priority_total",
    "Predicted ticket priorities",
    ["priority"],
)

SECURITY_RISK_TOTAL = Counter(
    "helpdesk_security_risk_total",
    "Security risk assessments by risk level",
    ["risk_level"],
)

FEEDBACK_TOTAL = Counter(
    "helpdesk_feedback_total",
    "Human-in-the-loop feedback decisions",
    ["decision"],
)

PII_REDACTIONS_TOTAL = Counter(
    "helpdesk_pii_redactions_total",
    "Runtime PII and secret redactions by type",
    ["redaction_type"],
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST

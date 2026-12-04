from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class LoginIn(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    display_name: str


class TicketIn(BaseModel):
    subject: Optional[str] = Field(default="", description="Ticket subject line")
    description: str = Field(..., min_length=1, description="Full ticket body")


class PredictionOut(BaseModel):
    ticket_id: int
    category: str
    category_confidence: float
    priority: str
    priority_confidence: float
    model_used: dict
    risk_level: str
    risk_score: float
    security_flags: List[str]
    risk_explanation: str
    review_status: str
    masked_subject: str
    masked_description: str
    redactions: Dict[str, int]


class SuggestResolutionOut(BaseModel):
    ticket_id: int
    suggestion: str
    backend: str
    retrieved_count: int
    gated: bool = False
    review_status: str = "auto"
    risk_level: str = "low"
    advisory_only: bool = True


class FeedbackIn(BaseModel):
    ticket_id: int
    agent_accepted: str = Field(..., pattern="^(yes|no|edited)$")
    corrected_category: Optional[str] = None
    corrected_priority: Optional[str] = None
    corrected_resolution: Optional[str] = None
    notes: Optional[str] = None


class FeedbackOut(BaseModel):
    id: int
    ticket_id: int
    agent_accepted: str
    review_status: str
    reviewer_username: str


class TicketSummary(BaseModel):
    id: int
    subject: Optional[str]
    description: str
    submitted_by: Optional[str] = "user"
    predicted_category: Optional[str]
    predicted_priority: Optional[str]
    category_confidence: Optional[float]
    priority_confidence: Optional[float]
    suggested_resolution: Optional[str]
    rag_backend: Optional[str]
    risk_level: Optional[str] = "low"
    risk_score: Optional[float] = 0.0
    security_flags: Optional[str] = "[]"
    risk_explanation: Optional[str] = ""
    review_status: Optional[str] = "auto"
    redactions_json: Optional[str] = "{}"
    created_at: datetime

    class Config:
        from_attributes = True


class StatsOut(BaseModel):
    total_tickets: int
    by_category: Dict[str, int]
    by_priority: Dict[str, int]
    by_risk_level: Dict[str, int]
    pending_analyst_count: int
    feedback_accept_rate: Optional[float]
    total_feedback: int


class AuditLogOut(BaseModel):
    id: int
    ticket_id: Optional[int]
    actor_username: str
    actor_role: str
    action: str
    details_json: str
    created_at_iso: str
    prev_hash: str
    entry_hash: str

    class Config:
        from_attributes = True


class AuditVerifyOut(BaseModel):
    valid: bool
    total_entries: int
    broken_at_id: Optional[int]
    message: str

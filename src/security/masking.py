"""Runtime PII, credential, and secret masking for incoming IT helpdesk tickets."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List

SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s[^>]*)?>")
WHITESPACE_RE = re.compile(r"\s+")

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)

CREDENTIAL_URI_RE = re.compile(
    r"(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s]+:[^@\s]+@[^\s\"'<>]+",
    re.IGNORECASE,
)

TOKEN_RE = re.compile(
    r"(?:"
    r"sk-(?:proj-|ant-[A-Za-z0-9_-]+-|[A-Za-z0-9_-]+-)?[A-Za-z0-9_-]{12,}"
    r"|xai-[A-Za-z0-9_-]{12,}"
    r"|gh[pousr]_[A-Za-z0-9]{12,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|(?i:Bearer)\s+[A-Za-z0-9._~+/-]{11,}[A-Za-z0-9_~+/-=]"
    r")"
)

SECRET_ASSIGN_RE = re.compile(
    r"\b(?:password|passwd|pwd|secret|api_key|apikey|access_token|auth_token|token)"
    r"\s*[:=]\s*(?!\[REDACTED_)\S+",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-])?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{4}(?!\d)"
)
IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


@dataclass
class MaskResult:
    """Result of sanitizing and masking sensitive values in ticket text."""

    masked_text: str
    redactions: Dict[str, int] = field(default_factory=dict)
    has_sensitive_data: bool = False


def extract_urls(text: str) -> List[str]:
    """Extract unique HTTP(S) URLs from raw text in order of appearance."""
    if not isinstance(text, str) or not text:
        return []
    seen = set()
    urls: List[str] = []
    for match in URL_RE.findall(text):
        cleaned = match.rstrip(".,;:!?")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def _strip_html(text: str) -> str:
    text = SCRIPT_STYLE_RE.sub(" ", text)
    text = HTML_COMMENT_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    return text


def mask_sensitive_data(text: str, mask_urls: bool = False) -> MaskResult:
    """Strip HTML/scripts and redact secrets, credential URIs, and PII from text.

    Secrets and credential URIs are masked before general PII patterns so that
    embedded tokens or connection strings do not partially match email/phone rules.
    """
    if not isinstance(text, str) or not text.strip():
        return MaskResult(masked_text="", redactions={}, has_sensitive_data=False)

    redactions: Dict[str, int] = {}

    def _record(category: str, count: int) -> None:
        if count > 0:
            redactions[category] = redactions.get(category, 0) + count

    cleaned = _strip_html(text)

    # 1. Database/service URIs containing credentials
    cleaned, n_uri = CREDENTIAL_URI_RE.subn("[REDACTED_CREDENTIAL_URI]", cleaned)
    _record("credential_uri", n_uri)

    # 2. API keys and Bearer tokens
    cleaned, n_tok = TOKEN_RE.subn("[REDACTED_TOKEN]", cleaned)
    _record("token", n_tok)

    # 3. Explicit key/value password or secret assignments
    cleaned, n_sec = SECRET_ASSIGN_RE.subn("[REDACTED_SECRET]", cleaned)
    _record("secret", n_sec)

    # 4. Optionally mask URLs before email extraction so userinfo URLs don't look like emails
    if mask_urls:
        cleaned, n_url = URL_RE.subn("[URL]", cleaned)
        _record("url", n_url)

    # 5. Email addresses (skip matches that are inside an unmasked URL userinfo segment)
    def _replace_email(match: re.Match[str]) -> str:
        start = match.start()
        prefix = cleaned[max(0, start - 10):start].lower()
        if "://" in prefix:
            return match.group(0)
        _record("email", 1)
        return "[EMAIL]"

    cleaned = EMAIL_RE.sub(_replace_email, cleaned)

    # 6. Phone numbers (guard against IPv4-like patterns)
    def _replace_phone(match: re.Match[str]) -> str:
        val = match.group(0)
        start, end = match.start(), match.end()
        if start >= 2 and cleaned[start - 1] == "." and cleaned[start - 2].isdigit():
            return val
        if end + 1 < len(cleaned) and cleaned[end] == "." and cleaned[end + 1].isdigit():
            return val
        if IPV4_RE.fullmatch(val):
            return val
        _record("phone", 1)
        return "[PHONE]"

    cleaned = PHONE_RE.sub(_replace_phone, cleaned)

    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    has_sensitive = any(count > 0 for count in redactions.values())
    return MaskResult(
        masked_text=cleaned,
        redactions=redactions,
        has_sensitive_data=has_sensitive,
    )


def mask_ticket(subject: str, description: str, mask_urls: bool = False) -> Dict[str, object]:
    """Mask both subject and description fields and return combined redaction metadata."""
    subj_res = mask_sensitive_data(subject or "", mask_urls=mask_urls)
    desc_res = mask_sensitive_data(description or "", mask_urls=mask_urls)

    combined_redactions: Dict[str, int] = dict(subj_res.redactions)
    for key, count in desc_res.redactions.items():
        combined_redactions[key] = combined_redactions.get(key, 0) + count

    masked_text = " ".join(
        part for part in (subj_res.masked_text, desc_res.masked_text) if part
    ).strip()

    return {
        "masked_subject": subj_res.masked_text,
        "masked_description": desc_res.masked_text,
        "masked_text": masked_text,
        "redactions": combined_redactions,
        "has_sensitive_data": subj_res.has_sensitive_data or desc_res.has_sensitive_data,
    }

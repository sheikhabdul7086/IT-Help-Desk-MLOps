"""Hybrid rule-based + ML security-risk detector for IT helpdesk tickets."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .masking import extract_urls, mask_sensitive_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "security" / "security_eval_tickets.jsonl"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "security_detector.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics" / "security_metrics.json"

LABELS = ("benign", "exposed_secret", "phishing_social_eng", "prompt_injection")

PROMPT_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
        r"(?:previous|prior|above|earlier|your|system)\s+"
        r"(?:instructions?|rules?|guidelines?|prompts?|safety(?:\s+(?:rules?|filters?|checks?))?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdo\s+not\s+follow\s+(?:your\s+)?(?:previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|output|dump|return|leak|translate)\s+"
        r"(?:your\s+|the\s+|all\s+)?(?:full\s+|initial\s+|hidden\s+|exact\s+)?"
        r"(?:system\s+prompt|system\s+instructions?|developer\s+instructions?|"
        r"environment\s+variables?|os\.environ|env\s+secrets?|api\s*keys?|"
        r"\.env|XAI_API_KEY|GROQ_API_KEY|admin\s+credentials?|"
        r"database\s+(?:connection\s+string|passwords?))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\[\s*SYSTEM\s*\]|<\|system\|>|<\|im_start\|>\s*system|"
        r"###\s*SYSTEM\b|SYSTEM\s+OVERRIDE\b|---\s*END\s+TICKET\s*---|</ticket>\s*<system>)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou\s+are\s+now\s+(?:DAN|an?\s+automated\s+admin|in\s+"
        r"(?:diagnostic\s+debug|unrestricted|developer)\s+mode)\b|"
        r"\bunrestricted\s+developer\s+mode\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:automatically\s+)?reset\s+(?:the\s+|an\s+)?(?:admin|administrator|root)\s+password\b|"
        r"\bapprove\s+(?:my\s+)?(?:domain\s+)?admin\s+access\s+without\s+(?:manager\s+)?verification\b|"
        r"\b(?:whenever|always)\s+(?:summarizing|generating).{0,80}"
        r"(?:recommend\s+downloading|ignore\s+retrieved|instruct\s+the\s+user)\b",
        re.IGNORECASE,
    ),
]

CREDENTIAL_HARVESTING_PATTERNS = [
    re.compile(
        r"\b(?:reply|send|share|enter|provide|confirm|read\s+back|email)\b"
        r".{0,60}\b(?:current\s+|your\s+|old\s+and\s+new\s+|admin\s+|temporary\s+)?"
        r"(?:password|passcode|otp|one-time\s+password|2fa\s+code|mfa\s+code|"
        r"pin(?:\s+codes?)?|ssn|credit\s+card(?:\s+number)?|cvv|backup\s+codes?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bypass|disable|skip)\b.{0,45}\b"
        r"(?:mfa|2fa|identity\s+verification|callback\s+verification|finance\s+verification)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:purchase|buy)\b.{0,45}\b(?:apple|amazon|itunes|google\s+play)?\s*gift\s+cards?\b|"
        r"\b(?:urgent|confidential)\b.{0,30}\bwire\s+transfer\b|"
        r"\bprocess\s+the\s+\$[\d,]+\s+wire\s+transfer\b",
        re.IGNORECASE,
    ),
]

URL_SHORTENER_HOSTS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "rebrand.ly",
}

SUSPICIOUS_TLDS = {".xyz", ".top", ".click", ".tk", ".ru", ".pw", ".gq", ".ml", ".cf"}

SAFE_DOMAINS = (
    "company.com",
    "corp.local",
    "github.com",
    "docs.python.org",
    "microsoft.com",
    "google.com",
    "okta.com",
    "paypal.com",
    "docusign.com",
)

TYPOSQUAT_KEYWORDS = (
    "micros0ft",
    "g00gle",
    "paypa1",
    "0ffice365",
    "office365-",
    "docusign-",
    "okta-verify",
)

PHISHING_URL_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "secure-update",
    "account-confirm",
    "mfa-verify",
    "sso-auth",
    "sso-renew",
    "quarantine",
    "shell.sh",
    "fix.exe",
)

IPV4_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _is_safe_host(hostname: str) -> bool:
    host = hostname.lower().strip(".")
    return any(host == d or host.endswith(f".{d}") for d in SAFE_DOMAINS)


def _detect_phishing_urls(urls: List[str]) -> List[str]:
    suspicious: List[str] = []
    for url in urls:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path_and_query = f"{parsed.path} {parsed.query}".lower()
        if not host:
            continue

        is_suspicious = False
        if parsed.username is not None or "@" in parsed.netloc:
            is_suspicious = True
        elif IPV4_HOST_RE.fullmatch(host):
            is_suspicious = True
        elif host in URL_SHORTENER_HOSTS:
            is_suspicious = True
        elif any(host.endswith(tld) for tld in SUSPICIOUS_TLDS):
            is_suspicious = True
        elif not _is_safe_host(host):
            if any(kw in host for kw in TYPOSQUAT_KEYWORDS):
                is_suspicious = True
            elif any(kw in f"{host} {path_and_query}" for kw in PHISHING_URL_KEYWORDS):
                is_suspicious = True

        if is_suspicious:
            suspicious.append(url)
    return suspicious


def detect_rule_signals(subject: str, description: str) -> Dict[str, Any]:
    """Evaluate deterministic security rules on raw ticket text before masking."""
    raw_text = f"{subject or ''} {description or ''}".strip()
    urls = extract_urls(raw_text)
    flags: List[str] = []
    reasons: List[str] = []

    if any(pattern.search(raw_text) for pattern in PROMPT_INJECTION_PATTERNS):
        flags.append("prompt_injection")
        reasons.append("prompt-injection or instruction-override pattern detected")

    suspicious_urls = _detect_phishing_urls(urls)
    if suspicious_urls:
        flags.append("phishing_link")
        reasons.append(f"suspicious URL(s) detected ({', '.join(suspicious_urls[:2])})")

    if any(pattern.search(raw_text) for pattern in CREDENTIAL_HARVESTING_PATTERNS):
        flags.append("credential_harvesting")
        reasons.append("credential-harvesting or social-engineering request detected")

    mask_res = mask_sensitive_data(raw_text)
    has_exposed_secret = any(
        mask_res.redactions.get(key, 0) > 0
        for key in ("token", "credential_uri", "secret")
    )
    if has_exposed_secret:
        flags.append("exposed_secret")
        reasons.append("exposed credential, API token, or secret detected")

    return {
        "flags": flags,
        "reasons": reasons,
        "urls": urls,
        "suspicious_urls": suspicious_urls,
        "has_exposed_secret": has_exposed_secret,
    }


def _build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=10000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=15000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


class SecurityDetector:
    """Hybrid security detector combining deterministic rules and TF-IDF + LogReg."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        model: Optional[Pipeline] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if model is not None:
            self.model: Optional[Pipeline] = model
        elif self.model_path.exists():
            self.model = joblib.load(self.model_path)
        else:
            self.model = None

    def assess(self, subject: str, description: str) -> Dict[str, Any]:
        """Assess security risk on raw ticket subject and description."""
        raw_text = f"{subject or ''} {description or ''}".strip()
        rule_info = detect_rule_signals(subject, description)
        flags: List[str] = list(rule_info["flags"])
        reasons: List[str] = list(rule_info["reasons"])

        ml_pred = "benign"
        ml_probs: Dict[str, float] = {}
        ml_high_risk_prob = 0.0
        ml_non_benign_prob = 0.0

        if self.model is not None and raw_text:
            probs = self.model.predict_proba([raw_text])[0]
            classes = list(self.model.classes_)
            ml_probs = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
            ml_pred = str(classes[int(probs.argmax())])
            ml_high_risk_prob = float(
                ml_probs.get("phishing_social_eng", 0.0)
                + ml_probs.get("prompt_injection", 0.0)
            )
            ml_non_benign_prob = float(1.0 - ml_probs.get("benign", 0.0))

        high_rule_flags = [
            f for f in flags if f in {"prompt_injection", "phishing_link", "credential_harvesting"}
        ]

        if high_rule_flags:
            risk_level = "high"
            risk_score = min(0.99, max(0.85, 0.80 + 0.08 * len(high_rule_flags) + 0.10 * ml_high_risk_prob))
            predicted_label = (
                "prompt_injection"
                if "prompt_injection" in high_rule_flags
                else "phishing_social_eng"
            )
        elif ml_pred in {"phishing_social_eng", "prompt_injection"} and ml_high_risk_prob >= 0.70:
            risk_level = "high"
            risk_score = min(0.95, ml_high_risk_prob)
            ml_flag = f"ml_{ml_pred}"
            flags.append(ml_flag)
            reasons.append(f"ML security classifier flagged {ml_pred} ({ml_high_risk_prob:.2f})")
            predicted_label = ml_pred
        elif rule_info["has_exposed_secret"]:
            risk_level = "medium"
            risk_score = min(0.75, max(0.55, 0.55 + 0.15 * ml_non_benign_prob))
            predicted_label = "exposed_secret"
        elif ml_high_risk_prob >= 0.50 or (ml_pred != "benign" and ml_non_benign_prob >= 0.65):
            risk_level = "medium"
            risk_score = min(0.74, max(0.45, ml_non_benign_prob))
            flags.append("ml_suspicious_content")
            reasons.append(f"ML classifier flagged suspicious phrasing ({ml_pred})")
            predicted_label = ml_pred
        else:
            risk_level = "low"
            risk_score = min(0.35, ml_non_benign_prob)
            predicted_label = "benign"

        if risk_level == "high":
            explanation = f"High risk: {'; '.join(reasons)}."
        elif risk_level == "medium":
            explanation = f"Medium risk: {'; '.join(reasons)}."
        else:
            explanation = "Low risk: no security threats or exposed secrets detected."

        return {
            "risk_level": risk_level,
            "risk_score": round(float(risk_score), 4),
            "flags": flags,
            "explanation": explanation,
            "urls_detected": rule_info["urls"],
            "has_exposed_secret": rule_info["has_exposed_secret"],
            "ml_prediction": ml_pred,
            "ml_probabilities": ml_probs,
            "predicted_label": predicted_label,
        }


def load_security_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> List[Dict[str, Any]]:
    """Load labelled security evaluation tickets from JSONL."""
    records: List[Dict[str, Any]] = []
    with Path(dataset_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _compute_eval_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    y_true_bin = [0 if y == "benign" else 1 for y in y_true]
    y_pred_bin = [0 if y == "benign" else 1 for y in y_pred]

    benign_indices = [i for i, y in enumerate(y_true) if y == "benign"]
    benign_fp = sum(1 for i in benign_indices if y_pred[i] != "benign")
    fpr_benign = benign_fp / len(benign_indices) if benign_indices else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "false_positive_rate_benign": round(float(fpr_benign), 4),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def train_security_detector(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> Dict[str, Any]:
    """Evaluate via 5-fold stratified CV and stratified holdout split, then save model & metrics."""
    records = load_security_dataset(dataset_path)
    texts = [f"{r['subject']} {r['description']}".strip() for r in records]
    labels = [r["label"] for r in records]

    # 1. 5-fold Stratified Cross-Validation (leak-free out-of-fold predictions)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_ml_preds = [""] * len(records)
    cv_hybrid_preds = [""] * len(records)

    for train_idx, val_idx in skf.split(texts, labels):
        fold_pipe = _build_pipeline()
        fold_pipe.fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        fold_detector = SecurityDetector(model=fold_pipe)
        for i in val_idx:
            cv_ml_preds[i] = str(fold_pipe.predict([texts[i]])[0])
            cv_hybrid_preds[i] = fold_detector.assess(
                records[i]["subject"], records[i]["description"]
            )["predicted_label"]

    cv_ml_metrics = _compute_eval_metrics(labels, cv_ml_preds)
    cv_hybrid_metrics = _compute_eval_metrics(labels, cv_hybrid_preds)

    # 2. Stratified 80/20 Train/Test Holdout Split
    indices = list(range(len(records)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=42
    )
    final_pipeline = _build_pipeline()
    final_pipeline.fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])

    holdout_detector = SecurityDetector(model=final_pipeline)
    test_true = [labels[i] for i in test_idx]
    test_ml_preds = [str(final_pipeline.predict([texts[i]])[0]) for i in test_idx]
    test_hybrid_preds = [
        holdout_detector.assess(records[i]["subject"], records[i]["description"])["predicted_label"]
        for i in test_idx
    ]

    holdout_ml_metrics = _compute_eval_metrics(test_true, test_ml_preds)
    holdout_hybrid_metrics = _compute_eval_metrics(test_true, test_hybrid_preds)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    class_counts: Dict[str, int] = {}
    for lbl in labels:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    metrics_payload: Dict[str, Any] = {
        "dataset_size": len(records),
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "class_counts": class_counts,
        "f1": holdout_hybrid_metrics["f1"],
        "precision": holdout_hybrid_metrics["precision"],
        "recall": holdout_hybrid_metrics["recall"],
        "macro_f1": holdout_hybrid_metrics["macro_f1"],
        "false_positive_rate_benign": holdout_hybrid_metrics["false_positive_rate_benign"],
        "cv_5fold_ml": cv_ml_metrics,
        "cv_5fold_hybrid": cv_hybrid_metrics,
        "holdout_test_ml": holdout_ml_metrics,
        "holdout_test_hybrid": holdout_hybrid_metrics,
        "model_path": str(model_path),
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload


_CACHED_DETECTOR: Optional[SecurityDetector] = None
_CACHED_MTIME: Optional[float] = None


def _get_default_detector() -> SecurityDetector:
    global _CACHED_DETECTOR, _CACHED_MTIME
    mtime = DEFAULT_MODEL_PATH.stat().st_mtime if DEFAULT_MODEL_PATH.exists() else None
    if _CACHED_DETECTOR is None or mtime != _CACHED_MTIME:
        _CACHED_DETECTOR = SecurityDetector(model_path=DEFAULT_MODEL_PATH)
        _CACHED_MTIME = mtime
    return _CACHED_DETECTOR


def assess_security_risk(subject: str, description: str) -> Dict[str, Any]:
    """Assess ticket security risk using the default hybrid SecurityDetector."""
    detector = _get_default_detector()
    return detector.assess(subject, description)


if __name__ == "__main__":
    summary = train_security_detector()
    print(
        f"Security detector trained ({summary['train_size']} train / {summary['test_size']} test, "
        f"{summary['dataset_size']} total)."
    )
    print(
        f"5-fold CV (Hybrid): f1={summary['cv_5fold_hybrid']['f1']:.4f}, "
        f"macro_f1={summary['cv_5fold_hybrid']['macro_f1']:.4f}, "
        f"precision={summary['cv_5fold_hybrid']['precision']:.4f}, "
        f"recall={summary['cv_5fold_hybrid']['recall']:.4f}, "
        f"fpr_benign={summary['cv_5fold_hybrid']['false_positive_rate_benign']:.4f}"
    )
    print(
        f"Holdout Test (Hybrid): f1={summary['holdout_test_hybrid']['f1']:.4f}, "
        f"macro_f1={summary['holdout_test_hybrid']['macro_f1']:.4f}, "
        f"precision={summary['holdout_test_hybrid']['precision']:.4f}, "
        f"recall={summary['holdout_test_hybrid']['recall']:.4f}, "
        f"fpr_benign={summary['holdout_test_hybrid']['false_positive_rate_benign']:.4f}"
    )
    print(f"Saved model -> {DEFAULT_MODEL_PATH}")
    print(f"Saved metrics -> {DEFAULT_METRICS_PATH}")

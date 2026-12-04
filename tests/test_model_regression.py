"""Model regression tests against the deterministic gold benchmark slice and security suite."""
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.security.detector import SecurityDetector, load_security_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = PROJECT_ROOT / "tests" / "fixtures" / "gold_benchmark.parquet"
MODEL_DIR = PROJECT_ROOT / "models"


def test_security_detector_regression():
    sec_model = MODEL_DIR / "security_detector.joblib"
    if not sec_model.exists():
        pytest.skip("security_detector.joblib not present")
    detector = SecurityDetector(model_path=sec_model)
    records = load_security_dataset()
    y_true = [r["label"] for r in records]
    y_pred = [detector.assess(r["subject"], r["description"])["predicted_label"] for r in records]
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    assert macro_f1 >= 0.85, f"Security detector macro_f1 regressed: {macro_f1:.4f}"


def test_baseline_gold_slice_regression():
    cat_path = MODEL_DIR / "baseline_category.joblib"
    prio_path = MODEL_DIR / "baseline_priority.joblib"
    if not (GOLD_PATH.exists() and cat_path.exists() and prio_path.exists()):
        pytest.skip("Gold benchmark or baseline joblib artifacts not present (DVC-tracked)")

    df = pd.read_parquet(GOLD_PATH)
    texts = (df["ticket_subject"].fillna("") + " " + df["description"].fillna("")).str.strip()

    cat_model = joblib.load(cat_path)
    prio_model = joblib.load(prio_path)

    cat_f1 = f1_score(df["category"], cat_model.predict(texts), average="macro")
    prio_f1 = f1_score(df["priority"], prio_model.predict(texts), average="macro")
    assert cat_f1 >= 0.35, f"Baseline category macro_f1 regressed: {cat_f1:.4f}"
    assert prio_f1 >= 0.45, f"Baseline priority macro_f1 regressed: {prio_f1:.4f}"


def test_onnx_distilbert_gold_slice_and_size():
    onnx_cat = MODEL_DIR / "distilbert_category" / "model.onnx"
    onnx_prio = MODEL_DIR / "distilbert_priority" / "model.onnx"
    if not (GOLD_PATH.exists() and onnx_cat.exists() and onnx_prio.exists()):
        pytest.skip("ONNX DistilBERT artifacts or gold slice not present")

    from src.api.inference import predict_one

    for p in (onnx_cat, onnx_prio):
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 260.0, f"{p} exceeds 260MB limit: {size_mb:.2f}MB"

    df = pd.read_parquet(GOLD_PATH)
    texts = (df["ticket_subject"].fillna("") + " " + df["description"].fillna("")).str.strip().tolist()
    cat_preds = [predict_one(t, "category")["label"] for t in texts]
    prio_preds = [predict_one(t, "priority")["label"] for t in texts]
    assert f1_score(df["category"], cat_preds, average="macro") >= 0.20
    assert f1_score(df["priority"], prio_preds, average="macro") >= 0.35

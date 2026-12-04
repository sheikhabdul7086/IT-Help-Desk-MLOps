"""Benchmark CPU inference latency (p50, p95, p99) for ONNX vs PyTorch DistilBERT."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.inference import predict_one

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = PROJECT_ROOT / "tests" / "fixtures" / "gold_benchmark.parquet"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


def benchmark(n_samples: int = 100) -> dict:
    df = pd.read_parquet(GOLD_PATH).head(n_samples)
    texts = (df["ticket_subject"].fillna("") + " " + df["description"].fillna("")).str.strip().tolist()

    # Warmup (loads ONNX sessions once)
    for target in ("category", "priority"):
        predict_one(texts[0], target)

    latencies_ms = []
    model_used = {}
    for txt in texts:
        t0 = time.perf_counter()
        cat = predict_one(txt, "category")
        prio = predict_one(txt, "priority")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        model_used = {"category": cat["model"], "priority": prio["model"]}

    arr = np.array(latencies_ms)
    summary = {
        "n_samples": len(texts),
        "model_used": model_used,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "within_150ms_p95_sla": bool(np.percentile(arr, 95) < 150.0),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "latency_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Latency benchmark:", summary)
    return summary


if __name__ == "__main__":
    benchmark()

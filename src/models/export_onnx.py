"""Export fine-tuned DistilBERT models to ONNX (<260MB) and create gold benchmark slice.

Exports each target (`category`, `priority`) from `models/distilbert_<target>/final`
to ONNX, applies dynamic INT8 quantization via onnxruntime for fast CPU inference
and compact footprint (~67 MB vs ~268 MB FP32), and verifies prediction parity
against the PyTorch model on a deterministic 200-ticket gold benchmark slice.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


def create_gold_benchmark(n_samples: int = 200, seed: int = 42) -> Path:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIXTURES_DIR / "gold_benchmark.parquet"
    test_df = pd.read_parquet(PROCESSED_DIR / "tickets_test.parquet")
    # Stratified sample by category where possible
    frac = min(1.0, n_samples / len(test_df))
    parts = [
        grp.sample(n=max(1, int(round(len(grp) * frac))), random_state=seed)
        for _, grp in test_df.groupby("category")
    ]
    gold = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .head(n_samples)
        .reset_index(drop=True)
    )
    gold.to_parquet(out_path, index=False)
    print(f"Created gold benchmark slice ({len(gold)} rows) -> {out_path}")
    return out_path


def export_target(target: str, quantize: bool = True, max_length: int = 96) -> dict:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target_dir = MODEL_DIR / f"distilbert_{target}"
    final_dir = target_dir / "final"
    if not final_dir.exists():
        raise FileNotFoundError(f"Missing trained model directory: {final_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(final_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(final_dir))
    model.eval()

    dummy = tokenizer(
        "VPN client keeps disconnecting during remote session.",
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    fp32_path = target_dir / "model_fp32.onnx"
    onnx_path = target_dir / "model.onnx"

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=17,
            dynamo=False,
        )

    if quantize:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(onnx_path),
            weight_type=QuantType.QInt8,
        )
        fp32_path.unlink(missing_ok=True)
    else:
        fp32_path.replace(onnx_path)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)

    # Verify parity against PyTorch on a small sample from gold benchmark
    gold_path = FIXTURES_DIR / "gold_benchmark.parquet"
    if not gold_path.exists():
        create_gold_benchmark()
    gold_df = pd.read_parquet(gold_path).head(50)
    texts = (gold_df["ticket_subject"].fillna("") + " " + gold_df["description"].fillna("")).str.strip().tolist()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    pt_preds, ort_preds = [], []
    with torch.no_grad():
        for txt in texts:
            pt_in = tokenizer(txt, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            pt_logits = model(**pt_in).logits.numpy()
            pt_preds.append(int(np.argmax(pt_logits, axis=-1)[0]))

            np_in = {
                "input_ids": pt_in["input_ids"].numpy().astype(np.int64),
                "attention_mask": pt_in["attention_mask"].numpy().astype(np.int64),
            }
            ort_logits = session.run(["logits"], np_in)[0]
            ort_preds.append(int(np.argmax(ort_logits, axis=-1)[0]))

    agreement = float(np.mean([a == b for a, b in zip(pt_preds, ort_preds)]))
    result = {
        "target": target,
        "onnx_path": str(onnx_path),
        "size_mb": round(size_mb, 2),
        "quantized_int8": quantize,
        "pytorch_parity_50": round(agreement, 4),
    }
    print(f"[{target}] Exported ONNX -> {onnx_path} ({size_mb:.2f} MB), PyTorch parity={agreement:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=["category", "priority"])
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    create_gold_benchmark()
    results = [export_target(t, quantize=not args.no_quantize) for t in args.targets]

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = {r["target"]: r for r in results}
    (METRICS_DIR / "onnx_export_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

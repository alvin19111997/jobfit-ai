"""Step B2: evaluate resume<->JD matching through the app's own code path.

Runs `backend.services.jd_matcher.calculate_semantic_similarity` (the function the API calls)
on the fixed test split for the old model (MiniLM) and the new one (fine-tuned mpnet), on this
machine's CPU, and measures quality and latency.

Run from the project root:
    python evals/run_eval.py
    python evals/run_eval.py --models all-MiniLM-L6-v2 models/jobfit-mpnet   # default

Writes evals/b2_app_eval.json and evals/b2_app_eval.md.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer  # noqa: E402

from backend.services.jd_matcher import calculate_semantic_similarity  # noqa: E402

DATA = ROOT / "data" / "processed"
LOW_MAX, HIGH_MIN = 0.375, 0.725  # label bands from evals/DATA_REPORT.md


def to_label(scores: np.ndarray) -> np.ndarray:
    return np.where(scores < LOW_MAX, "low", np.where(scores < HIGH_MIN, "medium", "high"))


def app_scores(model: SentenceTransformer, df: pd.DataFrame) -> tuple[np.ndarray, list[float]]:
    """Score every pair with the API's function; time each pair (ms)."""
    scores, times = [], []
    for resume, jd in zip(df["resume_text"], df["job_description"]):
        t0 = time.perf_counter()
        scores.append(calculate_semantic_similarity(resume, jd, model))
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(scores), times


def evaluate(name: str, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    path = ROOT / name
    model = SentenceTransformer(str(path) if path.exists() else name, device="cpu")
    app_scores(model, test.head(3))  # warm-up so the first call doesn't skew latency

    s_train, _ = app_scores(model, train)
    s_test, times = app_scores(model, test)
    a, b = np.polyfit(s_train, train["match_score"].values, 1)  # calibration fitted on train only
    pred = np.clip(a * s_test + b, 0, 1)
    y = test["match_score"].values

    return {
        "model": name,
        "Spearman": float(spearmanr(s_test, y).correlation),
        "MAE_raw": float(np.mean(np.abs(s_test - y))),     # what the app shows today (no calibration)
        "MAE_calibrated": float(np.mean(np.abs(pred - y))),
        "label_accuracy": float(accuracy_score(test["match_label"], to_label(pred))),
        "macro_F1": float(f1_score(test["match_label"], to_label(pred), average="macro")),
        "latency_ms_p50": float(np.percentile(times, 50)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "calibration": {"a": float(a), "b": float(b)},
        "max_seq_length": int(model.max_seq_length),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all-MiniLM-L6-v2", "models/jobfit-mpnet"])
    args = ap.parse_args()

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    results = []
    for name in args.models:
        print(f"evaluating {name} ...", flush=True)
        results.append(evaluate(name, train, test))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in results[-1].items()})

    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "cpu": platform.processor() or platform.machine(),
            "test_pairs": len(test), "code_path": "backend.services.jd_matcher.calculate_semantic_similarity",
            "results": results}
    (ROOT / "evals" / "b2_app_eval.json").write_text(json.dumps(meta, indent=2))

    lines = [
        f"| Model (app code path, test n={len(test)}, CPU) | Spearman ↑ | MAE raw ↓ | MAE calibrated ↓ | Label acc ↑ | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['Spearman']:.3f} | {r['MAE_raw']:.3f} | {r['MAE_calibrated']:.3f} | "
                     f"{r['label_accuracy']:.1%} | {r['latency_ms_p50']:.0f} | {r['latency_ms_p95']:.0f} |")
    (ROOT / "evals" / "b2_app_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

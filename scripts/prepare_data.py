"""Step A2: clean the course resume–JD dataset and make fixed train/val/test splits.

Run from the project root:
    python scripts/prepare_data.py

Input : data/raw/resume_jd_pairs.xlsx   (course dataset, 300 rows)
Output: data/processed/cleaned_pairs.csv
        data/processed/train.csv, val.csv, test.csv   (70/15/15, stratified by label, seed 42)
        evals/cleaning_log.json                       (row counts per step, used by DATA_REPORT.md)
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "resume_jd_pairs.xlsx"
OUT = ROOT / "data" / "processed"
EVALS = ROOT / "evals"

SEED = 42
VALID_LABELS = {"low", "medium", "high"}
MIN_RESUME_CHARS = 100          # shorter texts are placeholders, not resumes
CONTRADICTION_HIGH_MAX = 0.5    # a "high" label with a score below this disagrees with itself


def main() -> None:
    df = pd.read_excel(RAW)
    log = [{"step": "raw data", "rows": len(df), "removed": 0, "why": "course dataset as downloaded"}]

    def record(step: str, before: int, why: str) -> None:
        log.append({"step": step, "rows": len(df), "removed": before - len(df), "why": why})

    # 1. Labels: fix case and stray spaces. No rows removed.
    n_fixed = int((df["match_label"] != df["match_label"].str.strip().str.lower()).sum())
    df["match_label"] = df["match_label"].str.strip().str.lower()
    assert set(df["match_label"]) <= VALID_LABELS, set(df["match_label"]) - VALID_LABELS
    log.append({"step": "normalise label case", "rows": len(df), "removed": 0,
                "why": f"{n_fixed} labels like 'High'/'MEDIUM' lower-cased; same 3 classes"})

    # 2. Missing text: a pair without a resume or a JD cannot be scored.
    before = len(df)
    df = df.dropna(subset=["resume_text", "job_description"])
    df = df[(df["resume_text"].str.strip() != "") & (df["job_description"].str.strip() != "")]
    record("drop missing resume or JD text", before, "nothing to embed or score")

    # 3. Exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates()
    record("drop exact duplicate rows", before, "copies would be counted twice and could leak across splits")

    # 4. Same resume–JD pair with a different score: keep the first.
    before = len(df)
    df = df.drop_duplicates(subset=["resume_text", "job_description"], keep="first")
    record("drop repeated resume–JD pairs", before,
           "same pair, slightly different score (e.g. 0.67 vs 0.69); labels agree, keep first")

    # 5. Scores outside 0–1 are impossible for a similarity target.
    before = len(df)
    df = df[df["match_score"].between(0, 1)]
    record("drop scores outside 0–1", before,
           "-0.39, -0.12, 1.08, 1.32: corrupt targets; clipping would invent values (1.32 -> a perfect 1.0)")

    # 6. Label noise: 'high' label but a score in the low band.
    before = len(df)
    contradictory = (df["match_label"] == "high") & (df["match_score"] < CONTRADICTION_HIGH_MAX)
    df = df[~contradictory]
    record("drop label/score contradictions", before,
           "labelled high but scored 0.06-0.21 (the low band is 0.06-0.35); can't tell which is wrong, "
           "and we train on both, so drop instead of guessing")

    # 7. Placeholder resumes (found during EDA, not in the course list).
    before = len(df)
    df = df[df["resume_text"].str.len() >= MIN_RESUME_CHARS]
    record("drop placeholder resumes", before,
           "'Experienced professional seeking new role.' (42 chars) appears with labels medium AND high")

    df = df.reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    EVALS.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cleaned_pairs.csv", index=False)

    # Fixed splits: 70/15/15, stratified by label so each split has the same class mix.
    train, rest = train_test_split(df, test_size=0.30, stratify=df["match_label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["match_label"], random_state=SEED)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)

    # Leakage check: no resume text or exact pair may appear in two splits.
    sets = {n: set(p["resume_text"]) for n, p in [("train", train), ("val", val), ("test", test)]}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}

    summary = {
        "steps": log,
        "final_rows": len(df),
        "label_counts": df["match_label"].value_counts().to_dict(),
        "score_by_label": df.groupby("match_label")["match_score"].agg(["min", "mean", "max"]).round(3).to_dict("index"),
        "splits": {n: {"rows": len(p), "labels": p["match_label"].value_counts().to_dict()}
                   for n, p in [("train", train), ("val", val), ("test", test)]},
        "resume_overlap_between_splits": overlap,
        "text_length_chars": {
            "resume": df["resume_text"].str.len().describe().round(0).to_dict(),
            "job_description": df["job_description"].str.len().describe().round(0).to_dict(),
        },
    }
    (EVALS / "cleaning_log.json").write_text(json.dumps(summary, indent=2))

    for s in log:
        print(f"{s['step']:<34} rows={s['rows']:<4} removed={s['removed']}")
    print("splits:", {n: v["rows"] for n, v in summary["splits"].items()}, "overlap:", overlap)


if __name__ == "__main__":
    main()

# Data report: resume–JD pairs (Step A2)

**Source:** the Apna College course dataset, saved as `data/raw/resume_jd_pairs.xlsx`. It has 300 rows and 4 columns: `resume_text`, `job_description`, `match_label` (low, medium or high) and `match_score` (0–1).
**Script:** `scripts/prepare_data.py`. It is deterministic and uses seed 42. To rebuild every file below, run `python scripts/prepare_data.py`.
**Machine-readable log:** `evals/cleaning_log.json`.

## Cleaning steps

| # | Step | Rows after | Removed | Why |
|---|---|---|---|---|
| 0 | Raw data | 300 | – | As downloaded |
| 1 | Normalise label case | 300 | 0 | 45 labels such as `High`, `HIGH` or `MEDIUM` were lower-cased and stripped. They were always meant to be the same 3 classes. |
| 2 | Drop missing resume or JD text | 293 | 7 | 4 resumes and 3 JDs were empty, so there is nothing to embed or score. |
| 3 | Drop exact duplicate rows | 290 | 3 | Copies count twice in training and can leak between train and test. |
| 4 | Drop repeated resume–JD pairs | 287 | 3 | The same pair appeared again with a slightly different score (for example 0.67 and 0.69). The labels agreed, so I kept the first. |
| 5 | Drop scores outside 0–1 | 283 | 4 | Scores of −0.39, −0.12, 1.08 and 1.32 are impossible for a similarity target. **Dropped, not clipped.** Clipping 1.32 to 1.0 would invent a "perfect match" that nobody labelled. |
| 6 | Drop label/score contradictions | 280 | 3 | Labelled `high` but scored 0.06–0.21, which is the low band. See the decision below. |
| 7 | Drop placeholder resumes | 277 | 3 | Found during EDA and **not in the course's list of problems.** The text "Experienced professional seeking new role." (42 characters) appears 3 times, labelled medium once and high twice. It isn't a resume. |

**Result:** 277 clean rows, so 23 rows (7.7%) were removed.

## Decision: label noise (step 6)

Four raw rows were labelled `high` with a score below 0.5 (0.06, 0.07, 0.21 and 0.21). One was a duplicate already removed in step 4, which left 3. Two options:

- **Trust the score and relabel them `low`.** That assumes the score is right and the label is wrong. Nothing in the data tells us which one is wrong.
- **Drop them (chosen).** The model trains on both the score (regression) and the label (classification), so a row where they disagree teaches the wrong thing whichever we trust. Three rows is 1% of the data, so dropping costs almost nothing. Guessing could put a wrong target into the test set and distort the evaluation.

After cleaning, the labels are exact score bands with no overlap. That suggests the labels were made by thresholding the score:

| Label | Rows | Min score | Mean | Max score |
|---|---|---|---|---|
| low | 77 | 0.06 | 0.198 | 0.35 |
| medium | 110 | 0.40 | 0.550 | 0.70 |
| high | 90 | 0.75 | 0.851 | 0.94 |

So **low is below 0.375, medium is 0.375–0.725 and high is above 0.725**, using the midpoints of the gaps. A3 and B2 use these thresholds to turn a predicted score into a label for "label accuracy".

## Splits

The splits are 70/15/15, stratified by `match_label`, with seed 42. Each one is saved to `data/processed/`.

| Split | Rows | low | medium | high |
|---|---|---|---|---|
| train | 193 | 54 | 76 | 63 |
| val | 42 | 12 | 17 | 13 |
| test | 42 | 11 | 17 | 14 |

**Leakage check:** no resume text appears in more than one split (overlap is 0 for every pair of splits). **The test split is used only once, for the final numbers in `evals/results.md`.** All tuning happens on val.

## Other EDA notes

- Texts are short and very uniform. Resumes run from 458 to 595 characters (median 526) and JDs from 427 to 567 (median 497). That's far shorter than real resumes, which are often 3,000+ characters. Your own CV is 2,929. **So results on this test set will overstate performance on real resumes.** It's worth saying that in an interview.
- The classes are reasonably balanced (28% low, 40% medium, 32% high), so plain accuracy is meaningful. Macro-F1 is still reported as well.
- 277 rows is small. Expect noisy metrics, and treat differences of 1–2 points between models as possibly random.

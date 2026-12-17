# Results

All numbers come from the **held-out test split (42 pairs)**, which was evaluated once. The splits come from `scripts/prepare_data.py` (seed 42).
Run: Kaggle, Tesla T4, 17 Dec 2026. Notebook: `notebooks/03_jobfit_finetune.ipynb`. Raw numbers: `evals/a3_results.json`.

## A3: does fine-tuning beat the base models?

| Model | MAE ↓ | RMSE ↓ | Spearman ↑ | Pearson ↑ | Label accuracy ↑ | Macro-F1 ↑ |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (course app today) | 0.187 | 0.232 | 0.594 | 0.590 | 50.0% | 0.506 |
| all-mpnet-base-v2 (base) | 0.179 | 0.215 | 0.610 | 0.661 | 59.5% | 0.588 |
| **jobfit-mpnet (fine-tuned)** | **0.093** | **0.114** | **0.893** | **0.923** | **88.1%** | **0.882** |

**The headline:** compared with the model the app uses today, fine-tuning **halves the score error** (MAE 0.187 → 0.093) and lifts **label accuracy from 50% to 88%**.

### How it was measured
- **Score:** the cosine similarity between the resume embedding and the JD embedding.
- **Calibration, for a fair MAE and RMSE:** raw cosine values sit on a different scale for each model. MiniLM's test cosines fall between 0.25 and 0.71, for example. So each model gets a straight-line fit `score ≈ a·cos + b` on the **train** split. The fine-tuned model's fit is almost the identity (a = 0.96, b = 0.04), which means it learned the 0–1 score scale directly.
- **Spearman** compares rankings, so it needs no calibration. It's the fairest single number here.
- **Labels:** the calibrated score is cut at the A2 score bands (low < 0.375 ≤ medium < 0.725 ≤ high).

### Fine-tuning setup
- Base `all-mpnet-base-v2`, `CosineSimilarityLoss`, 6 epochs, batch 16, learning rate 2e-5, 10% warm-up, fp16, one T4 GPU. Training took **30 seconds**.
- The best epoch was picked on **validation** Spearman: 0.847, 0.828, 0.840, 0.855, 0.866, **0.867** (epoch 6). Before fine-tuning it was 0.699.

### Caveats (say these in interviews)
1. **The test set is small** (42 pairs). Treat 88% as "roughly 80–95%", not an exact figure. The gap to the base models (0.61 → 0.89 Spearman) is far bigger than the noise.
2. **The data is short and synthetic.** The texts are about 500 characters, while real resumes are about 3,000. Expect lower accuracy on real resumes. B2 checks the model on real inputs inside the app.
3. **Validation was still rising at epoch 6.** More epochs might help a little, but with 193 training pairs the risk of overfitting grows. I kept 6.
4. **The latency column in `a3_results_table.md` isn't reliable.** It's a single warm-up-sensitive timing, and both mpnet models share the same architecture. Proper latency is measured in B2.

## B2: the fine-tuned model inside the app

`evals/run_eval.py` scores the same 42 test pairs through **the API's own function**
(`backend.services.jd_matcher.calculate_semantic_similarity`) on a laptop CPU, 17 Dec 2026.

| Model (app code path, test n=42, CPU) | Spearman ↑ | MAE raw ↓ | MAE calibrated ↓ | Label acc ↑ | p50 ms/pair | p95 ms/pair |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (before) | 0.594 | 0.211 | 0.187 | 50.0% | 24 | 26 |
| **jobfit-mpnet (after)** | **0.893** | **0.098** | **0.093** | **88.1%** | 154 | 165 |

**What this shows**
- **The result is reproducible.** The CPU numbers through the app code match the Kaggle GPU numbers from A3 exactly (0.893, 88.1%, 0.093), so the model behaves the same in production code.
- **No calibration is needed in the app.** The raw cosine from the fine-tuned model is already on the score scale (raw MAE 0.098 vs 0.211 for MiniLM). The app shows raw similarity, so this is the improvement users actually see.
- **The cost is latency:** about 154 ms per resume–JD pair on CPU, against 24 ms. That's 6× slower, but it's small next to the two Groq LLM calls in the same request, which take seconds. It's a trade worth making for this endpoint.
- **The memory cost** is a 438 MB model loaded next to MiniLM. That matters for free-tier hosting, which often has about 512 MB of RAM, so it's revisited in B7. Options there: quantise, or fine-tune MiniLM the same way.

**Design choice:** only the resume ↔ JD similarity uses the fine-tuned model. Skill validation (a skill vs a project description) stays on MiniLM. Its 0.6 threshold was tuned for MiniLM, and the fine-tuned model was trained on whole resume–JD pairs, not short skill phrases. If the fine-tuned model can't load, the API falls back to MiniLM and `/api/v1/health` reports which matcher is active.

**Limitation:** mpnet reads at most 384 tokens (about 1,500–2,000 characters). The test texts are about 500 characters, but real resumes are often 3,000+, so the end of a long resume is cut off. Chunking the resume and averaging the chunks is a possible follow-up.

## Bugs on the way
- **Training froze at epoch 4.7 when run on 2 GPUs.** Kaggle's T4 x2 makes the trainer use `DataParallel`. Fix: `CUDA_VISIBLE_DEVICES=0` at the top of the notebook. On one GPU, all 6 epochs took 30 seconds.

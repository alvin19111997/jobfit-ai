# JobFit AI: AI Resume Matcher, Tailor and Job Agent

[![CI](https://github.com/alvin19111997/jobfit-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/alvin19111997/jobfit-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-88%20passing-brightgreen)

**Upload your resume and paste a job link. JobFit AI scores your fit with a fine-tuned matching model, shows exactly what's missing, writes tailored bullets using only facts from your real resume (and checks every one), and runs an agent that prepares the application for your approval.**

FastAPI · Streamlit · sentence-transformers (fine-tuned) · spaCy · Groq · Supabase (Postgres, pgvector, auth) · Docker · GitHub Actions

<!-- Demo GIF: record ~20 s with ScreenToGif (Agent run -> step trace -> Applications -> Approve),
     save as docs/images/demo.gif, then remove these comment markers:
![JobFit AI agent demo](docs/images/demo.gif)
-->

## Results at a glance

| What | Result |
|---|---|
| **Fit-label accuracy** (held-out test set) | **50% → 88%** after fine-tuning (vs the course model) |
| **Score error (MAE)** | **0.187 → 0.093**, halved |
| **Ranking quality (Spearman)** | **0.594 → 0.893** |
| **Precision of verified bullets** | **5/5 (100%)**: every bullet marked ✅ was truly backed by the resume |
| **Claim checker agreement with a human** | **18/19 (95%)** |
| **Tests / CI** | 88 tests, lint and Docker builds on every push |

## The problem

Applying for a job takes 30–60 minutes: judging fit, finding keyword gaps, rewriting bullets, writing a cover letter. Typical AI resume tools have three problems:

1. **Untested scores.** They show a number but never measure whether it agrees with real fit judgements.
2. **Black boxes.** No evidence for why you match or don't.
3. **Hallucinations.** LLM-written bullets invent experience you don't have.

**JobFit AI** addresses all three: the matcher is fine-tuned and evaluated on labelled resume–job pairs, every score comes with matched and missing skills, every generated bullet cites the resume text it came from and is checked by rules plus a second model, and a human approves every application.

## Features

| Feature | What it does |
| --- | --- |
| **ATS analysis** | Parses PDF/DOCX resumes; scores formatting, keywords, content, skill validation and ATS compatibility, with LLM feedback |
| **Fine-tuned matcher** | `all-mpnet-base-v2` fine-tuned on resume–job pairs; evaluated against two base models on a held-out set |
| **Job ingestion** | Paste text or a job URL (Greenhouse, Lever, company pages). SSRF-safe fetching, main-text extraction, prompt-injection defence, closed-job detection |
| **Skills gap** | Matched, missing and fuzzy-matched skills with aliases (`k8s` → `kubernetes`) and qualifier handling ("basic SQL" = SQL) |
| **Grounded tailoring (RAG)** | Resume chunks in pgvector; bullets written only from retrieved chunks, each with citations |
| **Claim checker** | Rules first (no citation, unknown chunk, skills-list-only), then a second LLM; only ✅ bullets can be copied |
| **Agent + approval gate** | One job link → fetch → score → tailor → save draft as `pending_approval`. Stops early on a weak match. Only the user can approve |
| **History + PDF reports** | Supabase auth, saved analyses, downloadable PDF report |

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI] --> API[FastAPI]
    API --> P[Resume parser<br/>pdfplumber, python-docx, spaCy]
    API --> J[Job ingestion<br/>httpx + trafilatura + LLM]
    API --> S[ATS scorer + JD matcher<br/>fine-tuned sentence-transformer, rapidfuzz]
    API --> T[Tailoring RAG<br/>+ claim checker]
    API --> A[Agent loop<br/>tool calling, max 8 steps]
    T --> V[(Supabase pgvector<br/>resume chunks)]
    T --> L[Groq LLM]
    J --> L
    A --> J
    A --> S
    A --> T
    A --> D[(Supabase Postgres<br/>analyses, applications)]
    API --> D
```

## How it works

### 1. Data and fine-tuning
- **Dataset:** 300 resume–job pairs with a fit label (low / medium / high) and a match score; **277** after cleaning (normalised labels, removed empty and duplicate rows, fixed out-of-range scores and label–score contradictions). See `evals/DATA_REPORT.md`.
- **Split:** 193 / 42 / 42, stratified by label, seed 42.
- **Training:** `CosineSimilarityLoss`, so the cosine similarity of a resume and a job embedding approaches their labelled score. Best epoch picked on validation Spearman (0.699 before → 0.867). Notebook: `notebooks/03_jobfit_finetune.ipynb`.

### 2. Match scoring
Keyword overlap (aliases, qualifiers, fuzzy matching) blended with semantic similarity from the fine-tuned model. All weights live in `backend/core/config.py`.

### 3. Grounded tailoring (RAG)
Resume → section chunks → embeddings in pgvector → for each missing must-have skill, retrieve the top 3 chunks → the LLM writes bullets that must cite chunk IDs → rules and a checker model verify each bullet against its sources.

The checker can be Groq (default) or, with `CLAIM_CHECKER=local`, my own fine-tuned **Qwen3-1.7B + LoRA** classifier from [bullet-checker](https://github.com/alvin19111997/bullet-checker) (91.7% accuracy, 95.3% precision of "backed" on a hand-written hard test set; free to run, no API calls). If the model files are missing, JobFit falls back to Groq.

### 4. Agent with a human approval gate
A custom tool-calling loop (~100 lines, no framework). The model only **chooses** the next tool; **code enforces** everything that matters:
- ids must come from this run, and the order (score → tailor → save) is checked;
- a match below `MIN_MATCH` stops the run after scoring;
- at most 8 steps, stop on the first error, every step logged with latency;
- only claim-checked bullets reach a draft, saved as `pending_approval`; only the owner can approve or reject.

`MIN_MATCH` was **calibrated on real jobs**, not guessed: a QA-style role scored 17.5%, a senior ML role 27.1%, a matching Data Scientist role 34–37%, so the threshold is 30%.

## Evaluation

**Matcher** (held-out test set, n = 42):

| Model | MAE ↓ | RMSE ↓ | Spearman ↑ | Label accuracy ↑ | Macro-F1 ↑ | CPU ms/pair |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (course app) | 0.187 | 0.232 | 0.594 | 50.0% | 0.506 | 24 |
| all-mpnet-base-v2 (base) | 0.179 | 0.215 | 0.610 | 59.5% | 0.588 | – |
| **jobfit-mpnet (fine-tuned)** | **0.093** | **0.114** | **0.893** | **88.1%** | **0.882** | 154 |

The same numbers reproduce through the app's own code on CPU. The cost is latency (24 → 154 ms per pair), small next to the LLM calls in the same request.

**Tailoring faithfulness** (19 bullets from real jobs, labelled by hand):

| Metric | Result |
|---|---|
| Precision of ✅ (marked backed and truly backed) | **5/5 (100%)** |
| Rules + checker agree with the human label | **18/19 (95%)** |
| Writer faithfulness before checking | 6/19 (32%) |

The writer still stretches facts, mostly turning a skills-list entry into a work claim. The verification layer catches this, and users only copy ✅ bullets.

Full details and caveats (small test set, one labeller): `evals/results.md`.

## Engineering notes: bugs found through real use

| Found | Fix |
|---|---|
| `.gitignore` line `models/` also hid `backend/models/`; it worked locally but CI failed | Anchored to `/models/`. CI caught it on its first run |
| The claim checker lost verdicts: bullets were sent with the wrong indices | Renumber 0..n-1 and map back; test added |
| The small controller model quit after a passing score | Code knows the pipeline's next step and nudges the model (max 2) |
| A double click started two agent runs | Button lock in the UI, plus 409 for a second concurrent run |
| "basic SQL" reported missing when the CV lists SQL | Qualifier stripping and whole-term containment, with guards for tiny terms |
| Two concurrent tailor runs hit a 409 in Supabase | Real upsert plus pruning of leftover chunk ids |
| Job boards like Naukri stall scrapers | Fail fast with a "paste the text" hint |

## Tech stack and why

| Tool | Why |
| --- | --- |
| FastAPI + Pydantic | Typed API; validates every LLM JSON reply (one corrective retry) |
| sentence-transformers | Embeddings that can be fine-tuned on my own labelled pairs |
| spaCy + rapidfuzz | Fast skill extraction and fuzzy keyword matching |
| Groq (`gpt-oss-120b`, `gpt-oss-20b`) | Fast inference with OpenAI-compatible tool calling; the small model checks claims and drives the agent |
| Supabase (Postgres + pgvector + auth) | One service for users, data, vector search and row-level security |
| Streamlit | Quick Python UI |
| WeasyPrint | HTML → PDF reports |
| Docker + GitHub Actions | Reproducible images; lint, tests and image builds on every push |

## Run it

**Windows, one click:** after setup, double-click `Start JobFit.bat` (and `Stop JobFit.bat`).

**Docker:**
```bash
git clone https://github.com/alvin19111997/jobfit-ai && cd jobfit-ai
cp .env.example .env      # add your Groq and Supabase keys
docker compose up --build # API :8000, UI :8501
```

**Without Docker:**
```bash
python -m venv venv && venv\Scripts\activate      # or: source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m spacy download en_core_web_md
uvicorn backend.main:app --reload                  # terminal 1
streamlit run frontend/streamlit_app.py            # terminal 2
```

Run the SQL files in `backend/database/migrations/` once in Supabase (SQL Editor). Tests: `pytest` · Lint: `ruff check backend tests` · Evaluation: `python evals/run_eval.py`.

The fine-tuned model (~440 MB) is not in git. Train it with the notebook, or run without it: the backend falls back to MiniLM and says so in `/api/v1/health`. A Cloud Run deploy script is included (`scripts/deploy_backend.ps1`) but the project isn't hosted.

## Limitations and next steps

- The dataset is small (277 clean pairs) and synthetic; the 88% has wide error bars (n = 42).
- Faithfulness was labelled by one person on 19 bullets from one CV.
- Some job sites block scraping; pasted text is the fallback.
- The local checker was trained on whole resumes; in JobFit it sees only the cited chunks. Its accuracy on JobFit's own bullets hasn't been measured yet.
- Next: hybrid BM25 + vector retrieval, a cross-encoder reranker, and more real labelled pairs.

## Credits

Built on the **AI Resume ATS** project from the Apna College AI Projects course ([course code](https://github.com/shradha-khapra/ai-resume-ats)): base parser, ATS scorer, feedback engine, Streamlit app and notebooks. JobFit AI adds the evaluated fine-tuned matcher, job ingestion, RAG tailoring with claim checking, the approval-gated agent, 88 tests, Docker and CI.

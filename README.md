# JobFit AI — AI Resume Matcher, Tailor and Job Agent

**Upload your resume and paste a job link. JobFit AI scores your fit with a fine-tuned matching model, tells you exactly what's missing, writes tailored bullets and a cover letter using only facts from your real resume, and runs an agent that prepares the application for your approval.**

> 🔗 Live demo: _add link_ · 📹 Demo GIF: _add_ · FastAPI · Streamlit · sentence-transformers · spaCy · Groq · Supabase (pgvector)

---

## The problem

Applying for jobs takes 30–60 minutes each: judging fit, finding keyword gaps, rewriting bullets, writing a cover letter. Typical AI resume tools have three problems:

1. **Untested scores.** They show a number but never measure whether it agrees with real fit judgements.
2. **Black boxes.** No evidence for why you match or don't.
3. **Hallucinations.** LLM-written bullets invent skills you don't have.

**JobFit AI** fixes all three: the matching model is fine-tuned and evaluated on labelled resume–job pairs, every score comes with matched and missing skills, every generated bullet cites the resume text it came from and is checked by a second model, and a human approves every application.

## Features

| Feature | What it does |
| --- | --- |
| **ATS analysis** | Parses PDF/DOCX resumes and scores formatting, keywords, content, skill validation and ATS compatibility, with LLM feedback |
| **Fine-tuned matcher** | Sentence-transformer fine-tuned on resume–job pairs with cosine-similarity loss; compared against base models on a held-out test set |
| **Job ingestion** | Paste text or a job URL; extracts must-have skills, nice-to-haves and seniority, with prompt-injection defence |
| **Skills gap** | Matched, missing and fuzzy-matched skills with aliases (e.g. `k8s` → `kubernetes`) |
| **Grounded tailoring (RAG)** | Resume chunks stored in pgvector; tailored bullets and a cover letter written only from retrieved chunks, each with citations |
| **Claim checker** | A second LLM pass flags any bullet not supported by its cited resume text |
| **Agent + approval** | One job link → fetch → analyse → tailor → save draft as `pending_approval`; stops early on poor fit |
| **History + PDF reports** | Supabase auth (email + Google), saved analyses, downloadable PDF report |

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI] --> API[FastAPI]
    API --> P[Resume parser<br/>pdfplumber, python-docx, spaCy]
    API --> J[Job ingestion<br/>httpx + trafilatura + Groq]
    API --> S[ATS scorer + JD matcher<br/>fine-tuned sentence-transformer, rapidfuzz]
    API --> T[Tailoring RAG<br/>+ claim checker]
    API --> A[Agent loop<br/>tool calling, max 8 steps]
    P --> V[(Supabase pgvector<br/>resume chunks)]
    T --> V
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
- **Dataset:** 300 resume–job pairs with a fit label (low / medium / high) and a match score.
- **Cleaning:** normalised 45 inconsistent labels, removed rows with missing text and duplicates, handled 4 out-of-range scores and 4 label–score contradictions. Details in `evals/DATA_REPORT.md`.
- **Split:** 70 / 15 / 15, stratified by label, fixed seed.
- **Fine-tuning:** `all-mpnet-base-v2` with `CosineSimilarityLoss`, so that the cosine similarity of a resume and a job embedding approaches their labelled match score. The best checkpoint is chosen on the validation set.

### 2. Match scoring
`match = 0.6 × keyword overlap + 0.4 × semantic similarity` (weights in config). Keyword overlap uses alias normalisation and fuzzy matching; semantic similarity uses the fine-tuned model.

### 3. Grounded tailoring (RAG)
Resume → section-aware chunks → embeddings in pgvector → for each required skill, retrieve the top-3 chunks → the LLM writes bullets that must cite chunk IDs → a claim checker verifies each bullet against its sources.

### 4. Agent
A custom tool-calling loop (no framework): the model picks a tool, code runs it, and the result goes back to the model. Guardrails: max 8 steps, early stop on low match, every step logged, and the agent can only save drafts. A human approves.

## Evaluation

Held-out test set from the course dataset.

| Model | MAE ↓ | RMSE ↓ | Spearman ↑ | Label accuracy ↑ |
| --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 (course app default) | | | | |
| all-mpnet-base-v2 (base) | | | | |
| **Fine-tuned mpnet (JobFit)** | | | | |

| Tailoring metric | Result |
| --- | --- |
| Bullets fully supported by the resume (manual check of 20) | |
| Bullets flagged by the claim checker | |
| Avg / P95 agent run time | |

## Tech stack and why

| Tool | Why |
| --- | --- |
| FastAPI + Pydantic | Typed API, automatic docs, validates LLM JSON |
| sentence-transformers | Strong embeddings that can be fine-tuned on our own pairs |
| spaCy + rapidfuzz | Fast entity/skill extraction and fuzzy keyword matching |
| Groq (Llama) | Very fast inference with OpenAI-compatible tool calling |
| Supabase (Postgres + pgvector + auth) | One service for users, data and vector search |
| Streamlit | Quick Python UI |
| WeasyPrint | HTML → PDF reports |
| Docker + GitHub Actions | Reproducible builds and tests on every push |

## Run locally

```bash
git clone https://github.com/<you>/jobfit-ai && cd jobfit-ai
cp .env.example .env    # Groq + Supabase keys
docker compose up       # API :8000, UI :8501
```

Without Docker: `pip install -r requirements.txt`, `python -m spacy download en_core_web_md`, then `uvicorn backend.main:app --reload` and `streamlit run frontend/streamlit_app.py`.

Tests: `pytest -q` · Evaluation: `python evals/run_eval.py`

## Limitations and next steps

- The dataset is small (about 280 clean pairs) and synthetic, so scores need validating on real postings.
- Some job sites block scraping; pasted text is the fallback.
- Next: hybrid BM25 + vector retrieval, a cross-encoder reranker, and more labelled real-world pairs.

## Credits

Built on the **AI Resume ATS** project from the Apna College AI Projects course ([course code](https://github.com/shradha-khapra/ai-resume-ats); course README kept in `docs/COURSE_README.md`) (base parser, ATS scorer, feedback engine, Streamlit app and notebooks). JobFit AI adds the evaluated fine-tuned matcher in the app, job ingestion, RAG tailoring with claim checking, the approval-gated agent, tests, Docker and CI.

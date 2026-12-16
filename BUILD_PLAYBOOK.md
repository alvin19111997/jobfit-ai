# JobFit AI — Build Playbook

Your step-by-step guide to building Project 2 systematically.

**Plan:** first rebuild the Apna College **AI Resume ATS** project exactly as taught (Phase A), then add the upgrades that make it yours and set you apart from other students who built the same course project (Phase B).

**Dates:** Mon 15 Dec – Sun 28 Dec 2026. Phase A: 15–18 Dec. Phase B: 19–28 Dec.

**Sources:**
- Course code: https://github.com/shradha-khapra/ai-resume-ats
- Course dataset: 300 resume–job pairs (`resume_text`, `job_description`, `match_label`, `match_score`) from the course Google Sheet

---

## Part A — Which tool for what

| Situation | Use |
| --- | --- |
| Watching how a feature is built | **Course videos** (Phase A) |
| Writing, running, testing code | **Claude Code**, opened inside your project folder |
| Understanding a concept (embeddings, fine-tuning, RAG, agents) | **Claude chat** (a Claude Project called "JobFit AI") |
| A bug you don't understand after one fix attempt | **Claude chat**: paste the error + the file |
| Interview practice | **Claude chat**, or Gemini Live for voice |

**Golden rule:** videos show, Claude Code builds, Claude chat teaches, you decide and review.

---

## Part B — The routine for EVERY coding session

1. Open a terminal in the project folder and start Claude Code.
2. Paste:

   ```
   Read CLAUDE.md, BUILD_PLAYBOOK.md and docs/LEARNING_LOG.md.
   We are on Step <ID>: <step name>.
   Give me your plan first. Don't write code until I say "go".
   ```

3. Read the plan and ask "why?" about anything unclear, then say **go**. Use plan mode for steps B3–B5.
4. Run the **Done check** yourself.
5. Read the new `docs/LEARNING_LOG.md` section. Ask about anything you can't explain out loud.
6. Commit and push.
7. `/clear` before the next step. One step per session.

**If something breaks:** `Explain the cause first, then propose the smallest fix. Don't change unrelated files.`

---

## Phase A — Rebuild the course project (15–18 Dec)

### Step A0 — Setup (you, 1 hour)

- [ ] Create a new public GitHub repo `jobfit-ai`. Copy the course code into it (not a fork), plus this starter kit: `CLAUDE.md`, `BUILD_PLAYBOOK.md`, `docs/`, `.env.example`. Keep this README; put the course README in `docs/COURSE_README.md`. Credit the course in the README.
- [ ] Move `jupyter notebooks/` to `notebooks/`. Put the dataset in `data/raw/resume_jd_pairs.xlsx` (add `data/` to `.gitignore` if you prefer not to publish it).
- [ ] Create accounts and keys: Groq API key, Supabase project (URL, service key, anon key). Copy `.env.example` to `.env` and fill it in. Never commit `.env` or `secrets.toml`.
- [ ] `python -m venv venv`, `pip install -r requirements.txt`, `python -m spacy download en_core_web_md`.
- [ ] Commit: `chore: course base + JobFit starter kit`

### Step A1 — Run it and map the architecture (15 Dec)

Watch: *Project Demo & Features*, *Project Tech Stack*, *System Design of Project*, *FastAPI Fundamentals*, *Project & Env Setup*, *Supabase DB Setup*.

```
Step A1: Do not change any code.
Help me run the backend and frontend locally and fix only setup errors.
Then write docs/ARCHITECTURE.md: a mermaid diagram of the components, the request flow for
POST /analyze-resume from upload to response, what each file in backend/services does in one line,
the database tables, and how the final ATS score is calculated (every weight and sub-score).
```

**Done check:** you upload your own resume + a real job description and see a score.
**You do:** explain the score formula from `ARCHITECTURE.md` out loud without looking.
**Commit:** `docs: architecture map of the course base`

### Step A2 — Data cleaning and EDA (16 Dec)

Watch: notebook 01 videos (EDA & data prep). Run `notebooks/01_EDA_and_DATA_prep.ipynb` yourself.

Known problems in this dataset (300 rows) to find and fix:

- 45 labels with inconsistent case (`High`, `HIGH`, `MEDIUM`…) → lowercase and strip
- 4 missing resume texts and 3 missing job descriptions → drop
- 3 fully duplicated rows, 6 duplicated resume–job pairs → drop
- 4 scores outside 0–1 (from −0.39 to 1.32) → clip or drop (decide and justify)
- 4 rows labelled `high` with score below 0.5 → label noise; decide: drop, or trust the score

```
Step A2: Review my notebook 01. Check that the cleaning handles every problem listed in
BUILD_PLAYBOOK.md Step A2, then save data/processed/cleaned_pairs.csv and a fixed
train/val/test split (70/15/15, stratified by label, seed 42) to data/processed/.
Write a short data report in evals/DATA_REPORT.md: rows before/after each cleaning step and why.
```

**Done check:** `DATA_REPORT.md` shows each cleaning step with counts.
**You do:** decide how to treat the 4 contradictory rows. This is a real interview question ("how did you handle label noise?").
**Commit:** `data: cleaned dataset, fixed splits and data report`

### Step A3 — Embeddings and fine-tuning (17 Dec)

Watch: notebook 02 and 03 videos. Run both on a Kaggle GPU.

```
Step A3: Review notebooks 02 and 03 so they use data/processed splits (same seed), and save
the fine-tuned model to models/finetuned-matcher. Report on the TEST set for:
base all-MiniLM-L6-v2 (what the app uses), base all-mpnet-base-v2, and fine-tuned mpnet:
MAE, RMSE, Spearman correlation with match_score, and label accuracy using score cut-offs
chosen on the validation set. Save the table to evals/results.md.
```

**Done check:** a table with 3 models × 4 metrics in `evals/results.md`.
**You do:** explain why fine-tuning on ~200 pairs can overfit, and how the validation set protects you.
**Commit:** `ml: fine-tuned matcher with baseline comparison`

### Step A4 — Finish the course features (18 Dec)

Watch the remaining Phase 2 videos (semantic matching, ATS scoring engine, feedback, recommendations, PDF logic, API routes, Streamlit integration). Compare with your copy and make sure everything works.

**Done check:** every course feature works end to end, including history and PDF export.
**Commit:** `feat: course feature set complete`

---

## Phase B — JobFit upgrades (19–28 Dec)

### Step B1 — Clean up and add tests (19 Dec)

```
Step B1: Make the course code production-ready without changing behaviour:
fix duplicate imports and unused code, move magic numbers (weights, thresholds) into
backend/core/config.py, add type hints where missing, add ruff config, and add pytest tests for
utils/matching.py, services/jd_matcher.py and the ATS score calculation, mocking Groq and Supabase.
Create backend/services/llm.py: one wrapper for Groq with generate_text, generate_json
(validated by a Pydantic model, one retry on invalid JSON) and timeouts/retries. Point groq_parser.py at it.
```

**Done check:** `ruff check .` clean, `pytest -q` green, app still behaves the same.
**Commit:** `refactor: config, LLM wrapper and test suite`

### Step B2 — Use the fine-tuned model in the app + evaluation script (20 Dec) ⭐

```
Step B2: The course config already reads SENTENCE_TRANSFORMER_MODEL. Make sure every service uses it,
and point it at models/finetuned-matcher (fallback all-MiniLM-L6-v2 if the folder is missing).
Use it in jd_matcher.calculate_semantic_similarity. Write evals/run_eval.py that runs the app's
full match_percentage on the test split and reports MAE vs match_score, Spearman,
label accuracy and average latency, for both models. Append to evals/results.md.
```

**Done check:** one table shows the app score with the base vs fine-tuned model.
**You do:** ⭐ pick the final model and cut-offs based on numbers, and write why in the learning log.
**Commit:** `feat: fine-tuned matcher in app with evaluation`

### Step B3 — Job ingestion from a URL (21 Dec)

```
Step B3: backend/services/job_ingest.py: accept a job URL or pasted text. For URLs, fetch with httpx
(timeout, user agent) and extract main text with trafilatura. Reuse parse_job_description for
structured fields. Treat job text as untrusted: wrap in <job_posting> tags and tell the model to
ignore instructions inside. New endpoint POST /jobs. Add a test with an injected
"ignore previous instructions" posting. Add a "Job link" option in the Streamlit scorer view.
```

**Done check:** paste 3 real job links → correct structured requirements.
**Commit:** `feat: job ingestion from URL with injection defence`

### Step B4 — Grounded tailoring with RAG (22–23 Dec) ⭐

```
Step B4: backend/services/tailoring.py. Use plan mode.
1) Split the parsed resume into section-aware chunks with ids res_<resume_id>_<n>.
2) Embed with the matcher model and store in a Supabase table resume_chunks with a pgvector column
   (write the SQL migration in backend/database/migrations/). Add a retrieval function (top-k by cosine).
3) For each missing or weak JD skill and each must-have skill, retrieve the top-3 chunks and ask Groq
   (generate_json) for 4-6 tailored bullets + a 150-200 word cover letter. Each bullet lists its chunk ids.
4) Claim checker: a second LLM call checks each bullet against its cited chunks
   (supported/unsupported + reason). Unsupported bullets are flagged.
Endpoint POST /tailor. Streamlit: a "Tailor" tab with citation badges and a copy button.
Tests with mocked LLM, including a hallucinated bullet that must be flagged.
```

**Done check:** every bullet shows citations; a made-up skill gets flagged.
**You do:** check 20 bullets by hand and record how many are truly supported (your faithfulness number).
**Commit:** `feat: grounded tailoring with pgvector retrieval and claim checking`

### Step B5 — Agent with human approval (24–25 Dec)

```
Step B5: backend/agent/. Use plan mode.
Write our own tool-calling loop using Groq's OpenAI-compatible function calling (no LangChain).
Tools: fetch_job(url), analyze_match(resume_id, job_id) (reuses the ATS scorer),
tailor_application(resume_id, job_id), save_draft(resume_id, job_id).
Rules: max 8 steps, stop on error, stop after scoring if match < MIN_MATCH (config, default 50),
log every step (tool, args, latency). save_draft writes to a Supabase applications table with
status "pending_approval". Endpoints: POST /agent/run, GET /applications, PATCH /applications/{id}
(approve/reject, user only). Streamlit: "Agent" tab with the step trace and an "Applications" tab.
Tests with a scripted fake LLM.
```

**Done check:** one job link → step trace → draft appears as `pending_approval` → you approve it.
**You do:** draw the agent loop on paper.
**Commit:** `feat: tool-calling agent with human approval gate`

### Step B6 — Docker + CI (26 Dec)

```
Step B6: Dockerfile for backend (spaCy model and sentence-transformer downloaded at build time,
WeasyPrint system libraries installed), Dockerfile for frontend, docker-compose.yml for both,
and .github/workflows/ci.yml running ruff and pytest on every push.
```

**Done check:** `docker compose up` works · green CI tick on GitHub.
**Commit:** `chore: docker and CI`

### Step B7 — Deploy + README (27–28 Dec)

```
Step B7: Help me deploy: backend on Render (Docker), frontend on Streamlit Community Cloud.
Then update README.md: results table from evals/results.md, live links, demo GIF placeholder.
```

**You do:** record a 60-second demo GIF, fill in `docs/INTERVIEW_GUIDE.md` with your real numbers and stories, and post on LinkedIn.
**Commit:** `docs: results, demo and links`

---

## Part D — Interview prep (Claude chat, 20 min a day from 29 Dec)

Upload `README.md`, `docs/ARCHITECTURE.md`, `docs/INTERVIEW_GUIDE.md` and `docs/LEARNING_LOG.md` to a Claude Project and paste:

```
You are a senior AI engineer interviewing me about my project JobFit AI.
Ask one question at a time: architecture, data cleaning, fine-tuning, evaluation numbers,
RAG, the agent loop, failures I fixed, scaling. After each answer, score me 1-5,
say what was missing, and give a better 2-sentence answer.
```

# JobFit AI: Architecture of the course base (Step A1)

This maps the code as copied from the Apna College course (`shradha-khapra/ai-resume-ats`). Nothing has been changed yet. Line references are to files in this repo.

## 1. Components

```mermaid
flowchart LR
    U[User in browser] --> FE[Streamlit frontend<br/>frontend/streamlit_app.py]
    FE -- sign up / sign in --> SA[Supabase Auth]
    SA -- JWT access token --> FE
    FE -- "POST /api/v1/analyze-resume<br/>Bearer JWT + file + JD" --> API[FastAPI backend<br/>backend/main.py]
    API --> AUTH[auth.py<br/>verify JWT via JWKS or HS256]
    API --> PARSE[resume_parser.py<br/>PDF/DOCX to text]
    API --> AN[resume_analyzer.py<br/>orchestrator]
    AN --> GROQ[groq_parser.py<br/>Groq Llama 3.3 70B<br/>text to JSON]
    AN --> JD[jd_matcher.py<br/>keywords + embeddings]
    AN --> SC[ats_scorer.py<br/>5 sub-scores + final score]
    AN --> FB[feedback_engine.py<br/>issues + fixes]
    JD --> EMB[(all-MiniLM-L6-v2<br/>loaded once at startup)]
    SC --> EMB
    JD --> NLP[(spaCy en_core_web_md<br/>loaded once at startup)]
    API --> DB[(Supabase Postgres<br/>table: analyses)]
    API --> PDF[report_generator.py + pdf_export.py<br/>Jinja2 HTML to WeasyPrint PDF]
```

Two models are loaded once in the FastAPI `lifespan` (`backend/main.py`) and kept on `app.state`, so requests don't reload them:
- **spaCy `en_core_web_md`**: noun chunks and entities for the skills gap.
- **SentenceTransformer `all-MiniLM-L6-v2`**: 384-dim embeddings for semantic similarity and skill validation. It is set by `SENTENCE_TRANSFORMER_MODEL` in `.env`. The course's fine-tuned model is **not** used by the app (Step B2 fixes that).

## 2. Request flow: `POST /api/v1/analyze-resume`

1. **Frontend** (`frontend/views/scorer.py` → `frontend/services/api_client.py`): the user uploads a resume and pastes or uploads a JD. The client sends multipart form data with header `Authorization: Bearer <Supabase access token>` to `http://localhost:8000` (or `st.secrets["backend"]["url"]`).
2. **Auth** (`backend/api/auth.py`, `get_current_user`): reads the Bearer token. If it is signed with ES256/RS256, the key is fetched from `SUPABASE_URL/auth/v1/.well-known/jwks.json`. If it is signed with HS256, `SUPABASE_JWT_SECRET` is used. It checks `audience='authenticated'` and returns `user_id` (the `sub` claim). A missing or invalid token gives a 401.
3. **File parsing** (`backend/services/resume_parser.py`, `parse_resume_file`): validates the extension, MIME type (python-magic) and 5 MB limit. PDFs go through pdfplumber with PyPDF2 as fallback, and hyperlinks are extracted too. DOCX goes through python-docx. Errors give a 422.
4. **Orchestration** (`backend/services/resume_analyzer.py`, `analyze_full_resume`):
   1. `parse_resume(text)`: **Groq LLM call 1** (`llama-3.3-70b-versatile`, temperature 0) turns the resume into JSON: skills, projects, experience (with `duration_months`), education, keywords, action_verbs and contact links. The JSON is cleaned of code fences and validated.
   2. `validate_skills_with_projects`: each skill is checked against each project and the experience text (see 4.4).
   3. If a JD was given: `parse_job_description(jd)` is **Groq LLM call 2**, giving keywords, required_skills and preferred_skills. Then `compare_resume_with_jd` runs (section 5).
   4. Grammar and location checks are **stubs**. `get_default_grammar_results()` and `get_default_location_results()` always return 0 errors and 0 penalty.
   5. `calculate_overall_score` (section 4).
   6. `analyze_issues` builds the detailed feedback (`IssueDetail` list) and `generate_issues_summary` builds the short list.
5. **Response** (`backend/api/routes.py`): packed into the `AnalysisResponse` Pydantic model (`backend/models/schemas.py`). Some fields are duplicated for backward compatibility (`ATS_score` and `ats_score`, `jd_match_analysis` and `jd_comparison`).
6. **Save** (`backend/database/supabase_db.py`, `save_analysis`): inserts a row into `analyses` through the Supabase REST API with the service-role key. This step is non-blocking, so a failure is only logged.
7. The frontend renders the score, the components, JD comparison, skill validation and feedback (`frontend/components/*`).

## 3. Files in `backend/services`, one line each

| File | What it does |
|---|---|
| `resume_parser.py` | Validates the upload and extracts plain text from PDF (pdfplumber, PyPDF2 fallback, plus hyperlinks) or DOCX. |
| `groq_parser.py` | Sends resume or JD text to Groq Llama 3.3 70B with a JSON-only prompt, then parses and validates the JSON. |
| `resume_analyzer.py` | Orchestrator: calls the parser, skill validation, JD matcher, scorer and feedback engine, and returns one dict. |
| `jd_matcher.py` | Resume vs JD: cosine similarity of embeddings, fuzzy keyword match, spaCy skills gap and match %. |
| `ats_scorer.py` | Skill validation plus the five sub-scores, the weighted final score, bonuses/penalties and an interpretation sentence. |
| `feedback_engine.py` | Rule-based issue detection (missing sections, weak bullets, unvalidated skills…) with severity, explanation and how to fix. |
| `recommendation_engine.py` | Builds prioritised recommendations. **Not called anywhere in the analyze flow** (dead code for now). |
| `report_generator.py` | Fills the Jinja2 templates in `backend/templates/` (summary, JD comparison, action items, quick actions) to HTML. |
| `pdf_export.py` | Renders those HTML pages with WeasyPrint and merges them into one PDF. Needs GTK/Pango on Windows. |

Helpers: `backend/utils/matching.py` (skill aliases like `sklearn → scikit-learn` plus rapidfuzz `token_sort_ratio` matching), `backend/utils/file_utils.py` (logging and the default stub results).

## 4. How the ATS score is calculated

### 4.1 Five sub-scores (raw points)

**Formatting, max 20** (`_calc_formatting_score`)
- Sections found by the LLM: experience +3, education +2, at least 3 skills +2, summary longer than 30 characters +1.5, projects +1.5 (up to 10).
- Bullet lines: 15 or more → 5, 10 → 4, 5 → 3, 3 → 2, 1 → 1.
- Sections filled (of 5): 4 or more → 5, 3 → 4, 2 → 3, 1 → 2.

**Keywords, max 25** (`_calc_keywords_score`)
- Resume keyword count: 20 → 10, 15 → 8, 10 → 6, 5 → 4, 3 → 2.
- Skill count: 15 → 10, 10 → 8, 7 → 6, 5 → 4, 3 → 2.
- With a JD, the share of JD keywords fuzzy-matched (≥80): 70% → 5, 50% → 4, 30% → 3, 20% → 2, 10% → 1. Without a JD: +3 if there are 10 or more keywords.

**Content, max 25** (`_calc_content_score`)
- Action verbs: 15 → 10, 10 → 8, 7 → 6, 5 → 4, 3 → 2.
- Quantified achievements (regex for `%`, `$`, `10k`, "N users/hours…", "increased by N"): 10 → 5, 7 → 4, 5 → 3, 3 → 2, 1 → 1.
- Grammar: `10 − penalty/2`. The grammar check is a stub, so **this is always a free 10**.

**Skill validation, max 15** (`validate_skills_with_projects`)
- A skill counts as validated if it appears as a substring of a project or the experience text. Otherwise it counts if the cosine similarity between the skill and that text (MiniLM) is at least 0.6.
- Score = (validated skills ÷ all skills) × 15.

**ATS compatibility, max 15** (`_calc_ats_compatibility_score`)
- Start at 15, minus the location penalty (stub, always 0).
- Box-drawing characters: more than 20 → −2, more than 10 → −1.
- Very short sections (experience or education under 20 characters, or fewer than 2 skills): 2 or more → −2, 1 → −1.
- +1 if experience exists and there are more than 5 skills. The result is clipped to 0–15.

### 4.2 Combine into a percentage (`calculate_overall_score`)

Each sub-score is turned into a percentage of its max:

```
skills_keywords% = 0.6 × keywords% + 0.4 × skill_validation%

base = 0.40 × skills_keywords%
     + 0.30 × content%
     + 0.15 × formatting%
     + 0.15 × ats_compatibility%
```

So the effective weights are keywords 24%, skill validation 16%, content 30%, formatting 15% and ATS compatibility 15%.

### 4.3 Bonuses and penalties

- Skill validation ≥ 90% → +2. ≥ 80% → +1.
- Grammar errors = 0 → +1. The check is a stub, so **this is always awarded**.
- With a JD, the share of JD keywords missing: over 70% → −15, over 50% → −10, over 30% → −5.

`final = clip(base + bonuses − penalties, 0, 100)`, rounded to 1 decimal. The interpretation bands are 90 excellent, 80 great, 70 good, 60 fair, 50 below average, and under 50 poor.

### 4.4 The JD match % (shown separately, not part of the ATS score)

`match% = (0.6 × matched JD keywords ÷ all JD keywords + 0.4 × cosine(resume, JD)) × 100`, clipped to 0–100. The text is truncated to 5,000 characters before embedding. **Semantic similarity is displayed but does not change the ATS score.** Only keyword overlap does.

## 5. Database

One table, `public.analyses` (created in A0):

| Column | Type | Notes |
|---|---|---|
| `id` | uuid | primary key, `gen_random_uuid()` |
| `user_id` | uuid | references `auth.users(id)`, cascade delete |
| `filename` | text | |
| `ats_score` | double precision | |
| `keyword_match` | double precision | JD match % |
| `missing_keywords` | jsonb | |
| `analysis_result` | jsonb | full result, used to rebuild history PDFs |
| `created_at` | timestamptz | index on `(user_id, created_at desc)` |

RLS is on, with a select policy so users read only their own rows. The backend writes with the **service-role key**, which bypasses RLS, so `delete_analysis` must filter on `user_id` itself (it does).

Endpoints: `POST /api/v1/analyze-resume`, `GET /api/v1/history`, `DELETE /api/v1/history/{id}`, `POST /api/v1/generate-pdf`, `GET /api/v1/history/{id}/pdf`, `GET /api/v1/health`. Every endpoint except health needs a JWT.

## 6. Weak spots found (inputs for Phase B)

1. **The fine-tuned model is never used.** The app runs base MiniLM (B2).
2. **Grammar and location are stubs** that always pass. That gives a free 10/25 content points plus a +1 bonus, so scores are inflated.
3. **Keyword overlap is counted twice**: in the keywords sub-score and again as the missing-keyword penalty. Semantic similarity counts zero times.
4. **No evaluation**: nobody has measured whether the score agrees with human labels (A3 and B2 add this).
5. **Two LLM calls per analysis** with no retry, timeout or cache. If Groq is down, the analysis fails with a 500 (B1 LLM wrapper).
6. `SCORE_WEIGHTS` in `config.py` is unused. The weights are hardcoded in `ats_scorer.py` (B1).
7. `SPACY_MODEL_SECONDARY` in `config.py` has a stray quote (`'"en_core_web_sm'`), so the fallback would crash (B1).
8. `ALLOWED_ORIGINS` lists only the course's deployed Streamlit URL. This doesn't break local use because Streamlit calls the API from the server, not the browser.
9. `recommendation_engine.py` is not wired in.
10. Resume text goes to a third-party LLM. That needs a privacy note in the README.

## 7. Step B5: the agent

```
POST /agent/run (resume + job link)
   └─ loop (max 8 steps, controller = gpt-oss-20b)
        model picks a tool ──► Toolbox checks ids + order ──► service runs ──► short result back to model
        fetch_job ─► analyze_match ─(match < MIN_MATCH? stop)─► tailor_application ─► save_draft
                                                                                    │
                                              applications table, status = pending_approval
                                                                                    │
                                      user: PATCH /applications/{id}  approved | rejected
```

- Stops: max steps, first tool error, low match, draft saved, or the model replies without a tool call.
- Each step is logged (`Agent step N: tool(args) ok=… …ms`) and returned as the trace.
- Only claim-checked bullets are saved; the cover letter is saved but marked "not claim-checked" in the UI.

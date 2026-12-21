import os
from pathlib import Path

# Load .env from the project root (two levels up from this file) explicitly —
# load_dotenv() with no args relies on caller-frame inspection that can fail
# silently under uvicorn reload, leaving env vars unset.
try:
    from dotenv import load_dotenv
    _ENV_PATH = Path(__file__).resolve().parents[2] / '.env'
    load_dotenv(_ENV_PATH)
except ImportError:
    pass

#api metadata
APP_TITLE='ATS RESUME ANALYZER API'
APP_VERSION='1.0.0'
APP_DESCRIPTION='analyse resumes against job description using nlp + ml'

ALLOWED_ORIGINS = [
    'https://appapppy-ktwxupi73vqhjzweksze9d.streamlit.app/'
]  

#file 
MAX_FILE_SIZE_MB=5
MAX_FILE_SIZE_BYTES=MAX_FILE_SIZE_MB*1024*1024

#Supported MIME types and their short names
SUPPORTED_MIME_TYPES = {
    'application/pdf': 'pdf',
    'application/msword': 'doc',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
}

SUPPORTED_EXTENSIONS = {'.pdf', '.doc', '.docx'}

SPACY_MODEL_PRIMARY="en_core_web_md" #better accuracy
SPACY_MODEL_SECONDARY='en_core_web_sm'
SENTENCE_TRANSFORMER_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

# Resume <-> JD matching uses our fine-tuned model (Step A3: test Spearman 0.893 vs 0.594 for MiniLM).
# A relative path is resolved from the project root. If it can't be loaded, main.py falls back to
# SENTENCE_TRANSFORMER_MODEL. Skill validation keeps MiniLM: its 0.6 threshold was tuned for MiniLM.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_jd_model = os.getenv("JD_MATCH_MODEL") or "models/jobfit-mpnet"
JD_MATCH_MODEL = str(PROJECT_ROOT / _jd_model) if (PROJECT_ROOT / _jd_model).exists() else _jd_model

# ── Scoring rules (Step B1: moved here from ats_scorer.py / jd_matcher.py, values unchanged) ──
# Maximum points per ATS sub-score.
SCORE_WEIGHTS = {
    "formatting": 20.0, "keywords": 25.0, "content": 25.0,
    "skill_validation": 15.0, "ats_compatibility": 15.0,
}
# Inside the "skills" part: keywords% vs skill-validation% (0.6 / 0.4).
SKILLS_KEYWORD_SHARE = 0.6
# How the sub-score percentages combine into the base score (sums to 1.0).
SCORE_BLEND = {"skills": 0.40, "content": 0.30, "formatting": 0.15, "ats_compatibility": 0.15}
# (validation % at least, bonus points), checked in order.
SKILL_VALIDATION_BONUSES = [(0.9, 2.0), (0.8, 1.0)]
GRAMMAR_CLEAN_BONUS = 1.0
# (share of JD keywords missing above, penalty points), checked in order.
MISSING_JD_KEYWORD_PENALTIES = [(0.7, 15.0), (0.5, 10.0), (0.3, 5.0)]
# Cosine similarity (MiniLM) needed to count a skill as shown in a project.
SKILL_VALIDATION_THRESHOLD = 0.6
# rapidfuzz token_sort_ratio needed to count two keywords as the same.
FUZZY_MATCH_THRESHOLD = 80
# A JD skill counts as covered by the resume above this fuzzy score (skills gap).
SKILLS_GAP_FUZZY_THRESHOLD = 75

# JD match % = keyword overlap x 0.6 + semantic similarity x 0.4
JD_KEYWORD_WEIGHT=0.6
JD_SEMANTIC_WEIGHT=0.4
# Characters of resume / JD text sent to the embedding model.
EMBED_MAX_CHARS = 5000

# ── LLM (Groq) ──
# The free Groq plan no longer includes Llama chat models (Step A1).
GROQ_MODEL       = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
LLM_TIMEOUT_S    = float(os.getenv("LLM_TIMEOUT_S", "45"))
LLM_MAX_RETRIES  = int(os.getenv("LLM_MAX_RETRIES", "3"))   # network / 429 / 5xx retries inside the SDK (honours Retry-After)
LLM_MAX_TOKENS   = 4096
# Claim checking runs on a smaller model: on the free Groq plan each model has its own ~8K tokens/minute
# budget, so splitting the calls keeps one tailoring run (4 LLM calls) under the limit.
GROQ_MODEL_CHECKER = os.getenv("GROQ_MODEL_CHECKER") or "openai/gpt-oss-20b"

# ── Local fine-tuned claim checker (Project 3: bullet-checker) ──
# CLAIM_CHECKER=groq (default) uses GROQ_MODEL_CHECKER; =local uses Qwen3 + a LoRA adapter on this machine.
CLAIM_CHECKER          = (os.getenv("CLAIM_CHECKER") or "groq").strip().lower()
LOCAL_CHECKER_BASE     = os.getenv("LOCAL_CHECKER_BASE") or "Qwen/Qwen3-1.7B"
_local_adapter         = os.getenv("LOCAL_CHECKER_ADAPTER") or "models/bullet-checker-qwen3-1.7b"
LOCAL_CHECKER_ADAPTER  = str(PROJECT_ROOT / _local_adapter) if not os.path.isabs(_local_adapter) else _local_adapter
LOCAL_CHECKER_MAX_LEN  = 640
# Bullets need P(backed) above this to count as supported. 0.5 = as evaluated; raise it for even fewer false "backed".
LOCAL_CHECKER_THRESHOLD = float(os.getenv("LOCAL_CHECKER_THRESHOLD") or 0.5)

# ── Agent (Step B5) ──
# The agent's controller only picks tools, so a small model is enough; it also keeps the 120b model's
# per-minute token budget free for parsing and writing.
GROQ_MODEL_AGENT = os.getenv("GROQ_MODEL_AGENT") or "openai/gpt-oss-20b"
AGENT_MAX_STEPS  = 8
MIN_MATCH        = float(os.getenv("MIN_MATCH") or 30)   # stop after scoring if JD match % is below this (calibrated, see LEARNING_LOG B5)

# ── Tailoring / RAG (Step B4) ──
TAILOR_TOP_K          = 3      # chunks retrieved per target skill
TAILOR_MAX_TARGETS    = 8      # JD skills we tailor towards per run
EMBEDDING_DIM         = 768    # all-mpnet-base-v2 / jobfit-mpnet; must match the pgvector column

SUPABASE_URL       = os.getenv('SUPABASE_URL', '')
SUPABASE_KEY       = os.getenv('SUPABASE_KEY', '')          # service_role — DB writes (bypasses RLS)
SUPABASE_ANON_KEY  = os.getenv('SUPABASE_ANON_KEY', '')     # public anon — frontend auth calls
SUPABASE_JWT_SECRET= os.getenv('SUPABASE_JWT_SECRET', '')   # used by backend to verify access tokens
GROQ_API_KEY       = os.getenv('GROQ_API_KEY', '')



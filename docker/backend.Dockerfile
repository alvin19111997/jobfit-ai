# JobFit AI backend: FastAPI + spaCy + sentence-transformers + WeasyPrint.
# Build from the project root:  docker compose build
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

# System libraries: WeasyPrint (Pango, HarfBuzz, fonts) for PDF export, libmagic for file-type checks,
# curl for the health check.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b libharfbuzz-subset0 libfontconfig1 fonts-dejavu-core \
        libmagic1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA and is ~2 GB bigger. Docker caches this layer.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Models downloaded at build time, so the container starts without internet and starts faster.
RUN python -m spacy download en_core_web_md \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY backend ./backend
# The fine-tuned matcher (Step A3, ~440 MB) is not in git. If models/jobfit-mpnet exists locally it is copied in;
# without it the backend falls back to MiniLM and says so in /api/v1/health.
COPY models ./models

# Run as a normal user, not root.
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fs http://localhost:8000/api/v1/health || exit 1
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

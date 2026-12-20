# JobFit AI frontend: Streamlit only (small image, no ML libraries).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-frontend.txt .
RUN pip install -r requirements-frontend.txt

COPY frontend ./frontend
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8501
CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

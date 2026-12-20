from fastapi.testclient import TestClient

import backend.main as main


def _client():
    # No `with TestClient(...)`: the lifespan (which loads ~600 MB of models) is skipped.
    main.app.state.nlp = object()
    main.app.state.embedder = object()
    main.app.state.matcher_name = "models/jobfit-mpnet"
    return TestClient(main.app)


def test_health_reports_models_and_matcher():
    body = _client().get("/api/v1/health").json()
    assert body["status"] == "healthy"
    assert body["jd_matcher"] == "models/jobfit-mpnet"


def test_analyze_requires_login():
    assert _client().post("/api/v1/analyze-resume").status_code == 401


def test_history_requires_login():
    assert _client().get("/api/v1/history").status_code == 401


def test_jobs_requires_login():
    assert _client().post("/api/v1/jobs", json={"text": "x"}).status_code == 401


def test_agent_and_applications_require_login():
    c = _client()
    assert c.post("/api/v1/agent/run").status_code == 401
    assert c.get("/api/v1/applications").status_code == 401
    assert c.patch("/api/v1/applications/abc", json={"status": "approved"}).status_code == 401

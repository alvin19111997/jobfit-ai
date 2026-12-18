import pytest

from backend.database import supabase_db


@pytest.mark.asyncio
async def test_save_analysis_is_skipped_without_credentials(monkeypatch):
    monkeypatch.setattr(supabase_db, "SUPABASE_URL", "")
    monkeypatch.setattr(supabase_db, "SUPABASE_KEY", "")
    assert await supabase_db.save_analysis("user-1", "cv.pdf", {"ats_score": 70}) is None


@pytest.mark.asyncio
async def test_save_analysis_posts_row_and_returns_id(monkeypatch):
    monkeypatch.setattr(supabase_db, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(supabase_db, "SUPABASE_KEY", "service-key")
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return [{"id": "abc-123"}]

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers, json):
            sent.update(url=url, json=json)
            return FakeResponse()

    monkeypatch.setattr(supabase_db.httpx, "AsyncClient", FakeClient)
    out = await supabase_db.save_analysis("user-1", "cv.pdf", {"ats_score": 70, "keyword_match": 40})
    assert out == "abc-123"
    assert sent["url"] == "https://example.supabase.co/rest/v1/analyses"
    assert sent["json"]["user_id"] == "user-1" and sent["json"]["ats_score"] == 70

import json

import pytest

from backend.core import config
from backend.services import local_checker
from backend.services.tailoring import check_claims

CHUNKS = {
    "res_a_1": {"id": "res_a_1", "section": "experience", "content": "Built churn models in Python at Acme."},
    "res_a_2": {"id": "res_a_2", "section": "project", "content": "Bank marketing model with XGBoost, 84.5% accuracy."},
}
BULLETS = [
    {"text": "Built churn models in Python at Acme.", "chunk_ids": ["res_a_1"]},
    {"text": "Led a team of 10 building churn models.", "chunk_ids": ["res_a_1"]},
    {"text": "No evidence for this one.", "chunk_ids": []},
]


@pytest.fixture
def local_mode(monkeypatch):
    monkeypatch.setattr(config, "CLAIM_CHECKER", "local")
    monkeypatch.setattr(config, "LOCAL_CHECKER_THRESHOLD", 0.5)


def test_local_checker_scores_bullets_against_cited_chunks(local_mode, monkeypatch, fake_groq):
    seen = []

    def fake_prob(items):
        seen.extend(items)
        return [0.97, 0.08]

    monkeypatch.setattr(local_checker, "prob_backed", fake_prob)
    client = fake_groq()  # any Groq call would fail: there are no queued replies
    out = check_claims(BULLETS, CHUNKS)

    assert [(b["supported"], b["checked_by"]) for b in out] == [(True, "local"), (False, "local"), (False, "rule")]
    assert out[0]["confidence"] == 0.97 and "97% likely backed" in out[0]["reason"]
    assert "only 8% likely backed" in out[1]["reason"]
    assert seen == [(CHUNKS["res_a_1"]["content"], BULLETS[0]["text"]),
                    (CHUNKS["res_a_1"]["content"], BULLETS[1]["text"])]   # rule-flagged bullet never sent
    assert client.calls == []


def test_threshold_controls_strictness(local_mode, monkeypatch, fake_groq):
    monkeypatch.setattr(local_checker, "prob_backed", lambda items: [0.7] * len(items))
    fake_groq()
    assert check_claims(BULLETS[:1], CHUNKS)[0]["supported"] is True
    monkeypatch.setattr(config, "LOCAL_CHECKER_THRESHOLD", 0.9)
    assert check_claims(BULLETS[:1], CHUNKS)[0]["supported"] is False


def test_falls_back_to_groq_when_model_is_missing(local_mode, monkeypatch, fake_groq):
    def missing(items):
        raise local_checker.LocalCheckerUnavailable("No adapter")

    monkeypatch.setattr(local_checker, "prob_backed", missing)
    client = fake_groq(json.dumps({"verdicts": [{"index": 0, "supported": True, "reason": "in evidence"}]}))
    out = check_claims(BULLETS[:1], CHUNKS)
    assert out[0]["supported"] is True and out[0]["checked_by"] == "llm"
    assert len(client.calls) == 1


def test_groq_stays_the_default(monkeypatch, fake_groq):
    monkeypatch.setattr(config, "CLAIM_CHECKER", "groq")
    monkeypatch.setattr(local_checker, "prob_backed", lambda items: pytest.fail("local checker must not run"))
    fake_groq(json.dumps({"verdicts": [{"index": 0, "supported": False, "reason": "x"}]}))
    assert check_claims(BULLETS[:1], CHUNKS)[0]["checked_by"] == "llm"


def test_missing_adapter_raises_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(local_checker, "LOCAL_CHECKER_ADAPTER", str(tmp_path / "nope"))
    monkeypatch.setattr(local_checker, "_model", None)
    with pytest.raises(local_checker.LocalCheckerUnavailable):
        local_checker.prob_backed([("evidence", "bullet")])


def test_input_format_matches_training():
    assert local_checker.to_text("E", "B") == "Resume evidence:\nE\n\nBullet to check:\nB"


def test_unicode_hyphens_are_normalized():
    assert local_checker.to_text("resume\u2013job", "Fine\u2011tuned\u00a0model") == (
        "Resume evidence:\nresume-job\n\nBullet to check:\nFine-tuned model"
    )

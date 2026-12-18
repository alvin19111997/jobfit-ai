import json

import pytest

from backend.models.llm_schemas import ParsedJD, ParsedResume
from backend.services import groq_parser
from backend.services.llm import LLMError, generate_json, parse_json_text

GOOD_RESUME = json.dumps({"name": "A", "skills": ["Python"], "projects": [{"title": "P", "technologies": None}],
                          "experience": [{"job_title": "DS", "duration_months": "7"}], "phone": 9876543210})


def test_valid_json_needs_one_call(fake_groq):
    client = fake_groq(GOOD_RESUME)
    out = groq_parser.parse_resume("resume text")
    assert len(client.calls) == 1, "the course called Groq twice for every valid reply"
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert out["skills"] == ["Python"]


def test_invalid_then_valid_retries_once_with_error_in_prompt(fake_groq):
    client = fake_groq("sorry, here you go: {oops", GOOD_RESUME)
    out = generate_json("sys", "user", ParsedResume)
    assert len(client.calls) == 2
    assert "could not be used" in client.calls[1]["messages"][1]["content"]
    assert out.name == "A"


def test_invalid_twice_raises(fake_groq):
    fake_groq("nope", "still nope")
    with pytest.raises(LLMError):
        generate_json("sys", "user", ParsedJD)


def test_network_error_becomes_llm_error(fake_groq):
    fake_groq(TimeoutError("read timed out"))
    with pytest.raises(LLMError, match="Groq request failed"):
        generate_json("sys", "user", ParsedJD)


def test_resume_schema_fills_defaults_and_coerces(fake_groq):
    fake_groq(GOOD_RESUME)
    out = groq_parser.parse_resume("x")
    assert out["projects"][0]["technologies"] == []          # null -> []
    assert out["experience"][0]["duration_months"] == 7       # "7" -> 7
    assert out["phone"] == "9876543210"                       # number -> str
    assert out["education"] == [] and out["email"] is None   # missing -> defaults


def test_jd_schema_wrong_types_fall_back_to_defaults():
    jd = ParsedJD.model_validate({"required_skills": "Python, SQL", "keywords": ["LLM", None, " "], "job_title": None})
    assert jd.required_skills == [] and jd.keywords == ["LLM"] and jd.job_title == ""


def test_parse_json_text_handles_fences_and_rejects_lists():
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text("[1, 2]") is None
    assert parse_json_text("not json") is None

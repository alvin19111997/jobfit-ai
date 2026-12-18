import spacy

from backend.services.jd_matcher import (
    analyze_skills_gap,
    calculate_semantic_similarity,
    compare_resume_with_jd,
)


def test_semantic_similarity_is_clipped_to_unit_range(embedder):
    same = calculate_semantic_similarity("python sql pandas", "python sql pandas", embedder)
    other = calculate_semantic_similarity("python sql pandas", "cooking recipes garden", embedder)
    assert 0.99 <= same <= 1.0
    assert 0.0 <= other < same


def test_skills_gap_uses_llm_skill_list_not_noun_phrases():
    nlp = spacy.blank("en")
    gap = analyze_skills_gap(["Python", "SQL"], "We are on the 4th floor.", nlp, ["Python", "Docker", "FastAPI"])
    assert gap == ["docker", "fastapi"]
    assert "4th floor" not in gap


def test_compare_resume_with_jd_shape_and_weights(embedder):
    nlp = spacy.blank("en")
    out = compare_resume_with_jd(
        resume_text="python sql docker", resume_keywords=["Python", "SQL"], resume_skills=["Python", "SQL"],
        jd_text="python sql docker aws", jd_keywords=["Python", "SQL", "Docker", "AWS"],
        embedder=embedder, nlp=nlp, jd_skill_list=["Python", "Docker"],
    )
    assert set(out) >= {"match_percentage", "semantic_similarity", "matched_keywords", "missing_keywords", "skills_gap"}
    assert sorted(out["missing_keywords"]) == ["AWS", "Docker"]
    expected = (0.5 * 0.6 + out["semantic_similarity"] * 0.4) * 100
    assert abs(out["match_percentage"] - expected) < 0.2

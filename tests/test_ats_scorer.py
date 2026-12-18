import pytest
from fixtures import GRAMMAR, JD_KEYWORDS, LOCATION, PARSED_RESUME, RESUME_TEXT

from backend.services.ats_scorer import _mentions, calculate_overall_score, validate_skills_with_projects


@pytest.mark.parametrize(
    "skill,text,expected",
    [
        ("AR", "Portuguese Bank Marketing", False),   # the A4 bug: substring inside a word
        ("MA", "Machine learning", False),
        ("SQL", "MySQL database", False),
        ("Git", "GitHub profile", False),
        ("Python", "Built with Python and SQL", True),
        ("C++", "wrote C++ services", True),
        ("scikit-learn", "used Scikit-Learn models", True),
        ("AWS EC2", "Deployed on AWS EC2.", True),
        ("", "anything", False),
    ],
)
def test_mentions_whole_terms_only(skill, text, expected):
    assert _mentions(skill, text) is expected


def test_skill_validation_reads_project_technologies(embedder):
    projects = [{"title": "Bank Marketing", "description": "Predicted deposits", "technologies": ["Python", "Pandas"]}]
    out = validate_skills_with_projects(["Python", "Pandas", "AR", "Tableau"], projects, [], embedder, threshold=1.01)
    assert [v["skill"] for v in out["validated_skills"]] == ["Python", "Pandas"]
    assert out["unvalidated_skills"] == ["AR", "Tableau"]
    assert out["validation_score"] == pytest.approx(7.5)


def test_skill_validation_empty_skills(embedder):
    out = validate_skills_with_projects([], [], [], embedder)
    assert out["validation_score"] == 0.0 and out["validated_skills"] == []


SV = {"validation_percentage": 5 / 8, "validated_skills": [1] * 5, "validation_score": 5 / 8 * 15}


def _score(jd=None, grammar=GRAMMAR, sv=SV):
    return calculate_overall_score(
        RESUME_TEXT, PARSED_RESUME, PARSED_RESUME["skills"], PARSED_RESUME["keywords"],
        PARSED_RESUME["action_verbs"], sv, grammar, LOCATION, jd_keywords=jd,
    )


def test_overall_score_golden_values_unchanged_by_refactor():
    """Recorded BEFORE moving weights into config (Step B1). If these change, scoring changed."""
    no_jd, with_jd = _score(), _score(JD_KEYWORDS)
    assert no_jd["overall_score"] == 72.3
    assert with_jd["overall_score"] == 68.3
    assert (no_jd["formatting_score"], no_jd["keywords_score"], no_jd["content_score"]) == (17.0, 15.0, 16.0)
    assert with_jd["penalties"] == {"missing_jd_keywords": 5.0}
    assert no_jd["bonuses"] == {"perfect_grammar": 1.0}


def test_skill_validation_bonus_and_bounds():
    high = _score(sv={"validation_percentage": 0.95, "validated_skills": [1] * 8, "validation_score": 15.0})
    assert high["bonuses"]["excellent_skill_validation"] == 2.0
    assert 0.0 <= high["overall_score"] <= 100.0


def test_grammar_bonus_only_when_clean():
    dirty = _score(grammar={"total_errors": 3, "penalty_applied": 0.0})
    assert "perfect_grammar" not in dirty["bonuses"]
    assert dirty["overall_score"] == pytest.approx(_score()["overall_score"] - 1.0, abs=0.11)

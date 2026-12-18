from backend.utils.matching import fuzzy_match_keywords, normalize_skill


def test_normalize_skill_aliases_and_case():
    assert normalize_skill("  Sklearn ") == "scikit-learn"
    assert normalize_skill("K8s") == "kubernetes"
    assert normalize_skill("FastAPI") == "fastapi"


def test_fuzzy_match_exact_alias_and_missing():
    result = fuzzy_match_keywords(["Python", "sklearn", "Postgres"], ["python", "Scikit-Learn", "PostgreSQL", "Docker"])
    assert result["matched"] == ["PostgreSQL", "Scikit-Learn", "python"]
    assert result["missing"] == ["Docker"]


def test_fuzzy_match_tolerates_word_order_but_not_different_terms():
    result = fuzzy_match_keywords(["learning machine"], ["machine learning", "deep learning"])
    assert "machine learning" in result["matched"]
    assert "deep learning" in result["missing"]


def test_fuzzy_match_threshold_is_respected():
    assert fuzzy_match_keywords(["tensorflow"], ["tensorflow2"], threshold=99)["missing"] == ["tensorflow2"]
    assert fuzzy_match_keywords(["tensorflow"], ["tensorflow2"], threshold=80)["matched"] == ["tensorflow2"]

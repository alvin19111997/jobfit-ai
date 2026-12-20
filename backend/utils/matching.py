import re
from typing import Dict, List

from rapidfuzz import fuzz

SKILL_ALIASES: Dict[str, str] = {
    'reactjs':       'react',
    'react.js':      'react',
    'angularjs':     'angular',
    'vuejs':         'vue',
    'vue.js':        'vue',
    'nextjs':        'next.js',
    'nodejs':        'node.js',
    'node':          'node.js',
    'expressjs':     'express',
    'express.js':    'express',
    'springboot':    'spring boot',
    'golang':        'go',
    'ml':            'machine learning',
    'ai':            'artificial intelligence',
    'nlp':           'natural language processing',
    'cv':            'computer vision',
    'k8s':           'kubernetes',
    'sklearn':       'scikit-learn',
    'postgres':      'postgresql',
    'dotnet':        '.net',
    'tailwindcss':   'tailwind',
    'amazon web services': 'aws',
    'google cloud':  'gcp',
    'pyspark':       'spark',
    'huggingface':   'hugging face',
}


def normalize_skill(skill: str) -> str:
    cleaned = skill.strip().lower()
    return SKILL_ALIASES.get(cleaned, cleaned)


# Words that qualify a skill in a JD but don't change which skill it is ("basic SQL" is SQL).
QUALIFIERS = re.compile(
    r"^(?:basic|strong|solid|good|advanced|expert|excellent|working|hands-on|proven|deep|"
    r"proficiency (?:in|with)|experience (?:in|with)|knowledge of|familiarity with)\s+"
)


def _strip_qualifiers(skill: str) -> str:
    prev = None
    while prev != skill:
        prev, skill = skill, QUALIFIERS.sub("", skill).strip()
    return skill


def _contains_term(phrase: str, term: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9+#])", phrase) is not None


def _covered_by_resume(jd_canon: str, resume_canons) -> bool:
    """A short JD phrase is covered if it names a resume skill as a whole term: "basic SQL", "SQL queries".

    Only for phrases of up to 4 words and resume skills of 3+ characters, so long requirement sentences
    and tiny terms ("R", "Go") don't match by accident.
    """
    stripped = normalize_skill(_strip_qualifiers(jd_canon))
    if stripped in resume_canons:
        return True
    if len(jd_canon.split()) > 4:
        return False
    return any(len(rc) >= 3 and _contains_term(jd_canon, rc) for rc in resume_canons)


def fuzzy_match_keywords(
    resume_keywords: List[str],
    jd_keywords: List[str],
    threshold: int = 80,
) -> Dict[str, List[str]]:
    resume_normalized = {normalize_skill(kw): kw for kw in resume_keywords}
    jd_normalized     = {normalize_skill(kw): kw for kw in jd_keywords}

    matched_jd_originals = []
    missing_jd_originals = []

    for jd_canon, jd_original in jd_normalized.items():
        # 1. Exact canonical match
        if jd_canon in resume_normalized:
            matched_jd_originals.append(jd_original)
            continue

        # 2. Qualified or slightly longer phrase naming a resume skill (found live: "basic SQL" was "missing")
        if _covered_by_resume(jd_canon, resume_normalized):
            matched_jd_originals.append(jd_original)
            continue

        # 3. Fuzzy match against all resume canonical names
        best_score = 0
        for resume_canon in resume_normalized:
            score = fuzz.token_sort_ratio(jd_canon, resume_canon)
            best_score = max(best_score, score)

        if best_score >= threshold:
            matched_jd_originals.append(jd_original)
        else:
            missing_jd_originals.append(jd_original)

    return {
        'matched': sorted(matched_jd_originals),
        'missing': missing_jd_originals,
    }

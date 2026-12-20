"""Pydantic schemas for what the LLM must return (Step B1).

They are deliberately lenient: a missing or null field becomes its default, and a field of the
wrong type is replaced by the default instead of failing, which is what the course's
`_validate_resume_result` / `_validate_jd_result` did by hand.
"""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, field_validator


# List fields are typed List[Any] and cleaned in "after" validators, so one null item
# (e.g. ["LLM", null]) is dropped instead of failing the whole reply.
class _Lenient(BaseModel):
    model_config = ConfigDict(extra="allow")

    @field_validator("*", mode="before")
    @classmethod
    def _defaults_for_bad_values(cls, value: Any, info) -> Any:
        field = cls.model_fields[info.field_name]
        default = field.get_default(call_default_factory=True)
        if value is None:
            return default
        if isinstance(default, list) and not isinstance(value, list):
            return default
        if (isinstance(default, str) or default is None) and isinstance(value, (int, float)):
            return str(value)  # e.g. a phone number returned as a number
        return value


class Experience(_Lenient):
    job_title: str = ""
    company: str = ""
    start_date: str = ""
    end_date: str = ""
    duration_months: int = 0
    description: str = ""

    @field_validator("duration_months", mode="before")
    @classmethod
    def _int_months(cls, value: Any) -> int:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return 0


class Education(_Lenient):
    degree: str = ""
    institution: str = ""
    year: str = ""


class Project(_Lenient):
    title: str = ""
    description: str = ""
    technologies: List[Any] = []

    @field_validator("technologies", mode="after")
    @classmethod
    def _strings_only(cls, items: List[Any]) -> List[str]:
        return [str(i) for i in items if i is not None and str(i).strip()]


class ParsedResume(_Lenient):
    name: str = ""
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    professional_summary: str = ""
    skills: List[Any] = []
    experience: List[Any] = []
    education: List[Any] = []
    certifications: List[Any] = []
    projects: List[Any] = []
    action_verbs: List[Any] = []
    keywords: List[Any] = []

    @field_validator("experience", "education", "projects", mode="after")
    @classmethod
    def _normalise_entries(cls, items: List[Any], info) -> List[Any]:
        model = {"experience": Experience, "education": Education, "projects": Project}[info.field_name]
        # Keep non-dict entries as they were (downstream code skips them), normalise dicts.
        return [model.model_validate(i).model_dump() if isinstance(i, dict) else i for i in items]

    @field_validator("skills", "action_verbs", "keywords", mode="after")
    @classmethod
    def _strings_only(cls, items: List[Any]) -> List[str]:
        return [str(i) for i in items if i is not None and str(i).strip()]


class ParsedJD(_Lenient):
    job_title: str = ""
    required_skills: List[Any] = []
    preferred_skills: List[Any] = []
    experience_required: str = ""
    education_required: str = ""
    key_responsibilities: List[Any] = []
    keywords: List[Any] = []

    @field_validator("required_skills", "preferred_skills", "key_responsibilities", "keywords", mode="after")
    @classmethod
    def _strings_only(cls, items: List[Any]) -> List[str]:
        return [str(i) for i in items if i is not None and str(i).strip()]

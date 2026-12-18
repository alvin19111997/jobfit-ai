"""One place for every LLM call (Step B1).

- `generate_text`: plain completion.
- `generate_json`: JSON mode + Pydantic validation, with ONE corrective retry if the reply
  is not valid JSON or doesn't fit the schema.
- Timeouts and network/429/5xx retries are handled by the Groq SDK client (`timeout`, `max_retries`).

Why: the course called Groq directly from groq_parser.py with no timeout, and an inverted `if`
made every resume parse call Groq twice (Step B1 log).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from backend.core.config import GROQ_API_KEY, GROQ_MODEL, LLM_MAX_RETRIES, LLM_MAX_TOKENS, LLM_TIMEOUT_S

logger = logging.getLogger("ats_resume_scorer")

T = TypeVar("T", bound=BaseModel)

_client: Any = None


class LLMError(RuntimeError):
    """The LLM call failed or returned output we could not use."""


def get_client() -> Any:
    """Lazily create the Groq client (tests replace it with `set_client`)."""
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise LLMError("GROQ_API_KEY is not set")
        from groq import Groq

        _client = Groq(api_key=GROQ_API_KEY, timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES)
    return _client


def set_client(client: Any) -> None:
    """Inject a client (used by tests to mock Groq)."""
    global _client
    _client = client


def _complete(
    system: str, user: str, *, json_mode: bool, max_tokens: int, temperature: float, model: Optional[str] = None
) -> str:
    model = model or GROQ_MODEL
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        # Reasoning models spend output tokens on thinking; keep it short so the JSON isn't cut off.
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    try:
        response = get_client().chat.completions.create(**kwargs)
    except Exception as exc:  # network, auth, rate limit after SDK retries
        raise LLMError(f"Groq request failed: {exc}") from exc
    content = response.choices[0].message.content
    if not content:
        raise LLMError("Groq returned an empty response")
    return content.strip()


def generate_text(system: str, user: str, *, max_tokens: int = LLM_MAX_TOKENS, temperature: float = 0.0) -> str:
    return _complete(system, user, json_mode=False, max_tokens=max_tokens, temperature=temperature)


def parse_json_text(text: str) -> Optional[dict]:
    """Parse a JSON object, tolerating markdown fences. Returns None if it isn't a JSON object."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def generate_json(
    system: str,
    user: str,
    schema: type[T],
    *,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = 0.0,
    model: Optional[str] = None,
) -> T:
    """Ask for JSON, validate it with `schema`; on failure retry once with the error shown to the model."""
    raw = _complete(system, user, json_mode=True, max_tokens=max_tokens, temperature=temperature, model=model)
    error = _validate(raw, schema)
    if isinstance(error, BaseModel):
        return error

    logger.warning(f"LLM JSON invalid on first attempt ({error}); retrying once")
    retry_user = (
        f"Your previous reply could not be used: {error}\n"
        "Return ONLY one valid JSON object that follows the requested structure.\n\n" + user
    )
    raw = _complete(system, retry_user, json_mode=True, max_tokens=max_tokens, temperature=temperature, model=model)
    result = _validate(raw, schema)
    if isinstance(result, BaseModel):
        return result
    raise LLMError(f"LLM returned invalid JSON after retry: {result}. Start of reply: {raw[:300]!r}")


def _validate(raw: str, schema: type[T]) -> T | str:
    data = parse_json_text(raw)
    if data is None:
        return "not a JSON object"
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        return f"schema mismatch: {exc.errors()[:3]}"

"""Project 3 in JobFit: the fine-tuned claim checker (Qwen3 + LoRA classification head) running locally.

Trained in github.com/alvin19111997/bullet-checker on (resume evidence, bullet) pairs. On a hand-written hard
test set, Qwen3-1.7B + LoRA scored 91.7% accuracy and 95.3% precision of "backed", against 68.8% / 64.4% for
string rules. Switched on with CLAIM_CHECKER=local; the Groq checker stays the default.

The model is loaded once, lazily, so the app starts fast and nothing heavy is imported unless it's used.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from backend.core.config import LOCAL_CHECKER_ADAPTER, LOCAL_CHECKER_BASE, LOCAL_CHECKER_MAX_LEN

logger = logging.getLogger("ats_resume_scorer")

_lock = threading.Lock()
_model: Any = None
_tokenizer: Any = None


class LocalCheckerUnavailable(RuntimeError):
    pass


_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-", "\u00a0": " "})


def normalize(text: str) -> str:
    """The writer LLM often emits non-breaking hyphens (U+2011) that the checker never saw in training."""
    return text.translate(_DASHES)


def to_text(evidence: str, bullet: str) -> str:
    """Exactly the input format used in training (bullet-checker notebooks/train_lora.ipynb)."""
    return f"Resume evidence:\n{normalize(evidence)}\n\nBullet to check:\n{normalize(bullet)}"


def _load() -> tuple[Any, Any]:
    global _model, _tokenizer
    with _lock:
        if _model is not None:
            return _model, _tokenizer
        adapter = Path(LOCAL_CHECKER_ADAPTER)
        if not (adapter / "adapter_config.json").exists():
            raise LocalCheckerUnavailable(f"No adapter at {adapter} (set LOCAL_CHECKER_ADAPTER).")
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise LocalCheckerUnavailable(f"Missing package for the local checker: {exc.name}") from exc
        tok = AutoTokenizer.from_pretrained(str(adapter))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForSequenceClassification.from_pretrained(LOCAL_CHECKER_BASE, num_labels=2,
                                                                  dtype=torch.float32)
        base.config.pad_token_id = tok.pad_token_id
        model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload().eval()
        logger.info("Loaded local claim checker: base=%s adapter=%s", LOCAL_CHECKER_BASE, adapter.name)
        _model, _tokenizer = model, tok
        return model, tok


def prob_backed(items: list[tuple[str, str]]) -> list[float]:
    """P(backed) for each (evidence, bullet) pair. Raises LocalCheckerUnavailable if the model can't load."""
    if not items:
        return []
    model, tok = _load()
    import torch

    out: list[float] = []
    with torch.no_grad():
        for evidence, bullet in items:
            enc = tok(to_text(evidence, bullet), truncation=True, max_length=LOCAL_CHECKER_MAX_LEN,
                      return_tensors="pt")
            logits = model(**enc).logits.float()
            out.append(torch.softmax(logits, -1)[0, 1].item())
    return out

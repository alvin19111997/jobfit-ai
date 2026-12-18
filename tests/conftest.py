"""Shared test helpers. No test touches the network: Groq and Supabase are mocked."""

import hashlib
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("GROQ_API_KEY", "test-key-not-real")
os.environ.setdefault("SUPABASE_URL", "")
os.environ.setdefault("SUPABASE_KEY", "")


class FakeEmbedder:
    """Deterministic stand-in for SentenceTransformer: bag-of-words vectors, no model download."""

    max_seq_length = 256

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v if v.any() else np.ones(self.dim)

    def encode(self, texts, **_):
        if isinstance(texts, str):
            return self._vec(texts)
        return np.stack([self._vec(t) for t in texts])


@pytest.fixture(autouse=True)
def _keep_tests_out_of_the_app_log():
    """The app logger writes to backend/logs/ats_scorer.log. Tests must not add fake entries there."""
    app_logger = logging.getLogger("ats_resume_scorer")
    file_handlers = [h for h in app_logger.handlers if isinstance(h, logging.FileHandler)]
    for h in file_handlers:
        app_logger.removeHandler(h)
    yield
    for h in file_handlers:
        app_logger.addHandler(h)


@pytest.fixture
def embedder():
    return FakeEmbedder()


class FakeGroq:
    """Mimics groq.Groq().chat.completions.create and returns queued replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        msg = type("M", (), {"content": reply})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()


@pytest.fixture
def fake_groq():
    from backend.services import llm

    created = []

    from backend.services.groq_parser import clear_parse_cache

    clear_parse_cache()  # parse results are cached by text (Step B4); start every test clean

    def _make(*replies):
        client = FakeGroq(replies)
        llm.set_client(client)
        created.append(client)
        return client

    yield _make
    llm.set_client(None)

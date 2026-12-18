"""Step B4: where resume chunk embeddings live.

- `SupabaseChunkStore`: pgvector table `resume_chunks` + RPC `match_resume_chunks`
  (migration: backend/database/migrations/001_resume_chunks.sql). Used when Supabase is configured.
- `InMemoryChunkStore`: same interface in a dict, used for tests and when Supabase isn't available.

Both return chunks sorted by cosine similarity, best first.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

import httpx
import numpy as np

from backend.core.config import EMBEDDING_DIM, SUPABASE_KEY, SUPABASE_URL

logger = logging.getLogger("ats_resume_scorer")


class ChunkStore(Protocol):
    name: str

    def upsert(self, user_id: str, resume_id: str, chunks: list[dict], embeddings: np.ndarray) -> None: ...

    def top_k(self, resume_id: str, query_embedding: np.ndarray, k: int) -> list[dict]: ...


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v


class InMemoryChunkStore:
    name = "memory"

    def __init__(self) -> None:
        self._rows: dict[str, list[tuple[dict, np.ndarray]]] = {}

    def upsert(self, user_id: str, resume_id: str, chunks: list[dict], embeddings: np.ndarray) -> None:
        self._rows[resume_id] = [(dict(c), _unit(np.asarray(e, dtype=float))) for c, e in zip(chunks, embeddings)]

    def top_k(self, resume_id: str, query_embedding: np.ndarray, k: int) -> list[dict]:
        q = _unit(np.asarray(query_embedding, dtype=float))
        scored = [{**c, "similarity": float(np.dot(e, q))} for c, e in self._rows.get(resume_id, [])]
        return sorted(scored, key=lambda r: r["similarity"], reverse=True)[:k]


class SupabaseChunkStore:
    name = "supabase"

    def __init__(self, url: str = SUPABASE_URL, key: str = SUPABASE_KEY, client: httpx.Client | None = None):
        self.base = url.rstrip("/")
        self.headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.client = client or httpx.Client(timeout=20)

    def upsert(self, user_id: str, resume_id: str, chunks: list[dict], embeddings: np.ndarray) -> None:
        # True upsert (insert or update by id), then remove this resume's leftover chunks.
        # The first version did delete-then-insert, so two runs at once (e.g. a double-click) both
        # inserted the same ids and one got 409 Conflict.
        rows = [
            {"id": c["id"], "resume_id": resume_id, "user_id": user_id, "section": c["section"],
             "content": c["content"], "embedding": json.dumps([round(float(x), 6) for x in e])}
            for c, e in zip(chunks, embeddings)
        ]
        r = self.client.post(
            f"{self.base}/rest/v1/resume_chunks",
            headers={**self.headers, "Prefer": "resolution=merge-duplicates,return=minimal"},
            params={"on_conflict": "id"},
            json=rows,
        )
        r.raise_for_status()
        keep = ",".join(f'"{c["id"]}"' for c in chunks)
        r = self.client.delete(f"{self.base}/rest/v1/resume_chunks", headers=self.headers,
                               params={"resume_id": f"eq.{resume_id}", "id": f"not.in.({keep})"})
        r.raise_for_status()

    def top_k(self, resume_id: str, query_embedding: np.ndarray, k: int) -> list[dict]:
        payload = {"query_embedding": json.dumps([round(float(x), 6) for x in query_embedding]),
                   "p_resume_id": resume_id, "match_count": k}
        r = self.client.post(f"{self.base}/rest/v1/rpc/match_resume_chunks", headers=self.headers, json=payload)
        r.raise_for_status()
        return [{**row, "similarity": float(row["similarity"])} for row in r.json()]


_memory_store = InMemoryChunkStore()


def get_chunk_store(embedding_dim: int) -> ChunkStore:
    """Supabase when configured and the embedding size matches the pgvector column, else in-memory."""
    if SUPABASE_URL and SUPABASE_KEY and embedding_dim == EMBEDDING_DIM:
        return SupabaseChunkStore()
    if SUPABASE_URL and embedding_dim != EMBEDDING_DIM:
        logger.warning(f"Embedding size {embedding_dim} != {EMBEDDING_DIM}; using in-memory chunk store")
    return _memory_store

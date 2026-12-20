"""Step B5: application drafts (status pending_approval -> approved / rejected).

Supabase table `applications` (migration 002_applications.sql), with an in-memory store of the same
interface for tests and for running without Supabase.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional, Protocol

import httpx

from backend.core.config import SUPABASE_KEY, SUPABASE_URL

logger = logging.getLogger("ats_resume_scorer")

STATUSES = {"pending_approval", "approved", "rejected"}
DECISIONS = {"approved", "rejected"}


class ApplicationStore(Protocol):
    name: str

    def create(self, row: dict) -> dict: ...

    def list(self, user_id: str) -> list[dict]: ...

    def decide(self, user_id: str, app_id: str, status: str) -> Optional[dict]: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryApplicationStore:
    name = "memory"

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def create(self, row: dict) -> dict:
        saved = {"id": str(uuid.uuid4()), "status": "pending_approval", "created_at": _now(),
                 "decided_at": None, **row}
        self.rows[saved["id"]] = saved
        return saved

    def list(self, user_id: str) -> list[dict]:
        rows = [r for r in self.rows.values() if r["user_id"] == user_id]
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    def decide(self, user_id: str, app_id: str, status: str) -> Optional[dict]:
        row = self.rows.get(app_id)
        if row is None or row["user_id"] != user_id or row["status"] != "pending_approval":
            return None
        row.update(status=status, decided_at=_now())
        return row


class SupabaseApplicationStore:
    name = "supabase"

    def __init__(self, url: str = SUPABASE_URL, key: str = SUPABASE_KEY, client: httpx.Client | None = None):
        self.base = f"{url.rstrip('/')}/rest/v1/applications"
        self.headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json",
                        "Prefer": "return=representation"}
        self.client = client or _shared_client()

    def _send(self, method: str, **kwargs) -> httpx.Response:
        # Supabase sometimes drops an idle pooled connection ("Server disconnected", WinError 10054, seen live).
        # Retrying once on a fresh connection is safe here: GET is read-only, and PATCH filters on
        # status=pending_approval, so a repeated decision can't apply twice.
        try:
            return self.client.request(method, self.base, headers=self.headers, **kwargs)
        except httpx.TransportError as exc:
            logger.warning(f"Applications {method} failed ({exc}); retrying once")
            return self.client.request(method, self.base, headers=self.headers, **kwargs)

    def create(self, row: dict) -> dict:
        # POST is not retried: a lost reply could mean the row was saved, and a retry would duplicate it.
        r = self.client.post(self.base, headers=self.headers, json={**row, "status": "pending_approval"})
        r.raise_for_status()
        return r.json()[0]

    def list(self, user_id: str) -> list[dict]:
        r = self._send("GET", params={"user_id": f"eq.{user_id}", "order": "created_at.desc", "limit": "50"})
        r.raise_for_status()
        return r.json()

    def decide(self, user_id: str, app_id: str, status: str) -> Optional[dict]:
        # Filters on user_id AND current status in the same request: only the owner can decide, and only once.
        r = self._send("PATCH", params={"id": f"eq.{app_id}", "user_id": f"eq.{user_id}",
                                         "status": "eq.pending_approval"},
                       json={"status": status, "decided_at": _now()})
        r.raise_for_status()
        rows = r.json()
        return rows[0] if rows else None


_memory = InMemoryApplicationStore()
_client: httpx.Client | None = None


def _shared_client() -> httpx.Client:
    """One pooled client for the process, instead of a new one (and new sockets) per request."""
    global _client
    if _client is None:
        _client = httpx.Client(timeout=20)
    return _client


def get_application_store() -> ApplicationStore:
    return SupabaseApplicationStore() if (SUPABASE_URL and SUPABASE_KEY) else _memory

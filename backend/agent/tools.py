"""The agent's four tools and the state they share during one run.

The LLM only chooses which tool to call next. Everything that matters for safety is enforced here in code:
- ids must be ones this run created (the model can't invent a job or a resume),
- tools must run in a sensible order (no tailoring before scoring, no saving before tailoring),
- a draft keeps only claim-checked bullets, and it is always saved as `pending_approval`.
  Nothing the agent does can approve it; only the user can, through PATCH /applications/{id}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from backend.core.config import MIN_MATCH


class ToolError(Exception):
    """A tool was called wrongly or failed. The loop stops and reports it."""


@dataclass
class AgentState:
    user_id: str
    resume_id: str
    resume_text: str
    jobs: dict[str, dict] = field(default_factory=dict)       # job_id -> ingest_job() result
    analysis: dict[str, dict] = field(default_factory=dict)   # job_id -> match summary
    tailored: dict[str, dict] = field(default_factory=dict)   # job_id -> tailor() result
    draft: Optional[dict] = None
    stop_reason: Optional[str] = None
    next_step: str = "fetch_job"   # the step the pipeline needs next; the loop nudges the model towards it


# ── Tool schemas (OpenAI / Groq function-calling format) ──
def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


_ID = {"type": "string"}
TOOL_SCHEMAS = [
    _fn("fetch_job", "Download a job posting from a public link and extract its requirements. Returns a job_id.",
        {"url": {"type": "string", "description": "The job posting URL"}}, ["url"]),
    _fn("analyze_match", "Score how well the resume matches the job (ATS score and JD match percentage).",
        {"resume_id": _ID, "job_id": _ID}, ["resume_id", "job_id"]),
    _fn("tailor_application", "Write resume bullets and a cover letter for the job, grounded in the resume "
        "and fact-checked. Only call after analyze_match.", {"resume_id": _ID, "job_id": _ID},
        ["resume_id", "job_id"]),
    _fn("save_draft", "Save the tailored application as a draft for the user to approve or reject. "
        "Only call after tailor_application.", {"resume_id": _ID, "job_id": _ID}, ["resume_id", "job_id"]),
]
TOOL_NAMES = {s["function"]["name"] for s in TOOL_SCHEMAS}


def _ids(state: AgentState, args: dict) -> str:
    if args.get("resume_id") != state.resume_id:
        raise ToolError(f"Unknown resume_id {args.get('resume_id')!r}; use {state.resume_id!r}.")
    job_id = args.get("job_id")
    if job_id not in state.jobs:
        raise ToolError(f"Unknown job_id {job_id!r}; call fetch_job first.")
    return job_id


class Toolbox:
    """Runs a tool by name. The real services are passed in, so tests can swap them for fakes."""

    def __init__(
        self,
        state: AgentState,
        *,
        ingest: Callable[..., dict],
        analyze: Callable[[str, str], dict],
        tailor: Callable[[str, str, dict], dict],
        save: Callable[[dict], dict],
        min_match: float = MIN_MATCH,
    ):
        self.state, self.ingest, self.analyze, self.tailor, self.save = state, ingest, analyze, tailor, save
        self.min_match = min_match

    def run(self, name: str, args: dict) -> dict:
        if name not in TOOL_NAMES:
            raise ToolError(f"Unknown tool {name!r}.")
        if "_raw" in args:
            raise ToolError(f"Arguments for {name} were not valid JSON.")
        return getattr(self, f"_{name}")(args)

    # Each returns a SHORT dict: it goes back into the model's context, so no full texts here.
    def _fetch_job(self, args: dict) -> dict:
        url = str(args.get("url") or "").strip()
        if not url:
            raise ToolError("fetch_job needs a url.")
        job = self.ingest(url=url)
        job_id = f"job_{len(self.state.jobs) + 1}"
        self.state.jobs[job_id] = {**job, "url": url}
        p = job.get("parsed", {})
        self.state.next_step = "analyze_match"
        return {"next_step": "analyze_match", "job_id": job_id, "job_title": p.get("job_title", ""),
                "required_skills": list(p.get("required_skills", []))[:10],
                "injection_suspected": bool(job.get("injection_suspected"))}

    def _analyze_match(self, args: dict) -> dict:
        job_id = _ids(self.state, args)
        result = self.analyze(self.state.resume_text, self.state.jobs[job_id]["text"])
        self.state.analysis[job_id] = result
        out = {**result, "min_match": self.min_match}
        if float(result.get("match_percentage", 0)) < self.min_match:
            # Enforced in code, not left to the model: a weak match is not worth an application.
            self.state.stop_reason = (f"Match {result['match_percentage']:.0f}% is below the minimum "
                                      f"{self.min_match:.0f}%, so no application was drafted.")
            out["stop"] = True
        else:
            self.state.next_step = "tailor_application"
            out["next_step"] = "tailor_application"
        return out

    def _tailor_application(self, args: dict) -> dict:
        job_id = _ids(self.state, args)
        if job_id not in self.state.analysis:
            raise ToolError("Call analyze_match before tailor_application.")
        result = self.tailor(self.state.resume_text, self.state.jobs[job_id]["text"],
                             self.state.jobs[job_id].get("parsed", {}))
        self.state.tailored[job_id] = result
        self.state.next_step = "save_draft"
        return {"next_step": "save_draft", "bullets": result["summary"]["bullets"], "supported": result["summary"]["supported"],
                "flagged": result["summary"]["flagged"]}

    def _save_draft(self, args: dict) -> dict:
        job_id = _ids(self.state, args)
        if job_id not in self.state.tailored:
            raise ToolError("Call tailor_application before save_draft.")
        if self.state.draft is not None:
            raise ToolError("A draft was already saved in this run.")
        t, a, job = self.state.tailored[job_id], self.state.analysis[job_id], self.state.jobs[job_id]
        supported = [{"text": b["text"], "chunk_ids": b.get("chunk_ids", []), "checker": b.get("reason", ""),
                      "evidence": [{"section": c.get("section"), "content": c.get("content")}
                                   for c in b.get("citations", [])]}
                     for b in t["bullets"] if b.get("supported")]
        row = {
            "user_id": self.state.user_id,
            "job_url": job.get("url"),
            "job_title": t.get("job_title") or job.get("parsed", {}).get("job_title", ""),
            "match_percentage": a.get("match_percentage"),
            "ats_score": a.get("ats_score"),
            "bullets": supported,              # only ✅ bullets ever reach a draft
            "cover_letter": t.get("cover_letter", ""),
        }
        self.state.draft = self.save(row)
        return {"application_id": self.state.draft["id"], "status": self.state.draft["status"],
                "bullets_saved": len(supported)}

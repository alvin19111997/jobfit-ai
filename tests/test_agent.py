"""Step B5: the agent loop, driven by a scripted fake LLM and fake services. No network."""

from backend.agent.loop import run_agent
from backend.agent.tools import AgentState, Toolbox
from backend.database.applications import InMemoryApplicationStore

URL = "https://boards.greenhouse.io/acme/jobs/1"


def call(name, **args):
    return {"name": name, "arguments": args}


class ScriptedLLM:
    """Returns one scripted turn per call. A turn is a list of tool calls, or a string (final answer)."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages):
        self.seen.append(list(messages))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            return {"content": turn, "tool_calls": [], "raw": {"role": "assistant", "content": turn}}
        calls = [{"id": f"c{len(self.seen)}_{i}", **c} for i, c in enumerate(turn)]
        return {"content": "", "tool_calls": calls, "raw": {"role": "assistant", "content": ""}}


def make(match=72.0, store=None, user="user-1"):
    state = AgentState(user_id=user, resume_id="res_1", resume_text="Python SQL machine learning")
    store = store or InMemoryApplicationStore()
    bullets = [{"text": "Built X with Python", "chunk_ids": ["res_1_2"], "supported": True},
               {"text": "Led a team of 10", "chunk_ids": [], "supported": False}]
    box = Toolbox(
        state,
        ingest=lambda url: {"text": "Data scientist job text", "parsed": {"job_title": "Data Scientist",
                                                                          "required_skills": ["Python"]}},
        analyze=lambda r, j: {"ats_score": 70.0, "match_percentage": match, "missing_keywords": []},
        tailor=lambda r, j, p: {"job_title": "Data Scientist", "bullets": bullets, "cover_letter": "Dear team",
                                "summary": {"bullets": 2, "supported": 1, "flagged": 1}},
        save=store.create, min_match=50,
    )
    return state, box, store


HAPPY = [
    [call("fetch_job", url=URL)],
    [call("analyze_match", resume_id="res_1", job_id="job_1")],
    [call("tailor_application", resume_id="res_1", job_id="job_1")],
    [call("save_draft", resume_id="res_1", job_id="job_1")],
]


def test_happy_path_saves_pending_draft_with_only_supported_bullets():
    state, box, store = make()
    out = run_agent(state, box, ScriptedLLM(HAPPY), URL)
    assert out["status"] == "done"
    assert [s["tool"] for s in out["steps"]] == ["fetch_job", "analyze_match", "tailor_application", "save_draft"]
    assert all(s["ok"] and "latency_ms" in s for s in out["steps"])
    app = out["application"]
    assert app["status"] == "pending_approval"
    assert [b["text"] for b in app["bullets"]] == ["Built X with Python"]   # the flagged bullet is dropped
    assert store.list("user-1")[0]["id"] == app["id"]


def test_low_match_stops_after_scoring():
    state, box, store = make(match=31.0)
    llm = ScriptedLLM(HAPPY)
    out = run_agent(state, box, llm, URL)
    assert out["status"] == "stopped_low_match"
    assert [s["tool"] for s in out["steps"]] == ["fetch_job", "analyze_match"]
    assert out["application"] is None and store.rows == {}
    assert len(llm.turns) == 2   # the model was not even asked again


def test_tool_error_stops_the_run():
    state, box, _ = make()
    out = run_agent(state, box, ScriptedLLM([[call("analyze_match", resume_id="res_1", job_id="job_9")]]), URL)
    assert out["status"] == "error" and "call fetch_job first" in out["message"]
    assert len(out["steps"]) == 1 and out["steps"][0]["ok"] is False


def test_order_is_enforced_in_code():
    state, box, _ = make()
    llm = ScriptedLLM([[call("fetch_job", url=URL)], [call("save_draft", resume_id="res_1", job_id="job_1")]])
    out = run_agent(state, box, llm, URL)
    assert out["status"] == "error" and "tailor_application before save_draft" in out["message"]


def test_invented_resume_id_is_rejected():
    state, box, _ = make()
    llm = ScriptedLLM([[call("fetch_job", url=URL)], [call("analyze_match", resume_id="res_999", job_id="job_1")]])
    assert run_agent(state, box, llm, URL)["status"] == "error"


def test_service_exception_becomes_error_step():
    state, box, _ = make()
    box.ingest = lambda url: (_ for _ in ()).throw(RuntimeError("403 blocked"))
    out = run_agent(state, box, ScriptedLLM([[call("fetch_job", url=URL)]]), URL)
    assert out["status"] == "error" and "403 blocked" in out["message"]


def test_max_steps_cap():
    state, box, _ = make()
    llm = ScriptedLLM([[call("fetch_job", url=URL)]] * 10)
    out = run_agent(state, box, llm, URL, max_steps=3)
    assert out["status"] == "max_steps" and len(out["steps"]) == 3


def test_only_first_of_parallel_calls_runs():
    state, box, _ = make()
    llm = ScriptedLLM([[call("fetch_job", url=URL), call("fetch_job", url=URL)], "done"])
    out = run_agent(state, box, llm, URL)
    assert len(out["steps"]) == 1 and len(state.jobs) == 1
    tool_msgs = [m for m in llm.seen[-1] if m.get("role") == "tool"]
    assert len(tool_msgs) == 2 and "Skipped" in tool_msgs[1]["content"]


def test_model_finishing_early_reports_no_draft():
    state, box, _ = make()
    llm = ScriptedLLM(["I can't help with that."] * 3)   # first reply + 2 nudges, then it gives up
    out = run_agent(state, box, llm, URL)
    assert out["status"] == "finished_without_draft" and out["application"] is None
    assert llm.turns == []


def test_early_stop_after_good_match_is_nudged_to_finish():
    """Seen live: the controller stopped after a 36.6% match (above MIN_MATCH 30) without tailoring."""
    state, box, _ = make(match=36.6)
    box.min_match = 30
    turns = HAPPY[:2] + ["The match is low, so I'll stop here."] + HAPPY[2:]
    llm = ScriptedLLM(turns)
    out = run_agent(state, box, llm, URL)
    assert out["status"] == "done" and out["application"]["status"] == "pending_approval"
    assert "Call tailor_application now." in llm.seen[3][-1]["content"]


def test_controller_failure_is_reported():
    state, box, _ = make()
    out = run_agent(state, box, ScriptedLLM([RuntimeError("429 rate limit")]), URL)
    assert out["status"] == "error" and "429" in out["message"]


# ── The approval gate ──
def test_only_owner_can_decide_and_only_once():
    store = InMemoryApplicationStore()
    row = store.create({"user_id": "alice", "job_title": "DS", "bullets": []})
    assert store.decide("mallory", row["id"], "approved") is None        # not the owner
    assert store.decide("alice", row["id"], "approved")["status"] == "approved"
    assert store.decide("alice", row["id"], "rejected") is None          # already decided
    assert store.list("mallory") == []



def test_supabase_store_retries_a_dropped_connection_once():
    import httpx

    from backend.database.applications import SupabaseApplicationStore

    calls = []

    def handler(request):
        calls.append(request.method)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json=[{"id": "a1", "status": "pending_approval"}])

    store = SupabaseApplicationStore("https://x.supabase.co", "k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert store.list("u1")[0]["id"] == "a1"
    assert calls == ["GET", "GET"]

"""Step B5: Agent page. One job link -> the agent runs its tools -> a draft waits for your approval."""

import json

import requests
import streamlit as st

from frontend.services import api_client
from frontend.views.tailor import _show_backend_error

STATUS_TEXT = {
    "done": ("success", "✅ Draft saved. Review it in **Applications** and approve or reject it."),
    "stopped_low_match": ("warning", "🛑 Stopped after scoring: the match is too low to be worth applying."),
    "error": ("error", "❌ The agent stopped because a step failed."),
    "max_steps": ("warning", "⏱️ The agent hit its step limit."),
    "finished_without_draft": ("info", "The agent finished without saving a draft."),
}
TOOL_ICON = {"fetch_job": "🔗", "analyze_match": "📊", "tailor_application": "✍️", "save_draft": "💾"}


def _render_run(run: dict) -> None:
    kind, text = STATUS_TEXT.get(run["status"], ("info", run["status"]))
    getattr(st, kind)(text)
    st.caption(run.get("message", ""))

    st.markdown("### Step trace")
    for s in run["steps"]:
        icon = TOOL_ICON.get(s["tool"], "🔧") if s["ok"] else "❌"
        with st.expander(f"{s['step']}. {icon} {s['tool']} · {s['latency_ms'] / 1000:.1f} s", expanded=not s["ok"]):
            st.markdown("**Arguments**")
            st.code(json.dumps(s["args"], indent=2), language="json")
            st.markdown("**Result**")
            st.code(json.dumps(s["result"], indent=2), language="json")

    if run.get("application"):
        app = run["application"]
        st.markdown(f"**Draft:** {app.get('job_title') or 'Job'} · status `{app['status']}` · "
                    f"{len(app.get('bullets', []))} verified bullets")
        if st.button("Open Applications →"):
            st.session_state.current_view = "applications"
            st.rerun()


def render() -> None:
    st.title("🤖 Application agent")
    st.markdown("Give the agent a job link. It **fetches** the job, **scores** your resume, and if the match "
                "is good enough it **tailors** bullets and a cover letter and **saves a draft**. "
                "Nothing is sent anywhere: every draft waits for your approval.")

    token = st.session_state.get("access_token")
    if not token:
        st.warning("⚠️ Sign in from the sidebar first.")
        return

    resume_file = st.file_uploader("Resume (PDF or DOCX)", type=["pdf", "doc", "docx"], key="agent_resume")
    job_url = st.text_input("Job posting link", key="agent_job_url",
                            placeholder="https://boards.greenhouse.io/company/jobs/123")
    ready = resume_file is not None and job_url.strip()
    busy = st.session_state.get("agent_busy", False)

    def _start() -> None:   # runs before the rerun, so the button is already disabled while the agent works
        st.session_state["agent_busy"] = True

    st.button("⏳ Agent running..." if busy else "🤖 Run agent", type="primary", disabled=busy or not ready,
              use_container_width=True, on_click=_start)
    if busy and not ready:
        st.session_state["agent_busy"] = False
    elif busy:
        try:
            with st.spinner("The agent is working: fetch → score → tailor → save (about 30-90 s)..."):
                st.session_state["agent_run"] = api_client.run_agent(resume_file, token, job_url.strip())
            st.session_state["agent_busy"] = False
            st.rerun()   # redraw with the button enabled again
        except requests.RequestException as exc:
            st.session_state.pop("agent_run", None)
            _show_backend_error(exc)
        finally:
            st.session_state["agent_busy"] = False

    if st.session_state.get("agent_run"):
        _render_run(st.session_state["agent_run"])

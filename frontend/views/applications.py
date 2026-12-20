"""Step B5: Applications page. The human approval gate for agent drafts."""

import requests
import streamlit as st

from frontend.services import api_client
from frontend.views.tailor import _show_backend_error

BADGE = {"pending_approval": "🟡 Pending approval", "approved": "🟢 Approved", "rejected": "🔴 Rejected"}


def _decide(app_id: str, status: str, token: str) -> None:
    try:
        api_client.decide_application(app_id, status, token)
        st.toast(f"Application {status}.")
    except requests.RequestException as exc:
        _show_backend_error(exc)


def render() -> None:
    st.title("📋 Applications")
    st.markdown("Drafts made by the agent. **You** decide: approve the ones you'll send, reject the rest.")

    token = st.session_state.get("access_token")
    if not token:
        st.warning("⚠️ Sign in from the sidebar first.")
        return
    try:
        apps = api_client.list_applications(token)
    except requests.RequestException as exc:
        _show_backend_error(exc)
        return
    if not apps:
        st.info("No drafts yet. Run the agent on a job link first.")
        return

    show = st.radio("Show", ["Pending", "All"], horizontal=True)
    if show == "Pending":
        apps = [a for a in apps if a["status"] == "pending_approval"]
        if not apps:
            st.success("Nothing waiting for you.")
            return

    for a in apps:
        title = a.get("job_title") or "Job"
        match = a.get("match_percentage")
        header = f"{BADGE.get(a['status'], a['status'])} · **{title}**" + (f" · match {match:.0f}%" if match else "")
        with st.container(border=True):
            st.markdown(header)
            if a.get("job_url"):
                st.caption(a["job_url"])
            st.caption(f"Created {str(a.get('created_at', ''))[:16].replace('T', ' ')}")
            with st.expander(f"Verified bullets ({len(a.get('bullets', []))})"):
                for b in a.get("bullets", []):
                    st.markdown(f"✅ {b['text']}")
                    for ev in b.get("evidence", []):
                        st.caption(f"{ev.get('section')}: {str(ev.get('content', ''))[:200]}")
                if a.get("bullets"):
                    st.code("\n".join(f"• {b['text']}" for b in a["bullets"]), language=None)
            with st.expander("Cover letter (not claim-checked)"):
                st.code(a.get("cover_letter") or "", language=None)
            if a["status"] == "pending_approval":
                c1, c2 = st.columns(2)
                if c1.button("✅ Approve", key=f"ok_{a['id']}", use_container_width=True):
                    _decide(a["id"], "approved", token)
                    st.rerun()
                if c2.button("❌ Reject", key=f"no_{a['id']}", use_container_width=True):
                    _decide(a["id"], "rejected", token)
                    st.rerun()

"""Step B4: Tailor page. Grounded bullets with citation badges, claim-check flags, copy buttons."""

import requests
import streamlit as st

from frontend.services import api_client


def _show_backend_error(exc: Exception) -> None:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        st.error(f"Backend returned {exc.response.status_code}: {detail}")
    elif isinstance(exc, requests.ConnectionError):
        st.error("Could not reach the backend. Is it running on port 8000?")
    else:
        st.error(f"Request failed: {exc}")


def _badge(chunk: dict) -> str:
    return f"`{chunk['id'].rsplit('_', 1)[-1]} · {chunk['section']}`"


def _render_result(result: dict) -> None:
    s = result["summary"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Bullets", s["bullets"])
    c2.metric("Backed by your resume", s["supported"])
    c3.metric("Flagged", s["flagged"])
    if result.get("store") == "memory":
        st.caption("Chunks were kept in memory (Supabase vector table not set up or unavailable).")

    if not result["bullets"]:
        missing = [t["skill"] for t in result.get("targets", []) if not t.get("in_resume")]
        st.info(
            "No bullets: your resume has no evidence for this job's key skills"
            + (f" ({', '.join(missing)})" if missing else "")
            + ". JobFit won't invent experience. Add a project or work example that uses them, then try again."
        )
        return

    st.markdown("### ✍️ Tailored bullets")
    st.caption("Each bullet cites the parts of your resume it is based on. A second AI pass checked every "
               "claim against those parts. Only use flagged bullets after fixing them yourself.")
    for i, b in enumerate(result["bullets"]):
        icon = "✅" if b["supported"] else "⚠️"
        st.markdown(f"**{icon} {b['text']}**")
        badges = " ".join(_badge(c) for c in b.get("citations", [])) or "_no citations_"
        st.markdown(f"Sources: {badges}" + (f" · for **{b['target_skill']}**" if b.get("target_skill") else ""))
        if not b["supported"]:
            st.warning(f"Flagged: {b.get('reason') or 'not supported by your resume'}")
        with st.expander("Show evidence", expanded=False):
            for c in b.get("citations", []):
                st.markdown(f"{_badge(c)} {c['content']}")
            if b.get("supported") and b.get("reason"):
                st.caption(f"Checker: {b['reason']}")
        st.code(b["text"], language=None)   # Streamlit adds a copy button to code blocks
        st.markdown("")

    ok = [b["text"] for b in result["bullets"] if b["supported"]]
    if ok:
        st.markdown("#### Copy all supported bullets")
        st.code("\n".join(f"• {t}" for t in ok), language=None)

    st.markdown("### 📝 Cover letter")
    st.caption("Written from the same evidence, but not claim-checked. Read it before you send it.")
    st.code(result["cover_letter"], language=None)

    with st.expander("Which parts of your resume were used"):
        for t in result["targets"]:
            st.markdown(f"- **{t['skill']}** ({t['kind']}{', missing from resume' if not t['in_resume'] else ''}): "
                        + ", ".join(f"`{cid.rsplit('_', 1)[-1]}`" for cid in t.get("chunk_ids", [])))


def render() -> None:
    st.title("✍️ Tailor your resume")
    st.markdown("Upload your resume and a job. JobFit writes bullets and a cover letter **only from facts in "
                "your resume**, shows where each bullet comes from, and flags anything it can't back up.")

    token = st.session_state.get("access_token")
    if not token:
        st.warning("⚠️ Sign in from the sidebar first.")
        return

    left, right = st.columns(2)
    with left:
        resume_file = st.file_uploader("Resume (PDF or DOCX)", type=["pdf", "doc", "docx"], key="tailor_resume")
    with right:
        method = st.radio("Job:", ["Job Link", "Paste Text"], horizontal=True, key="tailor_job_method")
        job_url = job_text = ""
        if method == "Job Link":
            job_url = st.text_input("Job posting link", key="tailor_job_url",
                                    placeholder="https://boards.greenhouse.io/company/jobs/123")
        else:
            job_text = st.text_area("Job description", height=180, key="tailor_job_text")

    ready = resume_file is not None and (job_url.strip() or job_text.strip())
    if st.button("✍️ Tailor", type="primary", disabled=not ready, use_container_width=True):
        try:
            with st.spinner("Reading, retrieving evidence, writing and fact-checking (about 20-60 s)..."):
                st.session_state["tailor_result"] = api_client.tailor(
                    resume_file, token, job_description=job_text.strip(), job_url=job_url.strip())
        except requests.RequestException as exc:
            st.session_state.pop("tailor_result", None)
            _show_backend_error(exc)

    if st.session_state.get("tailor_result"):
        _render_result(st.session_state["tailor_result"])

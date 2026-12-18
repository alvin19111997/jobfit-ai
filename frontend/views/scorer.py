from typing import Optional

import requests
import streamlit as st

from frontend.services import api_client
from frontend.components.dashboard import display_results_dashboard


def _read_jd(jd_file, jd_text: str) -> str:
    """
    Turn whatever the user provided into a plain JD string for the backend.

    For .txt files we decode in-process — that's a trivial operation, no need
    for a backend round-trip. For PDF/DOCX, we'd need the backend's parser;
    we don't have a public endpoint for that, so we ask the user to paste text
    instead for non-txt JDs.
    """
    if jd_text:
        return jd_text.strip()
    if jd_file is None:
        return ""
    if jd_file.name.lower().endswith(".txt"):
        return jd_file.getvalue().decode("utf-8", errors="ignore")
    st.warning(
        "Job description files must be `.txt` for now — paste the JD text instead "
        "if you have a PDF or DOCX."
    )
    return ""


def _show_backend_error(exc: Exception) -> None:
    """Translate a `requests` exception into a friendly Streamlit error."""
    if isinstance(exc, requests.ConnectionError):
        st.error("Could not reach the backend. Is `uvicorn backend.main:app` running on port 8000?")
    elif isinstance(exc, requests.Timeout):
        st.error("The backend took too long to respond. Try a smaller resume or check the server logs.")
    elif isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        st.error(f"Backend returned {exc.response.status_code}: {detail}")
    else:
        st.error(f"Unexpected error: {exc}")


def _summary_text(analysis: dict) -> str:
    """Tiny client-side text summary for the Download button."""
    score = analysis.get("ATS_score", analysis.get("ats_score", 0))
    lines = [f"ATS Score: {score:.0f}/100"]
    if analysis.get("interpretation"):
        lines.append(analysis["interpretation"])
    lines.append("")
    comp = analysis.get("component_scores") or {}
    if comp:
        maxes = {"formatting": 20, "keywords": 25, "content": 25, "skill_validation": 15, "ats_compatibility": 15}
        lines.append("SCORE BREAKDOWN:")
        lines.extend(f"  - {k.replace('_', ' ').title()}: {v:.0f}/{maxes.get(k, '?')}" for k, v in comp.items())
        lines.append("")
    jd = analysis.get("jd_match_analysis") or analysis.get("jd_comparison")
    if jd:
        lines.append(f"JOB MATCH: {jd.get('match_percentage', 0):.0f}%  (semantic similarity {jd.get('semantic_similarity', 0):.2f})")
        if jd.get("missing_keywords"):
            lines.append("  Missing keywords: " + ", ".join(jd["missing_keywords"]))
        if jd.get("skills_gap"):
            lines.append("  Skills gap: " + ", ".join(jd["skills_gap"]))
        lines.append("")
    svd = analysis.get("skill_validation_details") or {}
    if svd.get("total"):
        lines.append(f"SKILLS BACKED BY EVIDENCE: {svd.get('validated_count', 0)}/{svd.get('total', 0)}")
        if svd.get("unvalidated"):
            lines.append("  Need evidence: " + ", ".join(svd["unvalidated"]))
        lines.append("")
    if analysis.get("strengths"):
        lines.append("STRENGTHS:")
        lines.extend(f"  - {s}" for s in analysis["strengths"])
        lines.append("")
    if analysis.get("critical_issues"):
        lines.append("CRITICAL ISSUES:")
        lines.extend(f"  - {s}" for s in analysis["critical_issues"])
        lines.append("")
    if analysis.get("suggestions"):
        lines.append("SUGGESTIONS:")
        lines.extend(f"  - {s}" for s in analysis["suggestions"])
    return "\n".join(lines)


def _render_upload_area(analysis_mode: str):
    """Two-column upload widgets. Returns (resume_file, jd_file, jd_text)."""
    left, right = st.columns(2)

    with left:
        st.markdown("### 📄 Upload Resume")
        resume_file = st.file_uploader(
            "Choose your resume file",
            type=["pdf", "doc", "docx"],
            help="Supported: PDF, DOC, DOCX (max 5 MB)",
            key="resume_upload",
        )
        if resume_file:
            st.success(f"✅ {resume_file.name} ({resume_file.size / 1024:.1f} KB)")

    jd_file: Optional[object] = None
    jd_text = ""

    with right:
        if analysis_mode == "Job Description Comparison":
            st.markdown("### 📋 Job Description")
            jd_method = st.radio(
                "Input method:",
                ["Job Link", "Paste Text", "Upload .txt File"],
                horizontal=True,
                key="jd_input_method",
            )
            if jd_method == "Job Link":
                jd_text = _render_job_link_input()
            elif jd_method == "Upload .txt File":
                jd_file = st.file_uploader(
                    "Choose JD file (.txt only)",
                    type=["txt"],
                    key="jd_upload",
                )
                if jd_file:
                    st.success(f"✅ {jd_file.name}")
            else:
                jd_text = st.text_area(
                    "Paste job description text:",
                    height=200,
                    placeholder="Paste the JD here...",
                    key="jd_text",
                )
                if jd_text:
                    st.success(f"✅ {len(jd_text)} characters")
        else:
            st.markdown("### 📋 Job Description")
            st.info("Switch to 'Job Description Comparison' mode to enable JD matching.")

    return resume_file, jd_file, jd_text


def _render_job_link_input() -> str:
    """Step B3: fetch a job posting from a link through POST /api/v1/jobs. Returns the job text."""
    url = st.text_input(
        "Job posting link:",
        placeholder="https://company.com/careers/ai-engineer",
        key="jd_url",
        help="Company career pages, Greenhouse and Lever work well. LinkedIn and Naukri usually block "
             "automated access: if the link fails, use 'Paste Text'.",
    )
    if st.button("🔗 Fetch job", key="fetch_job") and url.strip():
        token = st.session_state.get("access_token")
        if not token:
            st.warning("⚠️ Sign in from the sidebar first.")
        else:
            try:
                with st.spinner("Reading the job posting..."):
                    st.session_state["ingested_job"] = api_client.ingest_job(token, url=url.strip())
            except requests.RequestException as exc:
                st.session_state.pop("ingested_job", None)
                _show_backend_error(exc)

    job = st.session_state.get("ingested_job")
    if not job or job.get("url") != url.strip():
        return ""

    parsed = job.get("parsed", {})
    st.success(f"✅ {parsed.get('job_title') or 'Job'}: {len(job['text'])} characters read")
    if job.get("injection_suspected"):
        st.warning(
            "⚠️ This posting contains text that looks like instructions to an AI "
            f"({', '.join(job.get('injection_matches', []))}). It was treated as plain text and ignored."
        )
    if parsed.get("required_skills"):
        st.markdown("**Required:** " + ", ".join(parsed["required_skills"]))
    if parsed.get("preferred_skills"):
        st.markdown("**Nice to have:** " + ", ".join(parsed["preferred_skills"]))
    with st.expander("Job text that will be used"):
        st.text(job["text"][:3000] + ("..." if len(job["text"]) > 3000 else ""))
    return job["text"]


def _render_export_buttons(analysis: dict) -> None:
    st.markdown("### 📥 Export Results")
    c1, c2 = st.columns(2)

    with c1:
        # Lazy: only call the backend the first time the user clicks expand.
        if st.button("📑 Generate PDF Report", use_container_width=True, type="primary"):
            try:
                with st.spinner("Generating PDF on backend..."):
                    pdf_bytes = api_client.generate_pdf(
                        analysis,
                        access_token=st.session_state["access_token"],
                    )
                st.session_state["scorer_pdf_bytes"] = pdf_bytes
            except requests.RequestException as exc:
                _show_backend_error(exc)

        if "scorer_pdf_bytes" in st.session_state:
            st.download_button(
                "⬇️ Download PDF",
                data=st.session_state["scorer_pdf_bytes"],
                file_name="ats_resume_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="download_pdf_report",
            )

    with c2:
        st.download_button(
            "📄 Download Summary (.txt)",
            data=_summary_text(analysis),
            file_name="ats_summary.txt",
            mime="text/plain",
            use_container_width=True,
            key="download_summary",
        )


def render() -> None:
    st.title("🎯 ATS Resume Scorer")
    st.markdown("Upload your resume — and optionally a job description — for a comprehensive analysis.")

    with st.sidebar:
        st.markdown("---")
        st.markdown("## 📊 Analysis Options")
        st.info(
            "**General ATS Score**: resume only — overall compatibility.\n\n"
            "**JD Comparison**: resume + job description — targeted match analysis."
        )

    st.markdown("---")

    analysis_mode = st.radio(
        "Select Analysis Mode:",
        ["General ATS Score", "Job Description Comparison"],
        horizontal=True,
    )

    st.markdown("---")

    resume_file, jd_file, jd_text = _render_upload_area(analysis_mode)

    st.markdown("---")

    if not resume_file:
        st.info("👆 Upload your resume to begin.")
        # If we have a prior result in session, render it again.
        if st.session_state.get("scorer_analysis"):
            display_results_dashboard(st.session_state["scorer_analysis"])
        return

    access_token = st.session_state.get("access_token")
    if not access_token:
        st.warning("⚠️ Sign in from the sidebar to analyze a resume.")
        return

    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        analyze = st.button("🚀 Analyze Resume", use_container_width=True, type="primary")

    if not analyze:
        # Re-show previous result on rerun (e.g. after PDF generation).
        if st.session_state.get("scorer_analysis"):
            display_results_dashboard(st.session_state["scorer_analysis"])
            _render_export_buttons(st.session_state["scorer_analysis"])
        return

    # Fresh analysis — drop any cached PDF/result.
    st.session_state.pop("scorer_pdf_bytes", None)
    st.session_state.pop("scorer_analysis", None)

    job_description = _read_jd(jd_file, jd_text) if analysis_mode == "Job Description Comparison" else ""

    try:
        with st.spinner("Analyzing your resume... this can take 10–30 seconds."):
            analysis = api_client.analyze_resume(
                resume_file=resume_file,
                access_token=access_token,
                job_description=job_description,
            )
    except requests.RequestException as exc:
        _show_backend_error(exc)
        return

    st.session_state["scorer_analysis"] = analysis
    st.success("✅ Analysis complete!")
    display_results_dashboard(analysis)
    _render_export_buttons(analysis)

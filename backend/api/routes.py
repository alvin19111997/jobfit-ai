import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.api.auth import get_current_user
from backend.models.schemas import (
    AnalysisResponse,
    ApplicationDecision,
    ComponentScores,
    JDComparison,
    JobIngestRequest,
    JobIngestResponse,
    SkillValidationDetails,
)

logger = logging.getLogger('ats_resume_scorer')

router = APIRouter(prefix='/api/v1', tags=['Analysis'])

def _clean(text: str) -> str:
    for prefix in ('✅', '🌟', '❌', '⚠️', '📝', '🔴', '🟡', '🟢', '🟠', '👍'):
        text = text.lstrip(prefix)
    return text.strip()

@router.post('/analyze-resume', response_model=AnalysisResponse)
async def analyze_resume(
    request: Request,
    resume: UploadFile = File(..., description='Resume file — PDF or DOCX, max 5 MB'),
    job_description: str = Form('', description='Job description text (optional)'),
    user_id: str = Depends(get_current_user),
):
    nlp      = request.app.state.nlp
    embedder = request.app.state.embedder
    matcher  = getattr(request.app.state, 'matcher', embedder)


    try:
        file_bytes = await resume.read()
        filename   = resume.filename or 'resume'

        from backend.services.resume_parser import (
            parse_resume_file,
        )

        resume_text, _metadata = parse_resume_file(file_bytes, filename)
        logger.info(f"Parsed '{filename}': {len(resume_text)} chars extracted")

    except Exception as exc:
        logger.error(f'File parsing failed: {exc}')
        raise HTTPException(
            status_code=422,
            detail=f'Could not read or parse the resume: {exc}',
        )

    #Full Analysis Pipeline 
    try:
        from backend.services.resume_analyzer import analyze_full_resume
        
        result = analyze_full_resume(
            resume_text=resume_text,
            nlp=nlp,
            embedder=embedder,
            matcher=matcher,
            job_description=job_description
        )
    except Exception as exc:
        logger.error(f'Full analysis pipeline failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Analysis pipeline failed: {exc}')


    #Extract jd_comparison details
    jd_comparison_result = None
    if result.get('jd_comparison'):
        jd_comparison_result = JDComparison(
            match_percentage=round(float(result['jd_comparison'].get('match_percentage', 0.0)), 1),
            semantic_similarity=round(float(result['jd_comparison'].get('semantic_similarity', 0.0)), 3),
            matched_keywords=result['jd_comparison'].get('matched_keywords', [])[:20],
            missing_keywords=result['jd_comparison'].get('missing_keywords', [])[:15],
            skills_gap=result['jd_comparison'].get('skills_gap', [])[:10],
        )

    # Convert detailed_feedback objects from prediction into what schema expects
    detailed_fb = result.get('detailed_feedback', [])
    

    svd_raw = result.get('skill_validation_details') or {}
    skill_val_details = SkillValidationDetails(
        validated       = svd_raw.get('validated', []),
        unvalidated     = svd_raw.get('unvalidated', []),
        total           = svd_raw.get('total', 0),
        validated_count = svd_raw.get('validated_count', 0),
        validation_pct  = svd_raw.get('validation_pct', 0.0),
    )

    response = AnalysisResponse(
        ATS_score=result['ats_score'],
        component_scores=ComponentScores(**result['component_scores']),
        issues_summary=result['issues_summary'],
        detailed_feedback=detailed_fb,
        jd_match_analysis=jd_comparison_result,
        skill_validation_details=skill_val_details,

        # Retro-compatibility fields
        ats_score=result['ats_score'],
        keyword_match=jd_comparison_result.match_percentage if jd_comparison_result else 0.0,
        missing_keywords=result.get('missing_keywords', []),
        matched_keywords=result.get('matched_keywords', []),
        skills=list(result.get('skills', [])[:20]),
        jd_comparison=jd_comparison_result,
        interpretation=result.get('interpretation', ''),
        # The course computed these but never returned them, so the PDF and .txt summary showed none.
        strengths=list(result.get('strengths', [])),
        suggestions=list(result.get('issues_summary', []))[:10],
        critical_issues=[
            (fb.get('issue_title') if isinstance(fb, dict) else getattr(fb, 'issue_title', ''))
            for fb in detailed_fb
            if str(fb.get('severity_level') if isinstance(fb, dict) else getattr(fb, 'severity_level', '')).lower()
            in ('critical', 'high')
        ],
    )


    try:
        from backend.database.supabase_db import save_analysis
        await save_analysis(user_id, filename, result)
    except Exception as exc:
        logger.warning(f'History save failed (non-blocking): {exc}')

    return response

@router.post('/jobs', response_model=JobIngestResponse)
async def ingest_job_posting(body: JobIngestRequest, user_id: str = Depends(get_current_user)):
    """Step B3: a job link or pasted job text -> clean text + structured requirements."""
    from backend.services.job_ingest import JobIngestError, ingest_job
    from backend.services.llm import LLMError

    logger.info(f"Job ingest requested: {'url=' + body.url if body.url else 'pasted text'}")
    try:
        return await run_in_threadpool(ingest_job, body.url, body.text)
    except JobIngestError as exc:
        logger.warning(f'Job ingest rejected ({body.url or "text"}): {exc}')
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        logger.error(f'Job parsing failed: {exc}')
        raise HTTPException(status_code=502, detail='The AI parser failed to read this job. Try again.') from exc


@router.post('/tailor')
async def tailor_resume(
    request: Request,
    resume: UploadFile = File(..., description='Resume file — PDF or DOCX, max 5 MB'),
    job_description: str = Form('', description='Job description text'),
    job_url: str = Form('', description='Or a job posting link'),
    user_id: str = Depends(get_current_user),
):
    """Step B4: grounded bullets + cover letter, every bullet cited and fact-checked."""
    from backend.services.groq_parser import parse_job_description, parse_resume
    from backend.services.job_ingest import JobIngestError, ingest_job
    from backend.services.llm import LLMError
    from backend.services.resume_parser import parse_resume_file
    from backend.services.tailoring import tailor

    if not (job_description.strip() or job_url.strip()):
        raise HTTPException(status_code=422, detail='Send the job description text or a job link.')
    try:
        resume_text, _ = parse_resume_file(await resume.read(), resume.filename or 'resume')
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f'Could not read or parse the resume: {exc}') from exc

    matcher = getattr(request.app.state, 'matcher', request.app.state.embedder)

    def _run() -> dict:
        if job_url.strip():
            job = ingest_job(url=job_url.strip())
            job_text, parsed_jd = job['text'], job['parsed']
        else:
            job_text = job_description.strip()
            parsed_jd = parse_job_description(job_text)
        return tailor(user_id=user_id, resume_text=resume_text, parsed_resume=parse_resume(resume_text),
                      job_text=job_text, parsed_jd=parsed_jd, embedder=matcher)

    try:
        return await run_in_threadpool(_run)
    except JobIngestError as exc:
        logger.warning(f'Tailor: job link rejected ({job_url}): {exc}')
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        logger.error(f'Tailoring LLM call failed: {exc}')
        raise HTTPException(status_code=502, detail=f'The AI step failed: {exc}') from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


_AGENT_RUNNING: set[str] = set()   # user ids with an agent run in progress (one process)


@router.post('/agent/run')
async def agent_run(
    request: Request,
    resume: UploadFile = File(..., description='Resume file — PDF or DOCX, max 5 MB'),
    job_url: str = Form(..., description='Job posting link'),
    user_id: str = Depends(get_current_user),
):
    """Step B5: the agent fetches, scores, tailors and saves a draft. It never approves anything."""
    from backend.agent.loop import build_toolbox, llm_step_fn, run_agent
    from backend.agent.tools import AgentState
    from backend.database.applications import get_application_store
    from backend.services.resume_parser import parse_resume_file
    from backend.services.tailoring import make_resume_id

    if not job_url.strip():
        raise HTTPException(status_code=422, detail='Send a job link.')
    try:
        resume_text, _ = parse_resume_file(await resume.read(), resume.filename or 'resume')
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f'Could not read or parse the resume: {exc}') from exc

    state = AgentState(user_id=user_id, resume_id=make_resume_id(user_id, resume_text), resume_text=resume_text)
    toolbox = build_toolbox(state, nlp=request.app.state.nlp, embedder=request.app.state.embedder,
                            matcher=getattr(request.app.state, 'matcher', request.app.state.embedder),
                            store=get_application_store())
    # One run per user at a time: a double click used to start two identical runs (seen live), doubling Groq use.
    if user_id in _AGENT_RUNNING:
        raise HTTPException(status_code=409, detail='An agent run is already in progress. Wait for it to finish.')
    _AGENT_RUNNING.add(user_id)
    try:
        logger.info(f'Agent run requested: job_url={job_url.strip()}')
        return await run_in_threadpool(run_agent, state, toolbox, llm_step_fn(), job_url.strip())
    finally:
        _AGENT_RUNNING.discard(user_id)


@router.get('/applications')
async def list_applications(user_id: str = Depends(get_current_user)):
    from backend.database.applications import get_application_store
    try:
        return await run_in_threadpool(get_application_store().list, user_id)
    except Exception as exc:
        logger.error(f'Listing applications failed: {exc}')
        raise HTTPException(status_code=503, detail='Could not load applications. Was migration 002 run?') from exc


@router.patch('/applications/{app_id}')
async def decide_application(app_id: str, body: ApplicationDecision, user_id: str = Depends(get_current_user)):
    """The human approval gate: only the owner can approve or reject, and only while it is pending."""
    from backend.database.applications import get_application_store
    row = await run_in_threadpool(get_application_store().decide, user_id, app_id, body.status)
    if row is None:
        raise HTTPException(status_code=404, detail='No pending application with that id.')
    logger.info(f'Application {app_id} {body.status} by user')
    return row


@router.get('/health')
async def health_check(request: Request):
    """Health check — confirms models are loaded and the API is ready."""
    return {
        'status':          'healthy',
        'nlp_loaded':      request.app.state.nlp is not None,
        'embedder_loaded': request.app.state.embedder is not None,
        'jd_matcher':      getattr(request.app.state, 'matcher_name', None),
    }

@router.get('/history')
async def get_history(user_id: str = Depends(get_current_user)):
    """Return the signed-in user's past analyses (identity comes from the JWT)."""
    from backend.database.supabase_db import get_user_history
    try:
        return await get_user_history(user_id)
    except Exception as exc:
        logger.error(f'History fetch failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Could not load history: {exc}')


@router.delete('/history/{analysis_id}')
async def delete_history_entry(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    """Delete one analysis from the signed-in user's history."""
    from backend.database.supabase_db import delete_analysis
    try:
        success = await delete_analysis(analysis_id, user_id)
        if not success:
            raise HTTPException(status_code=404, detail='Analysis not found or not owned by this user.')
        return {'status': 'deleted', 'id': analysis_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f'History delete failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Could not delete: {exc}')
    

@router.post('/generate-pdf')
async def generate_pdf(
    data: AnalysisResponse,
    user_id: str = Depends(get_current_user),
):
    from fastapi.responses import Response

    from backend.services.pdf_export import generate_combined_pdf
    from backend.services.report_generator import generate_html_reports

    try:
        html_docs = generate_html_reports(data.model_dump())
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=ats_report.pdf"
            }
        )
    except Exception as e:
        from backend.services.pdf_export import PDFUnavailableError
        if isinstance(e, PDFUnavailableError):
            logger.warning(str(e))
            raise HTTPException(status_code=503, detail=str(e))
        logger.error(f'Failed to generate PDF: {e}')
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {e}")
    

@router.get('/history/{analysis_id}/pdf')
async def generate_history_pdf(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    from fastapi.responses import Response

    from backend.database.supabase_db import get_user_history
    from backend.services.pdf_export import generate_combined_pdf
    from backend.services.report_generator import generate_html_reports

    history = await get_user_history(user_id)
    analysis_data = next((item["analysis_result"] for item in history if item["id"] == analysis_id), None)

    if not analysis_data:
        raise HTTPException(status_code=404, detail="Analysis not found")

    try:
        html_docs = generate_html_reports(analysis_data)
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=ats_report_{analysis_id}.pdf"
            }
        )
    except Exception as e:
        from backend.services.pdf_export import PDFUnavailableError
        if isinstance(e, PDFUnavailableError):
            logger.warning(str(e))
            raise HTTPException(status_code=503, detail=str(e))
        logger.error(f'Failed to generate PDF for history: {e}')
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {e}")
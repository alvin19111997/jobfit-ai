import io
import logging

# WeasyPrint needs the Pango/GTK libraries. On Windows they come from MSYS2
# (pacman -S mingw-w64-ucrt-x86_64-pango) and WEASYPRINT_DLL_DIRECTORIES=C:\msys64\ucrt64\bin in .env.
# Without them the import raises OSError (not ImportError), which used to crash the route with a bare 500.
WEASYPRINT_ERROR = None
try:
    from weasyprint import HTML, CSS
    WEASYPRINT_INSTALLED = True
except (ImportError, OSError) as exc:
    WEASYPRINT_INSTALLED = False
    WEASYPRINT_ERROR = str(exc)

logger = logging.getLogger('ats_resume_scorer')
if WEASYPRINT_ERROR:
    logger.warning(f'PDF export disabled: {WEASYPRINT_ERROR}')


class PDFUnavailableError(RuntimeError):
    """Raised when WeasyPrint's native libraries are missing."""

def generate_combined_pdf(html_docs: dict[str, str]) -> bytes:
    if not WEASYPRINT_INSTALLED:
        raise PDFUnavailableError(
            "PDF export is unavailable: WeasyPrint could not load its system libraries "
            f"({WEASYPRINT_ERROR}). See docs/LEARNING_LOG.md, Step A4."
        )
        
    documents = []
    
    # Render all 3 HTML strings to WeasyPrint Document objects
    for name, html_str in html_docs.items():
        doc = HTML(string=html_str).render()
        documents.append(doc)
    
    # Merge them into the first document
    first_doc = documents[0]
    for other_doc in documents[1:]:
        for page in other_doc.pages:
            first_doc.pages.append(page)
            
    # Write combined PDF bytes
    pdf_bytes = first_doc.write_pdf()
    return pdf_bytes

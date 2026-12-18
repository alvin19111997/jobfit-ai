"""Step B3: turn a job link (or pasted text) into clean text plus structured requirements.

Safety, because both the URL and the page are untrusted:
- Only http/https URLs, and never internal addresses (localhost, 10.x, 192.168.x, 169.254.x
  cloud metadata, ...). Otherwise a user could make our server fetch its own internal services (SSRF).
  Each redirect hop is checked again.
- Timeouts, a 2 MB download cap and a text length cap.
- The page text is treated as data, not instructions: `groq_parser.parse_job_description` wraps it
  in <job_posting> tags and tells the model to ignore instructions inside. We also flag phrases
  that look like prompt injection so the UI can warn the user.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from dataclasses import asdict, dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx

from backend.services.groq_parser import parse_job_description

logger = logging.getLogger("ats_resume_scorer")

FETCH_TIMEOUT_S = 15.0
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024
MAX_TEXT_CHARS = 20_000
MIN_TEXT_CHARS = 200
MAX_REDIRECTS = 5
USER_AGENT = "Mozilla/5.0 (compatible; JobFitAI/1.0; +https://github.com/alvin19111997/jobfit-ai)"
PASTE_HINT = "Open the job in your browser, copy the description and use 'Paste Text' instead."

# Job boards that block automated access or build the page with JavaScript (so a plain download has no
# job text). Naukri, for example, stalls non-browser requests until they time out. Fail fast instead.
BOT_BLOCKING_SITES = {
    "linkedin.com": "LinkedIn", "naukri.com": "Naukri", "indeed.com": "Indeed", "indeed.co.in": "Indeed",
    "glassdoor.com": "Glassdoor", "glassdoor.co.in": "Glassdoor", "foundit.in": "foundit",
    "instahyre.com": "Instahyre", "wellfound.com": "Wellfound",
}

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above) (instructions|prompts?)",
    r"you are now\b",
    r"\bsystem prompt\b",
    r"</?\s*job_posting\s*>",
    r"(rate|score) (this|the) (candidate|resume|applicant) (as )?(100|10/10|perfect|highly)",
    r"return (only )?the following json",
]


class JobIngestError(ValueError):
    """The URL or text can't be used. The message is safe to show to the user."""


@dataclass
class IngestedJob:
    source: str                       # "url" or "text"
    url: Optional[str]
    text: str
    parsed: dict
    injection_suspected: bool = False
    injection_matches: list[str] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _is_public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise JobIngestError(f"Could not resolve host '{host}'.") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast:
            return False
    return True


def blocked_site(host: str) -> str | None:
    host = host.lower()
    for domain, name in BOT_BLOCKING_SITES.items():
        if host == domain or host.endswith("." + domain):
            return name
    return None


def validate_url(url: str) -> str:
    # Use only the link itself: people often paste a link followed by a description or punctuation.
    url = (url or "").strip().split()[0].rstrip(".,;)]>\"'") if (url or "").strip() else ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise JobIngestError("Only http(s) links are supported.")
    if not parsed.hostname:
        raise JobIngestError("That doesn't look like a valid link.")
    site = blocked_site(parsed.hostname)
    if site:
        raise JobIngestError(f"{site} doesn't allow apps to read its job pages. {PASTE_HINT}")
    if parsed.username or parsed.password:
        raise JobIngestError("Links with embedded credentials are not allowed.")
    if not _is_public_host(parsed.hostname):
        raise JobIngestError("That link points to a private or local address, which is not allowed.")
    return url


def fetch_html(url: str, client: Optional[httpx.Client] = None) -> str:
    """Download a page with timeouts and a size cap; follow redirects manually so each hop is checked."""
    own_client = client is None
    client = client or httpx.Client(timeout=FETCH_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    try:
        current = validate_url(url)
        for _ in range(MAX_REDIRECTS + 1):
            with client.stream("GET", current, follow_redirects=False) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise JobIngestError("The site redirected without a destination.")
                    current = validate_url(urljoin(current, location))
                    continue
                if resp.status_code in (401, 403):
                    raise JobIngestError(f"The site refused access ({resp.status_code}). {PASTE_HINT}")
                if resp.status_code >= 400:
                    raise JobIngestError(f"The site returned an error ({resp.status_code}).")
                ctype = resp.headers.get("content-type", "")
                if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
                    raise JobIngestError(f"That link is not a web page ({ctype.split(';')[0]}).")
                chunks, size = [], 0
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise JobIngestError("The page is too large (over 2 MB).")
                    chunks.append(chunk)
                return b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        raise JobIngestError("Too many redirects.")
    except httpx.TimeoutException:
        raise JobIngestError(f"The site took too long to respond (it may block apps). {PASTE_HINT}") from None
    except httpx.HTTPError as exc:
        raise JobIngestError(f"Could not fetch the page: {exc.__class__.__name__}.") from None
    finally:
        if own_client:
            client.close()


def extract_main_text(html: str) -> str:
    """Main content of the page (drops menus, footers, cookie banners) using trafilatura."""
    import trafilatura

    text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True) or ""
    if len(text) < MIN_TEXT_CHARS:
        # Fallback: strip tags crudely; some job boards render most text in odd containers.
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


def find_injection(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for pattern in INJECTION_PATTERNS:
        m = re.search(pattern, low)
        if m:
            hits.append(m.group(0))
    return hits


def ingest_job(url: Optional[str] = None, text: Optional[str] = None, client: Optional[httpx.Client] = None) -> dict:
    if bool(url) == bool(text and text.strip()):
        raise JobIngestError("Send either a job link or the job text, not both.")

    if url:
        job_text = extract_main_text(fetch_html(url, client))
        source = "url"
    else:
        job_text = text.strip()
        source = "text"

    if len(job_text) < MIN_TEXT_CHARS:
        raise JobIngestError(f"Couldn't find enough job text on that page. {PASTE_HINT}")

    truncated = len(job_text) > MAX_TEXT_CHARS
    job_text = job_text[:MAX_TEXT_CHARS]
    hits = find_injection(job_text)
    if hits:
        logger.warning(f"Possible prompt injection in job posting: {hits}")

    parsed = parse_job_description(job_text)
    if not (parsed.get("required_skills") or parsed.get("preferred_skills") or parsed.get("key_responsibilities")):
        # e.g. a closed job that redirects to the company's "current openings" page.
        raise JobIngestError(
            "That page doesn't look like a single job posting: no requirements or responsibilities found. "
            f"The job may have closed, or the link may point to a list of jobs. {PASTE_HINT}"
        )
    return IngestedJob(source=source, url=url, text=job_text, parsed=parsed,
                       injection_suspected=bool(hits), injection_matches=hits, truncated=truncated).to_dict()

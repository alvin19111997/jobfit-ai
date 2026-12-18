import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_app_writes_to_its_log_file():
    """Regression (B3): an 'unused' import removed in B1 stopped all file logging, and nothing failed.

    Runs in a fresh process, because conftest detaches the file handler for every other test.
    """
    code = (
        "import logging, backend.main\n"
        "hs = logging.getLogger('ats_resume_scorer').handlers\n"
        "print(any(isinstance(h, logging.FileHandler) and h.baseFilename.endswith('ats_scorer.log') for h in hs))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip().endswith("True"), out.stderr[-2000:]

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

# Set before config loads .env, so that tests can never use the real key.
os.environ.update(GOOGLE_API_KEY="", GEMINI_API_KEY="", DEMO_MODE="")

from docintel import config  # noqa: E402

config.setup_tesseract()

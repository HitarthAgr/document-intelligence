"""Settings, read from environment variables (or a .env file)."""
import os
import shutil
from pathlib import Path

import pytesseract
from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
BACKUP_MODEL = os.getenv("BACKUP_MODEL", "gemini-3.6-flash")  # used if the first one fails
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
OCR_LANG = os.getenv("OCR_LANG", "eng")  # e.g. "eng+hin" if that language is installed
OCR_DPI = 300
MAX_SIDE = 5000  # pixels on the longest side of a page image, to limit memory use

DEMO_MAX_FILES = 3
DEMO_MAX_PAGES = 25


def owner_keys() -> list[str]:
    values = (os.getenv("GOOGLE_API_KEY"), os.getenv("GEMINI_API_KEY"))
    return [v.strip() for v in values if v and v.strip()]


def api_key() -> str:
    return next(iter(owner_keys()), "")


def demo_mode() -> bool:
    """True when the app is hosted for the public with the owner's key."""
    return os.getenv("DEMO_MODE", "").strip().lower() in ("true", "1", "yes", "on")


def _limit(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, "")), 0)
    except ValueError:
        return default


def visitor_limit() -> int:
    return _limit("DEMO_VISITOR_LIMIT", 10)


def daily_limit() -> int:
    return _limit("DEMO_DAILY_LIMIT", 100)


def setup_tesseract() -> bool:
    """Point pytesseract at the program. Returns False if it is not installed."""
    candidates = [
        os.getenv("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        str(Path.home() / r"AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            pytesseract.pytesseract.tesseract_cmd = path
            return True
    return False

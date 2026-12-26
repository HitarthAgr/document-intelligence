"""Request limits for the public demo, and keeping API keys out of messages and logs."""
import logging
import re
import threading
from datetime import date, datetime, timezone
from typing import Callable, MutableMapping

from . import config

GOOGLE_KEY = re.compile(r"AIza[\w-]{20,}|\bAQ\.[\w-]{20,}")


class LimitReached(Exception):
    """A demo limit was hit. The message is written for the visitor."""


def _today() -> date:
    return datetime.now(timezone.utc).date()


class DailyCounter:
    """Counts requests from all visitors. Starts again at midnight UTC.

    It lives in memory, so it also starts again when the app restarts.
    """

    def __init__(self, today: Callable[[], date] = _today):
        self._lock = threading.Lock()
        self._today = today
        self._day = today()
        self._used = 0

    def _roll_over(self) -> None:  # call with the lock held
        if self._today() != self._day:
            self._day, self._used = self._today(), 0

    def take(self, limit: int) -> bool:
        """Use up one request. Checking and counting happen in one step."""
        with self._lock:
            self._roll_over()
            if self._used >= limit:
                return False
            self._used += 1
            return True

    def left(self, limit: int) -> int:
        with self._lock:
            self._roll_over()
            return max(limit - self._used, 0)

    def reset(self) -> None:
        with self._lock:
            self._used = 0


DAILY = DailyCounter()  # one per server process, shared by every session


def session_left(state: MutableMapping) -> int:
    return max(config.session_limit() - state.get("requests_used", 0), 0)


def spend_request(state: MutableMapping) -> None:
    """Count one question or field extraction, or raise LimitReached."""
    if not session_left(state):
        raise LimitReached("You have used all your demo requests for this session. "
                           "Add your own Gemini API key on the left to continue.")
    spend_daily()
    state["requests_used"] = state.get("requests_used", 0) + 1


def spend_daily() -> None:
    """Count one request against the daily limit only, or raise LimitReached."""
    if not DAILY.take(config.daily_limit()):
        raise LimitReached("The demo has reached its daily limit. Come back tomorrow, or add "
                           "your own Gemini API key on the left.")


def redact(text: str, *keys: str) -> str:
    """Remove API keys: the ones given, the owner's, and anything shaped like one."""
    for key in {*keys, *config.owner_keys()}:
        if key:
            text = text.replace(key, "[hidden]")
    return GOOGLE_KEY.sub("[hidden]", text)


def hide_keys_in_logs() -> None:
    """Pass every log message and traceback in this process through redact()."""
    original = logging.getLogRecordFactory()
    if getattr(original, "hides_keys", False):
        return

    def factory(*args, **kwargs):
        record = original(*args, **kwargs)
        try:
            message = record.getMessage()
        except Exception:  # a badly formed log call; logging reports it itself
            return record
        clean = redact(message)
        if clean != message:
            record.msg, record.args = clean, ()
        if record.exc_info and record.exc_info[0]:
            trace = logging.Formatter().formatException(record.exc_info)
            if redact(trace) != trace:
                record.exc_text, record.exc_info = redact(trace), None
        return record

    factory.hides_keys = True
    logging.setLogRecordFactory(factory)

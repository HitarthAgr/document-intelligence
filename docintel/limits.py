"""Request limits for the public demo, and keeping API keys out of messages and logs."""
import hashlib
import hmac
import ipaddress
import logging
import re
import secrets
import threading
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
from typing import Callable, Iterator, Mapping, Optional

from . import config

GOOGLE_KEY = re.compile(r"AIza[\w-]{20,}|\bAQ\.[\w-]{20,}")


class LimitReached(Exception):
    """A demo limit was hit. The message is written for the visitor."""


def _today() -> date:
    return datetime.now(timezone.utc).date()


class DailyCounter:
    """Counts requests, in total and per visitor. Starts again at midnight UTC.

    It lives in memory, so it also starts again when the app restarts.
    """

    def __init__(self, today: Callable[[], date] = _today):
        self._lock = threading.Lock()
        self._today = today
        self._day = today()
        self._used = 0
        self._visitors: Counter = Counter()

    def _roll_over(self) -> None:  # call with the lock held
        if self._today() != self._day:
            self._day, self._used = self._today(), 0
            self._visitors.clear()

    def take(self, limit: int, visitor: str = "", visitor_limit: int = 0) -> str:
        """Use up one request. Checking and counting happen in one step.

        Returns the limit that was hit ("visitor" or "daily"), or "" if none was.
        Without a visitor, only the daily limit applies.
        """
        with self._lock:
            self._roll_over()
            if visitor and self._visitors[visitor] >= visitor_limit:
                return "visitor"
            if self._used >= limit:
                return "daily"
            self._used += 1
            if visitor:
                self._visitors[visitor] += 1
            return ""

    def give_back(self, visitor: str = "") -> None:
        with self._lock:
            self._roll_over()
            self._used = max(self._used - 1, 0)
            if self._visitors[visitor]:
                self._visitors[visitor] -= 1

    def left(self, limit: int) -> int:
        with self._lock:
            self._roll_over()
            return max(limit - self._used, 0)

    def visitor_left(self, limit: int, visitor: str) -> int:
        with self._lock:
            self._roll_over()
            return max(limit - self._visitors[visitor], 0)


DAILY = DailyCounter()  # one per server process, shared by every session
_SALT = secrets.token_bytes(16)  # new on every start, so the codes cannot be traced back


def visitor_id(headers: Mapping[str, str], address: Optional[str], session: str) -> str:
    """A code that stays the same when the page is reloaded.

    It is a salted hash of the IP address, so the address itself is not stored.
    Hosts put the visitor's address first in X-Forwarded-For. If no public address
    is known, the session is used: sharing one count between strangers is worse.
    """
    source = "session:" + session
    if (headers.get("Host") or "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1"):
        source = "this computer"
    for value in [address or "", *(headers.get("X-Forwarded-For") or "").split(",")[::-1]]:
        try:
            if ipaddress.ip_address(value.strip()).is_global:
                source = value.strip()
        except ValueError:
            pass
    return hmac.new(_SALT, source.encode(), hashlib.sha256).hexdigest()


@contextmanager
def request(visitor: str = "") -> Iterator[None]:
    """Count one request while the block runs, and give it back if the block fails.

    Pass no visitor to count toward the daily limit only.
    """
    hit = DAILY.take(config.daily_limit(), visitor, config.visitor_limit())
    if hit == "visitor":
        raise LimitReached("You have used all your demo requests for today. "
                           "Add your own Gemini API key on the left to continue.")
    if hit:
        raise LimitReached("The demo has reached its daily limit. Come back tomorrow, or add "
                           "your own Gemini API key on the left.")
    try:
        yield
    except Exception:
        DAILY.give_back(visitor)
        raise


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

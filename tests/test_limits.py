"""Demo limits, key hiding and the image size cap. Nothing here contacts Gemini."""
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from docintel import config, ingest, limits
from docintel.ingest import IngestError, load

FAKE_KEY = "AIza" + "x" * 35


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for name in ("DEMO_MODE", "DEMO_SESSION_LIMIT", "DEMO_DAILY_LIMIT", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_KEY)
    monkeypatch.setattr(limits, "DAILY", limits.DailyCounter())


def make_pdf(pages=1, size=(300, 300)) -> bytes:
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=size)
    for _ in range(pages):
        canvas.drawString(20, 100, "This page has plenty of text, so OCR is not needed.")
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def test_settings(monkeypatch):
    assert not config.demo_mode()
    assert (config.session_limit(), config.daily_limit()) == (10, 100)
    monkeypatch.setenv("DEMO_MODE", "True")
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "3")
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "not a number")
    assert config.demo_mode()
    assert (config.session_limit(), config.daily_limit()) == (3, 100)


def test_daily_counter_never_goes_over_with_many_threads():
    counter = limits.DailyCounter()
    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(lambda _: counter.take(100), range(2000)))
    assert sum(results) == 100 and counter.left(100) == 0


def test_daily_counter_starts_again_the_next_day():
    day = [date(2026, 1, 1)]
    counter = limits.DailyCounter(lambda: day[0])
    assert counter.take(1) and not counter.take(1)
    day[0] = date(2026, 1, 2)
    assert counter.left(1) == 1 and counter.take(1)


def test_session_and_daily_limits(monkeypatch):
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "2")
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "3")
    first, second = {}, {}
    limits.spend_request(first)
    limits.spend_request(first)
    with pytest.raises(limits.LimitReached, match="this session"):
        limits.spend_request(first)
    assert limits.DAILY.left(3) == 1  # the refused request was not counted
    limits.spend_daily()
    with pytest.raises(limits.LimitReached, match="daily limit"):
        limits.spend_request(second)
    assert limits.session_left(second) == 2


def test_redact(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "an-unusual-owner-key")
    text = f"owner an-unusual-owner-key, visitor my-own, other {FAKE_KEY}."
    assert limits.redact(text, "my-own") == "owner [hidden], visitor [hidden], other [hidden]."
    assert limits.redact("nothing secret", "") == "nothing secret"


def test_keys_are_hidden_in_logs_and_tracebacks():
    original = logging.getLogRecordFactory()
    output = io.StringIO()
    logger, handler = logging.getLogger("test_keys"), logging.StreamHandler(output)
    logger.addHandler(handler)
    try:
        limits.hide_keys_in_logs()
        logger.error("Rejected key %s", FAKE_KEY)
        try:
            raise RuntimeError(f"Bad header {FAKE_KEY}")
        except RuntimeError:
            logger.exception("Request failed")
        logger.error("%s is %d", "answer", 42)
    finally:
        logging.setLogRecordFactory(original)
        logger.removeHandler(handler)
    text = output.getvalue()
    assert FAKE_KEY not in text and "Rejected key [hidden]" in text
    assert "RuntimeError: Bad header [hidden]" in text and "answer is 42" in text


def test_page_limit_applies_only_when_given():
    data = make_pdf(26)
    with pytest.raises(IngestError, match="26 pages"):
        load("long.pdf", data, max_pages=25)
    assert len(load("long.pdf", data).pages) == 26
    assert len(load("ok.pdf", make_pdf(25), max_pages=25).pages) == 25


@pytest.fixture
def ocr_sizes(monkeypatch):
    """Record the size of each image sent to OCR, without running Tesseract."""
    sizes = []

    def fake_ocr(image):
        sizes.append(image.size)
        return [], [], image, 0.0

    monkeypatch.setattr(ingest, "ocr_image", fake_ocr)
    return sizes


@pytest.mark.parametrize("size, expected", [
    ((6000, 3000), (5000, 2500)),
    ((2000, 8000), (1250, 5000)),
    ((1000, 4000), (1250, 5000)),  # small images are enlarged, but not past the cap
    ((2000, 3000), (2000, 3000)),
])
def test_large_images_are_shrunk_before_ocr(ocr_sizes, size, expected):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "PNG")
    load("photo.png", buffer.getvalue())
    assert ocr_sizes == [expected]


def test_large_pdf_page_is_drawn_small(ocr_sizes, monkeypatch):
    drawn = []
    real = ingest._render
    monkeypatch.setattr(ingest, "_render", lambda *a: drawn.append(real(*a)) or drawn[-1])
    load("poster.pdf", make_pdf(size=(2400, 3600)), force_ocr=True)
    assert max(drawn[0].size) <= config.MAX_SIDE + 1  # never created at 15000 pixels
    assert 4990 <= max(ocr_sizes[0]) <= config.MAX_SIDE

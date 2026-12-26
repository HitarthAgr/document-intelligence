"""The app in demo mode, with fake Gemini classes and no real API calls."""
import functools
import io
from pathlib import Path

import pytest
import streamlit as st
from reportlab.pdfgen.canvas import Canvas
from streamlit.testing.v1 import AppTest

from docintel import ingest, limits, llm

APP = str(Path(__file__).resolve().parent.parent / "app.py")
OWNER = "owner-secret-key"
VISITOR = "visitor-secret-key"


@functools.lru_cache(maxsize=None)
def read_once(name, data, force_ocr, max_pages, real=ingest.load):
    """Read each file for real, but only once per test run, because OCR is slow."""
    return real(name, data, force_ocr, max_pages=max_pages)


class FakeGemini:
    """Records which key was used for each call."""

    def __init__(self):
        self.built, self.chats, self.error = [], [], None

    def embedder(self, key):
        gemini = self

        class FakeEmbedder:
            def embed_documents(self, texts):
                gemini.built.append(key)
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        return FakeEmbedder()

    def chat_model(self, key):
        gemini = self

        class FakeChat:
            def with_structured_output(self, schema):
                self.schema = schema
                return self

            def invoke(self, messages):
                gemini.chats.append(key)
                if gemini.error:
                    raise gemini.error
                if self.schema is llm.Reply:
                    return llm.Reply(found=True, answer="Five years.")
                return self.schema()

        return FakeChat()


@pytest.fixture
def gemini(monkeypatch):
    for name in ("DEMO_SESSION_LIMIT", "DEMO_DAILY_LIMIT", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", OWNER)
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setattr(limits, "DAILY", limits.DailyCounter())
    fake = FakeGemini()
    monkeypatch.setattr(llm, "Embedder", fake.embedder)
    monkeypatch.setattr(llm, "chat_model", fake.chat_model)
    monkeypatch.setattr(ingest, "load", lambda name, data, force_ocr, progress, max_pages:
                        read_once(name, data, force_ocr, max_pages))
    st.cache_resource.clear()
    yield fake
    st.cache_resource.clear()


def start() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    return app


def question(app, text="How long are frames covered?"):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


def press_extract(app):
    next(b for b in app.button if b.label == "Extract fields").click().run()
    assert not app.exception


def shown(app) -> str:
    """Everything the app put on the page, as text."""
    return repr(app.main) + repr(app.sidebar)


def requests_left(app) -> str:
    return next((x.value for x in app.sidebar.info), "")


def test_requests_are_counted_and_limited(gemini, monkeypatch):
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "2")
    app = start()
    assert app.sidebar.toggle[0].value is True  # sample files
    assert "2 for you, 99 today" in requests_left(app)  # the index used one of the day's
    question(app)
    assert "1 for you, 98 today" in requests_left(app)
    press_extract(app)
    assert "0 for you, 97 today" in requests_left(app)
    question(app)
    press_extract(app)
    assert gemini.chats == [OWNER, OWNER]
    assert any("this session" in w.value for w in app.warning)


def test_sample_index_is_shared_between_visitors(gemini):
    start()
    second = start()
    assert gemini.built == [OWNER]
    assert "10 for you, 99 today" in requests_left(second)


def test_daily_limit_covers_all_visitors(gemini, monkeypatch):
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "2")
    question(start())
    second = start()
    assert "0 for you, 0 today" in requests_left(second)
    question(second)
    assert gemini.chats == [OWNER]
    assert any("daily limit" in w.value for w in second.warning)


def test_index_falls_back_to_keywords_at_the_daily_limit(gemini, monkeypatch):
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "0")
    app = start()
    assert gemini.built == []
    assert any("keywords only" in w.value for w in app.warning)


def test_own_key_removes_request_limits_and_rebuilds_the_index(gemini, monkeypatch):
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "0")
    app = start()
    assert app.sidebar.text_input[0].value == ""  # the owner's key is not filled in
    app.sidebar.text_input[0].set_value(VISITOR).run()
    assert gemini.built == [OWNER, VISITOR]
    question(app)
    question(app)
    assert gemini.chats == [VISITOR, VISITOR]
    assert requests_left(app) == "" and limits.DAILY.left(100) == 99


def test_empty_custom_fields_do_not_use_a_request(gemini):
    app = start()
    next(s for s in app.selectbox if s.label == "Type").set_value("My own fields").run()
    press_extract(app)
    assert any("at least one field" in e.value for e in app.error)
    assert "10 for you" in requests_left(app)


@pytest.mark.parametrize("key", [OWNER, VISITOR])
@pytest.mark.parametrize("kind", [RuntimeError, ValueError])
def test_keys_are_never_shown(gemini, capfd, caplog, key, kind):
    gemini.error = kind(f"Something broke for api_key:{key}")
    app = start()
    if key == VISITOR:
        app.sidebar.text_input[0].set_value(VISITOR).run()
    question(app)
    assert app.error and key not in "".join(e.value for e in app.error)
    press_extract(app)
    assert app.error and key not in "".join(e.value for e in app.error)
    assert OWNER not in shown(app)
    output = capfd.readouterr()
    assert key not in output.out + output.err + caplog.text


def test_changing_the_key_rebuilds_the_index_without_demo_mode(gemini, monkeypatch):
    monkeypatch.delenv("DEMO_MODE")
    monkeypatch.delenv("GOOGLE_API_KEY")
    app = start()
    app.sidebar.toggle[0].set_value(True).run()
    for key in ("first", "second"):
        app.sidebar.text_input[0].set_value(key).run()
    question(app)  # the same key again, so no rebuild
    assert gemini.built == ["first", "second"]


def test_no_limits_without_demo_mode(gemini, monkeypatch):
    monkeypatch.delenv("DEMO_MODE")
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "0")
    monkeypatch.setenv("DEMO_DAILY_LIMIT", "0")
    app = start()
    assert app.sidebar.toggle[0].value is False
    app.sidebar.toggle[0].set_value(True).run()
    question(app)
    press_extract(app)
    assert gemini.chats == [OWNER, OWNER]
    assert requests_left(app) == "" and limits.DAILY.left(100) == 100


class Upload(io.BytesIO):
    def __init__(self, name, pages=1):
        super().__init__()
        canvas = Canvas(self)
        for _ in range(pages):
            canvas.drawString(50, 500, f"{name} has enough text here that OCR is not needed.")
            canvas.showPage()
        canvas.save()
        self.name = name


@pytest.mark.parametrize("demo, expected", [
    ("true", ["a.pdf", "c.pdf"]),  # b is too long and d is the fourth file
    ("false", ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]),
])
def test_upload_limits(gemini, monkeypatch, demo, expected):
    monkeypatch.setenv("DEMO_MODE", demo)
    files = [Upload("a.pdf"), Upload("b.pdf", 26), Upload("c.pdf"), Upload("d.pdf")]
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: files)
    app = start()
    app.sidebar.toggle[0].set_value(False).run()
    assert [d.name for d in app.session_state.docs.values()] == expected
    errors = "".join(e.value for e in app.sidebar.error)
    assert ("26 pages" in errors) == (demo == "true")

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_without_a_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    app.sidebar.toggle[0].set_value(True).run()
    assert not app.exception and len(app.tabs) == 3
    app.chat_input[0].set_value("How long are frames covered?").run()
    assert not app.exception
    assert any("five years" in x.value for x in app.text)

"""Smoke-test the Streamlit UI with Streamlit's own AppTest harness (no browser, no network)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


def test_app_renders_and_reports_missing_keys(monkeypatch, tmp_path):
    # run where no .env exists, so the developer's real keys can't leak into the test
    monkeypatch.chdir(tmp_path)
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    monkeypatch.setenv("STORE_DB", str(tmp_path / "st.sqlite"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    from talent_scout.config import get_settings

    get_settings.cache_clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Talent Market Scout"
    assert any("Missing keys" in e.value for e in at.sidebar.error)
    get_settings.cache_clear()

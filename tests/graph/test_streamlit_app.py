"""Smoke-test the Streamlit UI with Streamlit's own AppTest harness (no browser, no network)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


def test_app_renders_and_reports_missing_keys(monkeypatch, tmp_path):
    # run where no .env exists, so the developer's real keys can't leak into the test
    monkeypatch.chdir(tmp_path)
    import talent_scout.config as config_mod

    monkeypatch.setattr(config_mod, "PROJECT_ENV", tmp_path / "no.env")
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


def test_app_runs_a_request_end_to_end_with_fakes(monkeypatch, tmp_path):
    """Drive the real UI script: example button -> plan review -> approve -> results tabs."""
    import streamlit as st

    import talent_scout.session as session_mod
    from talent_scout.graph.builder import build_graph, memory_persistence
    from talent_scout.graph.context import ScoutContext
    from talent_scout.schemas.request import HiringRequest
    from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings

    monkeypatch.chdir(tmp_path)
    import talent_scout.config as config_mod

    monkeypatch.setattr(config_mod, "PROJECT_ENV", tmp_path / "no.env")
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "test")
    request = HiringRequest(
        role="Data Analyst",
        location_text="Bangalore",
        city="Bangalore",
        region="Karnataka",
        country="in",
    )

    def fake_build_app(settings=None):
        graph = build_graph(*memory_persistence())

        def context(review_plan=None):
            return ScoutContext(
                llm=ScriptedLLM(default_handlers(request)),
                jobs=FakeJobs({"data analyst": make_postings(60)}),
                now=lambda: NOW,
                fx_lookup=lambda a, b: None,
                review_plan=review_plan,
            )

        return graph, context

    monkeypatch.setattr(session_mod, "build_app", fake_build_app)
    from talent_scout.config import get_settings

    get_settings.cache_clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    next(b for b in at.button if b.label == "Data Analyst, Bangalore").click().run()
    assert not at.exception
    assert any("Check the search plan" in s.value for s in at.subheader)
    next(b for b in at.button if b.label == "Approve and search").click().run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Brief", "Evidence", "How this was made", "Download"]
    assert any("Findings" in s.value for s in at.subheader)
    st.cache_resource.clear()
    get_settings.cache_clear()


def _fake_app(monkeypatch, tmp_path, request, fail_schemas=()):
    """Point the UI at the scripted LLM and fake jobs API (no keys, no network)."""
    import streamlit as st

    import talent_scout.config as config_mod
    import talent_scout.session as session_mod
    from talent_scout.config import get_settings
    from talent_scout.graph.builder import build_graph, memory_persistence
    from talent_scout.graph.context import ScoutContext
    from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod, "PROJECT_ENV", tmp_path / "no.env")
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "test")

    def fake_build_app(settings=None):
        graph = build_graph(*memory_persistence())

        def context(review_plan=None):
            return ScoutContext(
                llm=ScriptedLLM(default_handlers(request), fail_schemas=set(fail_schemas)),
                jobs=FakeJobs({request.role.lower(): make_postings(60)}),
                now=lambda: NOW,
                fx_lookup=lambda a, b: None,
                review_plan=review_plan,
            )

        return graph, context

    monkeypatch.setattr(session_mod, "build_app", fake_build_app)
    get_settings.cache_clear()
    st.cache_resource.clear()


def test_one_option_question_is_an_editable_answer_and_forms_go_once_submitted(
    monkeypatch, tmp_path
):
    """Live-run findings: a "Whole of <state>?" question showed a one-option radio, and a
    submitted pause form (with live buttons) stayed on screen while the agent worked."""
    import streamlit as st

    from talent_scout.config import get_settings
    from talent_scout.schemas.request import ClarityAssessment, HiringRequest

    utah = HiringRequest(role="Data Analyst", location_text="Utah", region="Utah", country="us")
    # the clarity model is down, so the code heuristic asks "whole state or a city?"
    _fake_app(monkeypatch, tmp_path, utah, fail_schemas=[ClarityAssessment])
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("Data Analyst, Utah")
    next(b for b in at.button if b.label == "Research this role").click().run()
    assert not at.exception, at.exception
    assert any("A few questions" in s.value for s in at.subheader)
    assert len(at.radio) == 0  # no state city list for Utah: one suggestion, so no radio
    answer = next(t for t in at.text_input if t.label == "Your answer")
    assert answer.value == "Whole of Utah"

    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception, at.exception
    # the clarify form is gone; the next pause (plan review) is what is on screen
    assert not any("A few questions" in s.value for s in at.subheader)
    assert any("Check the search plan" in s.value for s in at.subheader)

    next(b for b in at.button if b.label == "Approve and search").click().run()
    assert not at.exception, at.exception
    assert not any(b.label == "Approve and search" for b in at.button)
    # the skills card holds words, not a number: it gets the smaller, wrapping style
    assert any('class="n words"' in m.value for m in at.markdown)
    st.cache_resource.clear()
    get_settings.cache_clear()


def test_theme_colours_match_the_app_palette():
    """Deployed app: primary buttons were Streamlit's default red, not the palette's accent."""
    import re
    import tomllib

    root = Path(APP).parents[1]
    theme = tomllib.loads((root / ".streamlit" / "config.toml").read_text("utf-8"))["theme"]
    css = dict(re.findall(r"--(\w+):\s*(#[0-9A-Fa-f]{6})", Path(APP).read_text("utf-8")))
    assert theme["base"] == "light"
    assert theme["primaryColor"].upper() == css["accent"].upper()
    assert theme["textColor"].upper() == css["ink"].upper()
    assert theme["secondaryBackgroundColor"].upper() == css["surface"].upper()


def test_start_page_reads_plainly(monkeypatch, tmp_path):
    """Deployed app: the fourth example was cut short in a row of four, the sidebar showed a raw
    "visitor-..." user id, and nothing said how long a run takes."""
    import streamlit as st

    from talent_scout.config import get_settings
    from talent_scout.schemas.request import HiringRequest

    request = HiringRequest(role="Data Analyst", location_text="Bangalore", country="in")
    _fake_app(monkeypatch, tmp_path, request)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception

    # every example is a full-label button, two to a row
    examples = ["Data Analyst, Bangalore", "Engineer, Texas", "Registered Nurse, London"]
    examples.append("Senior Software Engineer, Austin")
    labels = [b.label for b in at.main.button]
    assert all(e in labels for e in examples)
    assert {c.weight for c in at.main.columns} == {0.5}

    # the preference id is kept, but out of the way and named by what it does
    [advanced] = at.sidebar.expander
    assert advanced.label == "Advanced"
    [name] = advanced.text_input
    assert name.label == "Name for your saved settings" and name.value.startswith("visitor-")
    assert not any("User id" in t.label for t in at.text_input)

    # what to expect, honest about the pauses: plan review is mentioned only when it is on
    note = next(c.value for c in at.caption if "A run usually takes" in c.value)
    assert "up to two rounds of quick questions" in note and "search plan" in note
    at.sidebar.toggle[0].set_value(False).run()
    note = next(c.value for c in at.caption if "A run usually takes" in c.value)
    assert "search plan" not in note

    # an empty request says what is missing instead of doing nothing
    next(b for b in at.button if b.label == "Research this role").click().run()
    assert any("Type a role and a place first" in w.value for w in at.warning)
    st.cache_resource.clear()
    get_settings.cache_clear()


def test_cancelled_run_offers_a_new_run_on_the_page(monkeypatch, tmp_path):
    """The sidebar is hidden on a phone, so the end state carries its own way back."""
    import streamlit as st

    from talent_scout.config import get_settings
    from talent_scout.schemas.request import HiringRequest

    request = HiringRequest(
        role="Data Analyst", location_text="Bangalore", city="Bangalore", country="in"
    )
    _fake_app(monkeypatch, tmp_path, request)
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.button if b.label == "Data Analyst, Bangalore").click().run()
    next(b for b in at.button if b.label == "Cancel run").click().run()
    assert not at.exception, at.exception
    assert any("Run cancelled" in i.value for i in at.info)
    at.button(key="new_run_main").click().run()
    assert not at.exception, at.exception
    assert any(b.label == "Research this role" for b in at.button)
    st.cache_resource.clear()
    get_settings.cache_clear()

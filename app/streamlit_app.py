"""Minimal web UI for the Talent Market Scout Agent.

Run:  uv run streamlit run app/streamlit_app.py

The thread id is kept in the URL (?thread=...), so refreshing the page mid-pause reloads the
pending question from the SQLite checkpoint instead of losing the run.
"""

from __future__ import annotations

import json
import os

import streamlit as st

# Streamlit Community Cloud provides keys via st.secrets; map them onto the environment that
# pydantic-settings reads. Locally, .env is used instead.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str | int | float | bool):
            os.environ.setdefault(_k.upper(), str(_v))
except Exception:  # no secrets file locally
    pass

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.graph.nodes.intake import PREFS_KEY, PREFS_NAMESPACE  # noqa: E402
from talent_scout.schemas.request import UserPrefs  # noqa: E402
from talent_scout.session import (  # noqa: E402
    NODE_LABELS,
    RunResult,
    ScoutSession,
    build_app,
    missing_keys,
)

st.set_page_config(page_title="Talent Market Scout", layout="wide")


@st.cache_resource
def _app():
    return build_app()


def _saved_review_pref(user_id: str) -> bool:
    """The plan-review preference this user saved in the LangGraph Store (default on)."""
    graph, _ = _app()
    item = graph.store.get((PREFS_NAMESPACE, user_id or "anonymous"), PREFS_KEY)
    return UserPrefs.model_validate(item.value).review_plan if item else True


def _session(review_plan: bool) -> ScoutSession:
    graph, make_context = _app()
    thread = st.query_params.get("thread")
    return ScoutSession(graph, make_context(review_plan), thread_id=thread)


def _missing_keys() -> list[str]:
    return missing_keys(get_settings())


def _run(fn, *args) -> RunResult:
    with st.status("Working...", expanded=True) as status:

        def on_event(node: str, update: dict) -> None:
            label = NODE_LABELS.get(node, node)
            if node == "process_postings":
                label += f": {len(update.get('relevant_ids', []))} relevant"
            status.write(label)

        result = fn(*args, on_event)
        status.update(
            label="Paused for your input" if result.status == "needs_input" else "Finished",
            state="complete",
        )
    return result


# ---- sidebar ------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User id (for remembered preferences)", value="demo-user")
    review_plan = st.toggle(
        "Review the search plan before fetching", value=_saved_review_pref(user_id)
    )
    if st.button("Start a new run"):
        st.query_params.clear()
        st.session_state.pop("result", None)
        st.rerun()
    missing = _missing_keys()
    if missing:
        st.error("Missing keys: " + ", ".join(missing) + ". Add them to .env (or app secrets).")

st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings.")

session = _session(review_plan)
result: RunResult | None = st.session_state.get("result")
if result is None and "thread" in st.query_params:
    result = session.current()  # page refresh: reload from the checkpoint

# ---- start --------------------------------------------------------------------------------------
if result is None:
    with st.form("request"):
        raw = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
        go = st.form_submit_button("Research this role", disabled=bool(_missing_keys()))
    if go and raw.strip():
        st.query_params["thread"] = session.thread_id
        result = _run(session.start, raw.strip(), user_id)
        st.session_state["result"] = result
        st.rerun()
    st.stop()

# ---- pauses -------------------------------------------------------------------------------------
if result.status == "needs_input":
    payload = result.interrupt
    if payload["type"] == "clarify":
        st.subheader(f"A few questions first (round {payload['round']})")
        st.write(f"Request: **{payload['request']}**")
        with st.form("clarify"):
            answers = {}
            for q in payload["questions"]:
                st.markdown(
                    f"**{q['question']}**  \n<small>{q['why']}</small>", unsafe_allow_html=True
                )
                # The free-text box is always shown: widgets inside a form don't rerun the script
                # until submit, so a box revealed by picking "Other" would arrive empty.
                choice = (
                    st.radio(
                        "Choose",
                        q["options"],
                        key=f"c_{q['id']}",
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    if q["options"]
                    else ""
                )
                typed = st.text_input(
                    "Or type your own answer" if q["options"] else "Your answer",
                    key=f"o_{q['id']}",
                )
                answers[q["id"]] = typed.strip() or choice
            if st.form_submit_button("Continue"):
                st.session_state["result"] = _run(session.resume, answers)
                st.rerun()
    elif payload["type"] == "review_plan":
        plan = payload["plan"]
        st.subheader("Review the search plan")
        if payload.get("error"):
            st.error(payload["error"])
        with st.form("plan"):
            variants = st.text_area(
                "Title variants (one per line)", "\n".join(plan["title_variants"])
            )
            exclude = st.text_input(
                "Exclude title words (comma-separated)", ", ".join(plan["exclude_terms"])
            )
            c1, c2, c3 = st.columns(3)
            days = c1.number_input("Max posting age (days)", 1, 120, plan["max_days_old"])
            target = c2.number_input("Target postings", 10, 400, plan["target_postings"])
            radius = c3.number_input("Radius km (0 = none)", 0, 250, plan["distance_km"] or 0)
            st.caption(f"Location: {plan['where'] or 'whole country'} ({plan['country_code']})")
            approve, cancel = st.columns(2)
            ok = approve.form_submit_button("Approve and fetch", type="primary")
            stop = cancel.form_submit_button("Cancel run")
        if ok:
            changes = {
                "title_variants": [v.strip() for v in variants.splitlines() if v.strip()],
                "exclude_terms": [w.strip() for w in exclude.split(",") if w.strip()],
                "max_days_old": int(days),
                "target_postings": int(target),
                "distance_km": int(radius) or None,
            }
            changed = {k: v for k, v in changes.items() if v != plan.get(k)}
            decision = {"action": "edit", "changes": changed} if changed else "approve"
            st.session_state["result"] = _run(session.resume, decision)
            st.rerun()
        if stop:
            st.session_state["result"] = _run(session.resume, "cancel")
            st.rerun()
    st.stop()

# ---- end states ---------------------------------------------------------------------------------
if result.status == "aborted":
    st.error(result.values.get("abort_reason") or "The run stopped.")
    st.stop()
if result.status == "cancelled":
    st.info("Run cancelled at plan review.")
    st.stop()

brief = result.values["brief"]
notes = brief.run_notes
c1, c2, c3, c4 = st.columns(4)
c1.metric("Relevant postings", notes.postings_relevant)
c2.metric("Analysed in depth", notes.postings_analysed)
c3.metric("Hiring outlook", brief.hiring_outlook.label.value)
band = brief.recommendations.salary_band
c4.metric("Median pay", f"{band.currency} {band.median:,.0f}" if band else "n/a")
if not notes.enough_postings:
    st.warning("Below the reliability threshold: findings are directional.")

st.markdown(result.values["brief_markdown"])
d1, d2 = st.columns(2)
d1.download_button(
    "Download JSON", brief.model_dump_json(indent=2), "brief.json", "application/json"
)
d2.download_button(
    "Download Markdown", result.values["brief_markdown"], "brief.md", "text/markdown"
)

with st.expander("Evidence: relevant postings"):
    postings = result.values.get("postings") or {}
    rows = [
        {
            "id": p.id,
            "title": p.title,
            "company": p.company,
            "location": p.location_display,
            "posted": p.created.date() if p.created else None,
            "url": p.url,
        }
        for pid in result.values.get("relevant_ids", [])
        if (p := postings.get(pid))
    ]
    st.dataframe(rows, use_container_width=True)
with st.expander("Raw state (debug)"):
    st.code(
        json.dumps(
            {
                "thread": session.thread_id,
                "excluded": result.values.get("excluded"),
                "warnings": notes.warnings,
            },
            indent=1,
            default=str,
        )[:20000]
    )

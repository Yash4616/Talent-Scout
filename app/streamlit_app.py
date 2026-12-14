"""Web UI for the Talent Market Scout Agent.

Run:  uv run streamlit run app/streamlit_app.py

The thread id is kept in the URL (?thread=...), so refreshing the page mid-pause reloads the
pending question from the SQLite checkpoint instead of losing the run.
"""

from __future__ import annotations

import html
import os
import queue
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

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

EXAMPLES = [
    "Data Analyst, Bangalore",
    "Engineer, Texas",
    "Registered Nurse, London",
    "Senior Software Engineer, Austin",
]
EXAMPLES_PER_ROW = 2


def run_length_note(review_plan: bool) -> str:
    """What to expect before starting. Measured uncached runs take 3 to 4 minutes, a large market
    (Registered Nurse, Texas: 355 relevant postings, 120 read in depth) 3.5 minutes; cached
    re-runs are faster. The run time limit (RUN_TIME_LIMIT_S, 300 s of active time by default)
    stops new model work, not the run. Clarify asks only when the request is
    unclear, in at most MAX_CLARIFY_ROUNDS rounds; plan review pauses only when it is on."""
    note = (
        "A run usually takes 2 to 4 minutes. If the request "
        "is unclear, you'll get up to two rounds of quick questions first"
    )
    if review_plan:
        return note + ", and you'll be asked to check the search plan before it searches."
    return note + "."


# The outlook measures employer demand pressure; postings say nothing about candidate supply.
OUTLOOK_STYLE = {
    "Favourable": (
        "good",
        "Low demand pressure: few employers are competing for these candidates.",
    ),
    "Competitive": (
        "mid",
        "Many employers are hiring this role. Expect to compete for candidates.",
    ),
    "Hard to fill": (
        "bad",
        "Heavy, broad and fresh demand. Plan for a longer search or a stronger offer.",
    ),
}

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
:root {
  --ink: #1C2536; --slate: #5A6478; --rule: #D9DEE7; --surface: #F4F6F9;
  --accent: #2F5BBA; --good: #1F7A5C; --mid: #A86B12; --bad: #A83A32;
}
html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton, h1, h2, h3, h4 {
  font-family: 'Public Sans', system-ui, sans-serif;
}
h1 { font-weight: 700; letter-spacing: -0.02em; color: var(--ink); }
.block-container { max-width: 1120px; padding-top: 2.2rem; }
.lede { color: var(--slate); font-size: 1.05rem; max-width: 62ch; margin: -0.6rem 0 1.4rem; }
.verdict {
  border-left: 6px solid var(--tone); background: var(--surface);
  padding: 1.1rem 1.4rem 1.2rem; margin: 0.4rem 0 1.2rem; border-radius: 2px 8px 8px 2px;
}
.verdict .where { color: var(--slate); font-size: 0.95rem; margin-bottom: 0.15rem; }
.verdict .label {
  color: var(--tone); font-size: 2.6rem; font-weight: 700; line-height: 1.1;
  letter-spacing: -0.02em;
}
.verdict .meaning { color: var(--ink); font-size: 1.02rem; margin: 0.35rem 0 0.5rem; max-width: 70ch; }
.verdict .reason { color: var(--slate); font-size: 0.95rem; max-width: 75ch; }
.tone-none { --tone: var(--slate); }
.tone-good { --tone: var(--good); } .tone-mid { --tone: var(--mid); } .tone-bad { --tone: var(--bad); }
.figures { display: flex; flex-wrap: wrap; gap: 0; border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule); margin-bottom: 1.2rem; }
.figure { flex: 1 1 150px; padding: 0.8rem 1rem 0.8rem 0; }
.figure + .figure { padding-left: 1rem; border-left: 1px solid var(--rule); }
.figure .n { font-size: 1.6rem; font-weight: 600; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.figure .k { font-size: 0.85rem; color: var(--slate); }
.figure { min-width: 0; }
/* words, not a number (e.g. the top skills): smaller, and wrapped inside the card */
.figure .n.words { font-size: 1.05rem; line-height: 1.35; overflow-wrap: anywhere; }
.conf { display: inline-block; font-size: 0.78rem; font-weight: 600; padding: 0.05rem 0.5rem;
  border-radius: 999px; border: 1px solid currentColor; }
.conf-High { color: var(--good); } .conf-Medium { color: var(--mid); } .conf-Low { color: var(--bad); }
.insight { padding: 0.7rem 0; border-bottom: 1px solid var(--rule); }
.insight .t { color: var(--ink); font-size: 1rem; }
.insight .why { color: var(--slate); font-size: 0.85rem; margin-top: 0.2rem; }
.summary { font-size: 1.08rem; line-height: 1.6; color: var(--ink); max-width: 75ch; }
</style>
""",
    unsafe_allow_html=True,
)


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


def _step_label(node: str, update: dict | None = None) -> str:
    label = NODE_LABELS.get(node, node.replace("_", " ").capitalize())
    if update is None:
        return label
    if node == "process_postings":
        label += f": {len(update.get('relevant_ids', []))} relevant"
    elif node in ("run_tools", "fetch_direct"):
        label += f": {len(update.get('postings') or {})} new"
    return label


def _run(fn, *args) -> RunResult:
    """Run the graph until it pauses or finishes, listing each step with the time it ended.

    The graph runs in a worker thread, so this (the script) thread can keep the status line
    current: it names the step in progress and ticks the elapsed seconds while a model call runs,
    rather than showing the last finished step for a minute. Only this thread touches Streamlit.
    """
    started = time.perf_counter()
    events: queue.SimpleQueue = queue.SimpleQueue()
    running: dict[str, int] = {}  # steps in progress (parallel analysis batches are counted)
    with st.status("Working on it. Keep this tab open until it finishes.", expanded=True) as status:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                fn,
                *args,
                on_event=lambda node, update: events.put((node, update)),
                on_start=lambda node: events.put((node, None)),
            )
            current = "Starting"
            while True:
                finished = future.done()
                while not events.empty():
                    node, update = events.get()
                    elapsed = time.perf_counter() - started
                    if update is None:  # a step began
                        running[node] = running.get(node, 0) + 1
                        continue
                    running[node] = max(running.get(node, 1) - 1, 0)
                    line = _step_label(node, update)
                    status.write(
                        f"{line}  \n<small>{elapsed:.1f} s</small>", unsafe_allow_html=True
                    )
                    current = line
                active = [n for n, k in running.items() if k]
                if active:
                    k = running[active[-1]]
                    current = _step_label(active[-1]) + (f" ({k} running)" if k > 1 else "")
                status.update(label=f"{current} ... {time.perf_counter() - started:.0f} s")
                if finished:
                    break
                time.sleep(0.5)
            result = future.result()
        elapsed = time.perf_counter() - started
        done = "Paused for your input" if result.status == "needs_input" else "Finished"
        status.update(label=f"{done} after {elapsed:.0f} s", state="complete", expanded=False)
    return result


def _submit(kind: str, value=None, note: str = "") -> None:
    """Remember what the user submitted and rerun at once. The next script run shows `note`
    in place of the form and drives the graph, so a submitted form, with its buttons still
    live, does not stay on screen for the minutes the agent then works."""
    st.session_state["pending"] = (kind, value, note)
    st.rerun()


def _new_run() -> None:
    st.query_params.clear()
    st.session_state.pop("result", None)
    st.rerun()


def _start(raw: str) -> None:
    st.query_params["thread"] = session.thread_id
    _submit("start", raw, f"Researching **{html.escape(raw)}**.")


# ---- sidebar ------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    # A per-browser-session default, so one visitor's saved currency or plan-review choice is
    # not applied to the next visitor of a shared deployment.
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = f"visitor-{uuid.uuid4().hex[:8]}"
    review_plan = st.toggle(
        "Let me check the search plan before it searches",
        # the saved-settings name (in Advanced, below): session state already holds its value
        value=_saved_review_pref(st.session_state["user_id"]),
    )
    # The LangGraph Store keeps preferences per user_id. A recruiter rarely needs to see the
    # id, so it is tucked away and named by what it does.
    with st.expander("Advanced"):
        user_id = st.text_input(
            "Name for your saved settings",
            key="user_id",
            help="The pay currency you ask for and your plan-review choice are saved under "
            "this name. Type the same name on a later visit to get them back.",
        )
    if st.button("Start a new run", use_container_width=True):
        _new_run()
    missing = _missing_keys()
    if missing:
        st.error("Missing keys: " + ", ".join(missing) + ". Add them to .env (or app secrets).")
    st.caption(
        "Data: live postings from the Adzuna jobs API. Every number in a brief is computed "
        "from those postings and checked before it is shown."
    )

st.title("Talent Market Scout")
st.markdown(
    '<p class="lede">Type a role and a place. The agent reads live job postings and returns '
    "a hiring brief: demand, pay, skills and how hard the role will be to fill.</p>",
    unsafe_allow_html=True,
)

session = _session(review_plan)
pending = st.session_state.pop("pending", None)
if pending is not None:  # a form was just submitted: run the step it asked for
    kind, value, note = pending
    st.markdown(note)
    if kind == "start":
        st.session_state["result"] = _run(session.start, value, user_id)
    elif kind == "continue":
        st.session_state["result"] = _run(session.continue_run)
    else:
        st.session_state["result"] = _run(session.resume, value)
    st.rerun()
result: RunResult | None = st.session_state.get("result")
if result is None and "thread" in st.query_params:
    result = session.current()  # page refresh: reload from the checkpoint

# ---- start --------------------------------------------------------------------------------------
if result is None:
    blocked = bool(_missing_keys())
    if blocked:  # the details are in the sidebar, which a phone hides
        st.error("Research is unavailable: the app's API keys are not set (see the sidebar).")
    with st.form("request"):
        raw = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
        go = st.form_submit_button("Research this role", type="primary", disabled=blocked)
    st.caption(run_length_note(review_plan))
    st.caption("Or try one of these")
    # Two to a row: one row of four cut the longer examples short at desktop width. Columns
    # stack on a phone, so each button then gets the full width.
    for i in range(0, len(EXAMPLES), EXAMPLES_PER_ROW):
        row = EXAMPLES[i : i + EXAMPLES_PER_ROW]
        for col, example in zip(st.columns(EXAMPLES_PER_ROW), row, strict=False):
            if col.button(example, use_container_width=True, disabled=blocked):
                _start(example)
    if go and raw.strip():
        _start(raw.strip())
    elif go:
        st.warning("Type a role and a place first, for example 'Data Analyst, Bangalore'.")
    st.stop()

# ---- pauses -------------------------------------------------------------------------------------
if result.status == "needs_input":
    payload = result.interrupt
    if payload["type"] == "clarify":
        st.subheader("A few questions before searching")
        needs_role = any(
            q.get("field") == "role" and not q.get("default_assumption")
            for q in payload["questions"]
        )
        if needs_role:
            st.write(
                "Which job should the brief cover? The request doesn't name a role, and the "
                "agent won't guess one. Pick one, or type your own."
            )
        else:
            st.write(
                f"Your request, **{payload['request']}**, can be read more than one way. "
                "Pick an answer, or type your own to override it."
            )
        with st.form("clarify"):
            answers = {}
            for q in payload["questions"]:
                st.markdown(
                    f"**{html.escape(q['question'])}**  \n<small>{html.escape(q['why'])}</small>",
                    unsafe_allow_html=True,
                )
                if len(q["options"]) > 1:
                    # The free-text box is always shown: widgets inside a form don't rerun the
                    # script until submit, so a box revealed by picking "Other" would arrive empty.
                    choice = st.radio(
                        "Choose",
                        q["options"],
                        key=f"c_{q['id']}",
                        # No preselection when there is nothing safe to assume (a missing role),
                        # so clicking Continue can't silently pick the first suggestion.
                        index=0 if q.get("default_assumption") else None,
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    typed = st.text_input("Or type your own answer", key=f"o_{q['id']}")
                else:
                    # one suggestion is not a choice: offer it as an editable answer instead
                    choice = ""
                    typed = st.text_input(
                        "Your answer",
                        value=(q["options"] or [""])[0],
                        key=f"o_{q['id']}",
                        help="Keep the suggestion, or type your own answer.",
                    )
                answers[q["id"]] = typed.strip() or (choice or "")
            if st.form_submit_button("Continue", type="primary"):
                given = "; ".join(a for a in answers.values() if a) or "(no answers)"
                _submit("resume", answers, f"Your answers: **{html.escape(given)}**.")
    elif payload["type"] == "review_plan":
        plan = payload["plan"]
        st.subheader("Check the search plan")
        st.write(
            f"Searching **{html.escape(plan.get('location_label') or plan['where'] or 'the whole country')}**. "
            "Edit anything below, or approve it as it is."
        )
        if payload.get("error"):
            st.error(payload["error"])
        with st.form("plan"):
            left, right = st.columns([3, 2])
            variants = left.text_area(
                "Job titles to search, one per line",
                "\n".join(plan["title_variants"]),
                height=150,
                help="Each line is matched against job titles. Every word must appear, so "
                "'data analyst' also finds 'Senior Data Analyst'.",
            )
            exclude = right.text_area(
                "Skip titles containing (one per line)",
                "\n".join(plan["exclude_terms"]),
                height=150,
                help="Words that mark a different job, e.g. 'engineer' when researching analysts.",
            )
            c1, c2, c3 = st.columns(3)
            days = c1.number_input("Posted in the last (days)", 1, 120, plan["max_days_old"])
            target = c2.number_input("Postings to aim for", 10, 400, plan["target_postings"])
            radius = c3.number_input("Radius in km (0 = none)", 0, 250, plan["distance_km"] or 0)
            title_only = st.checkbox(
                "Match job titles only (more precise; turn off to search descriptions too)",
                value=plan.get("title_only", True),
            )
            approve, cancel = st.columns(2)
            ok = approve.form_submit_button(
                "Approve and search", type="primary", use_container_width=True
            )
            stop = cancel.form_submit_button("Cancel run", use_container_width=True)
        if ok:
            changes = {
                "title_variants": [v.strip() for v in variants.splitlines() if v.strip()],
                "exclude_terms": [w.strip() for w in exclude.splitlines() if w.strip()],
                "max_days_old": int(days),
                "target_postings": int(target),
                "distance_km": int(radius) or None,
                "title_only": bool(title_only),
            }
            changed = {k: v for k, v in changes.items() if v != plan.get(k)}
            decision = {"action": "edit", "changes": changed} if changed else "approve"
            note = (
                "Plan edited (" + ", ".join(changed) + "). Searching now."
                if changed
                else "Plan approved. Searching now."
            )
            _submit("resume", decision, note)
        if stop:
            _submit("resume", "cancel", "Cancelling the run.")
    st.stop()

# ---- end states ---------------------------------------------------------------------------------
if result.status == "incomplete":
    # The page was refreshed (or the server restarted) while the agent was working. Everything
    # up to the last finished step is in the checkpoint, so carry on from there.
    st.info("This run was interrupted before it finished. Its progress so far is saved.")
    if st.button("Continue the run", type="primary"):
        _submit("continue", None, "Continuing the run from its last saved step.")
    st.stop()
if result.status == "aborted":
    st.error(result.values.get("abort_reason") or "The run stopped before producing a brief.")
if result.status == "cancelled":
    st.info("Run cancelled at plan review.")
if result.status in ("aborted", "cancelled"):
    # here too, not only in the sidebar, which a phone hides
    if st.button("Start a new run", type="primary", key="new_run_main"):
        _new_run()
    st.stop()

brief = result.values["brief"]
notes = brief.run_notes
outlook = brief.hiring_outlook
tone, meaning = OUTLOOK_STYLE.get(outlook.label.value, ("mid", ""))
headline = outlook.label.value
if not outlook.sufficient_data:
    tone, headline = "none", "Not enough data"
    meaning = (
        f"Only {notes.postings_relevant} relevant postings were found, too few to judge how hard "
        f"this role is to hire for. The rubric would say {outlook.label.value}; treat that as a "
        "guess."
    )

st.markdown(
    f"""
<div class="verdict tone-{tone}">
  <div class="where">{html.escape(brief.role)} in {html.escape(brief.location)}</div>
  <div class="label">{html.escape(headline)}</div>
  <div class="meaning">{html.escape(meaning)}
    <span class="conf conf-{outlook.confidence.value}">{outlook.confidence.value} confidence</span></div>
  <div class="reason">{html.escape(outlook.reason)}</div>
</div>
""",
    unsafe_allow_html=True,
)

band = brief.recommendations.salary_band
# (value, caption, is it words rather than a figure: words get a smaller, wrapping style)
figures = [
    (f"{notes.postings_relevant:,}", "relevant postings", False),
    (f"{notes.postings_analysed:,}", "read in depth", False),
    (
        f"{band.currency} {band.median:,.0f}" if band else "Not enough data",
        "median yearly pay",
        band is None,
    ),
    (
        ", ".join(s.skill for s in brief.recommendations.lead_skills[:3]) or "n/a",
        "most requested skills",
        True,
    ),
]
st.markdown(
    '<div class="figures">'
    + "".join(
        f'<div class="figure"><div class="n{" words" if words else ""}">{html.escape(n)}</div>'
        f'<div class="k">{html.escape(k)}</div></div>'
        for n, k, words in figures
    )
    + "</div>",
    unsafe_allow_html=True,
)
if not notes.enough_postings:
    st.warning(
        f"Only {notes.postings_relevant} relevant postings were found, below the 30 needed for "
        "reliable figures. Treat the findings as directional."
    )

tab_brief, tab_evidence, tab_notes, tab_files = st.tabs(
    ["Brief", "Evidence", "How this was made", "Download"]
)

with tab_brief:
    st.markdown(f'<p class="summary">{html.escape(brief.summary)}</p>', unsafe_allow_html=True)
    st.subheader("Findings")
    st.markdown(
        "".join(
            f'<div class="insight"><div class="t">{html.escape(i.text)} '
            f'<span class="conf conf-{i.confidence.value}">{i.confidence.value}</span></div>'
            f'<div class="why">{html.escape(i.confidence_reason)}. '
            f"Based on {i.n_postings} postings.</div></div>"
            for i in brief.insights
        ),
        unsafe_allow_html=True,
    )
    st.subheader("Recommendations")
    rec = brief.recommendations
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"**Job title:** {rec.suggested_title}")
        st.caption(rec.title_basis)
        if band:
            st.markdown(
                f"**Salary band:** {band.currency} {band.low:,.0f} to {band.high:,.0f} a year "
                f"(median {band.median:,.0f})"
            )
        else:
            st.markdown("**Salary band:** not recommended")
        st.caption(rec.salary_note)
    with r2:
        st.markdown("**Lead the job description with**")
        if rec.lead_skills:
            st.dataframe(
                [
                    {"Skill": s.skill, "Share of postings": s.share, "Postings": s.postings}
                    for s in rec.lead_skills
                ],
                column_config={
                    "Share of postings": st.column_config.ProgressColumn(
                        format="percent", min_value=0.0, max_value=1.0
                    )
                },
                hide_index=True,
                use_container_width=True,
            )
        if rec.lead_skills_note:
            st.caption(rec.lead_skills_note)
        elif not rec.lead_skills:
            st.caption("No skill was mentioned often enough to recommend.")
    with st.expander("Signals behind the outlook"):
        for s in outlook.signals:
            st.markdown(f"- {s}")
        st.caption(
            "The outlook measures employer demand pressure from postings. No candidate-supply "
            "data is available."
        )

with tab_evidence:
    postings = result.values.get("postings") or {}
    rows = [
        {
            "Title": p.title,
            "Company": p.company,
            "Location": p.location_display,
            "Posted": p.created.date() if p.created else None,
            "Link": p.url,
        }
        for pid in result.values.get("relevant_ids", [])
        if (p := postings.get(pid))
    ]
    st.caption(f"{len(rows)} postings counted in this brief. Each figure can be traced to them.")
    st.dataframe(
        rows,
        column_config={"Link": st.column_config.LinkColumn(display_text="Open posting")},
        hide_index=True,
        use_container_width=True,
    )
    excluded = result.values.get("excluded") or {}
    if excluded:
        reasons = Counter(r.split(":")[0] for r in excluded.values())
        st.markdown("**Left out**")
        st.dataframe(
            [{"Reason": r, "Postings": n} for r, n in reasons.most_common()],
            hide_index=True,
        )

with tab_notes:
    a, b = st.columns(2)
    with a:
        st.markdown("**Assumptions**")
        for x in notes.assumptions:
            st.markdown(f"- {x}")
        if notes.questions_asked:
            st.markdown("**Your answers**")
            for q in notes.questions_asked:
                st.markdown(f"- {q.question} **{q.answer}**")
    with b:
        if notes.seconds_by_stage:
            st.markdown("**Time by stage**")
            longest = max(notes.seconds_by_stage.values()) or 1
            st.dataframe(
                [{"Stage": k, "Seconds": v} for k, v in notes.seconds_by_stage.items()],
                column_config={
                    "Seconds": st.column_config.ProgressColumn(
                        format="%.1f s", min_value=0.0, max_value=float(longest)
                    )
                },
                hide_index=True,
                use_container_width=True,
            )
        if notes.warnings:
            st.markdown("**Warnings**")
            for w in notes.warnings:
                st.markdown(f"- {w}")
    st.markdown("**Searches made**")
    st.dataframe(
        [
            {
                "Round": f.round,
                "Search": f.what,
                "Titles only": f.title_only,
                "Location": f.where or "whole country",
                "Days": f.max_days_old,
                "Returned": f.returned,
                "Available": f.total_available,
                "Error": f.error or "",
            }
            for f in notes.fetch_attempts
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        f"Plan review: {notes.plan_review or 'n/a'}. Brief text: {notes.brief_generation}. "
        f"Models: {', '.join(notes.models_used) or 'none'}. Prompt version "
        f"{notes.prompt_version}. Thread {session.thread_id}."
    )

with tab_files:
    st.write("The JSON holds every figure with the ids of the postings behind it.")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download brief (JSON)",
        brief.model_dump_json(indent=2),
        "brief.json",
        "application/json",
        use_container_width=True,
    )
    d2.download_button(
        "Download brief (Markdown)",
        result.values["brief_markdown"],
        "brief.md",
        "text/markdown",
        use_container_width=True,
    )
    with st.expander("Preview the Markdown"):
        st.markdown(result.values["brief_markdown"])

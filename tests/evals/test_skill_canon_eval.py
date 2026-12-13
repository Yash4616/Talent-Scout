"""Skill-name merging for strings the alias table does not know.

Each raw string is chosen so the alias table misses it (asserted below), which forces the LLM
mapping. The result is applied through canonical_name() and compared with group_key(), exactly
as count_skills groups skills, so this measures what the brief would actually count. Two kinds of case:
- merge: the raw string must land on one of the accepted canonical names;
- keep apart: it must NOT be merged into a different, related skill.
"""

from __future__ import annotations

import pytest

from talent_scout.analysis.skills import ALIASES, canonical_name, group_key, skill_key
from talent_scout.prompts.analysis import skill_canon_messages
from talent_scout.schemas.analysis import SkillCanonicalMap
from tests.evals.report import record

pytestmark = pytest.mark.llm

MERGE = {
    "Postgres 14": ["PostgreSQL"],
    "ReactJS 18": ["React"],
    "Python3.10": ["Python"],
    "MS-Excel 2019": ["Excel"],
    "Node JS v18": ["Node.js"],
    "Microsoft Power Automate": ["Power Automate"],
    "Tensor Flow": ["TensorFlow"],
    "scikit learn": ["scikit-learn"],
    "MS Power BI Desktop": ["Power BI", "Power BI Desktop"],
    "Amazon Web Services (AWS)": ["AWS"],
}
KEEP_APART = {
    "pandas library": ["Python"],
    "MySQL Workbench": ["SQL"],
}
RAW = list(MERGE) + list(KEEP_APART)

_MAP: dict[str, str] = {}


def _mapping(router) -> dict[str, str]:
    if not _MAP:
        res = router.structured(SkillCanonicalMap, skill_canon_messages(RAW), role="extraction")
        allowed = {skill_key(s) for s in RAW}
        for m in res.value.mappings:  # same filter as nodes/analysis.canonicalize_skills
            if skill_key(m.raw) in allowed and m.canonical.strip():
                _MAP[skill_key(m.raw)] = m.canonical.strip()
    return _MAP


def test_cases_bypass_alias_table():
    compact = {k.replace(" ", "") for k in ALIASES}
    assert not [r for r in RAW if group_key(r) in compact]


@pytest.mark.parametrize("raw", list(MERGE), ids=list(MERGE))
def test_merge(raw, router):
    got = canonical_name(raw, _mapping(router))
    ok = group_key(got or "") in {group_key(a) for a in MERGE[raw]}
    record("skills: variant merged", raw, ok, f"got={got!r} accepted={MERGE[raw]}")
    assert ok, f"{raw!r} -> {got!r}, expected one of {MERGE[raw]}"


@pytest.mark.parametrize("raw", list(KEEP_APART), ids=list(KEEP_APART))
def test_keep_apart(raw, router):
    got = canonical_name(raw, _mapping(router))
    ok = group_key(got or "") not in {group_key(a) for a in KEEP_APART[raw]}
    record(
        "skills: distinct skill kept apart", raw, ok, f"got={got!r} must not be {KEEP_APART[raw]}"
    )
    assert ok, f"{raw!r} was merged into {got!r}"

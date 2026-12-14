"""Skill canonicalisation and once-per-posting counting.

Two layers:
1. A curated alias table for high-frequency variants. Deterministic, free, and unit-tested.
2. For strings the table doesn't know, one LLM pass maps each to a canonical name
   (see nodes/analysis.py). Its output is applied through `canonical_name`.
Counting uses a set per posting, so a skill repeated three times in one ad counts once.
"""

from __future__ import annotations

import re
from collections import defaultdict

from talent_scout.analysis.statsmath import wilson_interval
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.stats import SkillStat

# variant key (see `skill_key`) -> canonical display name
ALIASES: dict[str, str] = {
    # databases
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "my sql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "t sql": "T-SQL",
    "tsql": "T-SQL",
    "pl sql": "PL/SQL",
    "plsql": "PL/SQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "oracle db": "Oracle Database",
    "oracle database": "Oracle Database",
    "sql": "SQL",
    "structured query language": "SQL",
    "nosql": "NoSQL",
    "no sql": "NoSQL",
    # languages
    "python": "Python",
    "python3": "Python",
    "python 3": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "java script": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "golang": "Go",
    "go lang": "Go",
    "c sharp": "C#",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "java": "Java",
    "r": "R",
    "r programming": "R",
    "r language": "R",
    "scala": "Scala",
    "rust": "Rust",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "node.js": "Node.js",
    "react": "React",
    "reactjs": "React",
    "react js": "React",
    "react.js": "React",
    "angular": "Angular",
    "angularjs": "Angular",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    # data / BI
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "qlik sense": "Qlik",
    "pandas": "pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "hadoop": "Hadoop",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "big query": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "amazon redshift": "Amazon Redshift",
    "etl": "ETL",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "data visualisation": "Data Visualization",
    "data visualization": "Data Visualization",
    "google analytics": "Google Analytics",
    "ga4": "Google Analytics",
    # cloud / devops
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "terraform": "Terraform",
    "ci cd": "CI/CD",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "git": "Git",
    "github": "GitHub",
    "linux": "Linux",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful apis": "REST APIs",
    # engineering / design
    "autocad": "AutoCAD",
    "auto cad": "AutoCAD",
    "solidworks": "SolidWorks",
    "solid works": "SolidWorks",
    "revit": "Revit",
    "matlab": "MATLAB",
    "catia": "CATIA",
    # business
    "salesforce": "Salesforce",
    "sap": "SAP",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
    "ms office": "Microsoft Office",
    "microsoft office": "Microsoft Office",
}


def skill_key(name: str) -> str:
    """Lookup key: lowercase, separators collapsed, surrounding punctuation dropped."""
    key = name.strip().lower()
    key = re.sub(r"[\s\-_/]+", " ", key)
    return key.strip(" .,;:()[]'\"")


def group_key(name: str) -> str:
    """Counting key: `skill_key` without spaces, so "Tensor Flow" and "TensorFlow" (or
    "Power BI" and "PowerBI") count as one skill even when no alias or LLM mapping exists."""
    return skill_key(name).replace(" ", "")


# alias lookup that also ignores spacing ("Big Query" -> BigQuery); checked collision-free
_COMPACT_ALIASES = {k.replace(" ", ""): v for k, v in ALIASES.items()}


def canonical_name(raw: str, llm_map: dict[str, str] | None = None) -> str | None:
    """Alias table first, then the LLM mapping, then the cleaned original."""
    key = skill_key(raw)
    if not key:
        return None
    if key in ALIASES:
        return ALIASES[key]
    if key.replace(" ", "") in _COMPACT_ALIASES:
        return _COMPACT_ALIASES[key.replace(" ", "")]
    if llm_map:
        mapped = llm_map.get(key)
        if mapped:
            # the LLM's canonical may itself be a known alias ("postgres" -> "Postgres")
            return _COMPACT_ALIASES.get(group_key(mapped), mapped.strip())
    return " ".join(raw.split())


def unknown_skill_strings(extractions: list[PostingExtraction]) -> list[str]:
    """Distinct skill strings the alias table can't resolve: input for the LLM canonicaliser."""
    seen: dict[str, str] = {}
    for ex in extractions:
        for s in ex.skills:
            key = skill_key(s.name)
            if key and key.replace(" ", "") not in _COMPACT_ALIASES and key not in seen:
                seen[key] = s.name
    return list(seen.values())


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9+#]+", text.lower()) if len(w) > 2}


def repeats_role(skill: str, role: str) -> bool:
    """'Data Analysis' for a Data Analyst, 'Software Engineering' for a Software Engineer: the
    role restated, not a skill to recommend."""
    s, r = _stems(skill), _stems(role)
    return bool(s) and bool(r) and s <= r


def count_skills(
    extractions: list[PostingExtraction],
    analysed: int,
    llm_map: dict[str, str] | None = None,
    top_n: int = 10,
    role: str = "",
    min_postings: int = 1,
) -> list[SkillStat]:
    """Share of analysed postings mentioning each canonical skill (once per posting).
    Skills that restate the role, or are mentioned in fewer than `min_postings`, are left out."""
    postings_by_skill: dict[str, set[str]] = defaultdict(set)
    variants: dict[str, set[str]] = defaultdict(set)
    case_votes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for ex in extractions:
        seen_here: set[str] = set()
        for s in ex.skills:
            canon = canonical_name(s.name, llm_map)
            if not canon or (role and repeats_role(canon, role)):
                continue
            group = group_key(canon)  # merges casing and spacing variants
            case_votes[group][canon] += 1
            variants[group].add(s.name.strip())
            if group not in seen_here:
                seen_here.add(group)
                postings_by_skill[group].add(ex.posting_id)
    kept = [kv for kv in postings_by_skill.items() if len(kv[1]) >= min_postings]
    ranked = sorted(kept, key=lambda kv: (-len(kv[1]), kv[0]))[:top_n]
    out = []
    for group, ids in ranked:
        display = max(case_votes[group].items(), key=lambda kv: kv[1])[0]
        lo, hi = wilson_interval(len(ids), analysed)
        out.append(
            SkillStat(
                skill=display,
                postings=len(ids),
                share=len(ids) / analysed if analysed else 0.0,
                ci_low=lo,
                ci_high=hi,
                variants=sorted(v for v in variants[group] if v != display)[:8],
                posting_ids=sorted(ids),
            )
        )
    return out


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


# Bracketed lists after a skill the model credited: "Excel (VLOOKUP, pivot tables)". The model
# often credits only the head term (live evals, prompt .15), so the listed items are read from
# ITS OWN quote: never from other text, so boilerplate is not swept in (unlike the reverted
# run-wide matching). Items that are qualifiers, not skills, are dropped.
_BRACKET = re.compile(r"\(([^()]{1,80})\)")
_LIST_SPLIT = re.compile(r"\s*(?:[,;/|]|\band\b|\bor\b|&(?=\s))\s*", re.IGNORECASE)
_LIST_LEAD = re.compile(
    r"^(?:e\.?\s?g\.?|i\.?\s?e\.?|eg|such as|like|incl\.?|including|esp\.?|especially)\s+",
    re.IGNORECASE,
)
_NOT_ITEMS = {
    "preferred",
    "required",
    "mandatory",
    "optional",
    "desirable",
    "essential",
    "must",
    "plus",
    "a plus",
    "bonus",
    "nice to have",
    "good to have",
    "equivalent",
    "or equivalent",
    "similar",
    "etc",
    "any",
    "all",
    "other",
    "others",
    "basic",
    "intermediate",
    "advanced",
    "expert",
    "beginner",
    "proficient",
    "strong",
    "good",
    "hands-on",
    "knowledge",
    "experience",
    "certified",
    "certification",
    "preferably",
    "ideally",
    "minimum",
    "min",
    "div",
    "all genders",
    "gn",
    "mwd",
    "mfd",
    "fmx",
    "mfx",
}
_EXPERIENCE = re.compile(r"\d|\byears?\b|\byrs?\b|\bmonths?\b", re.IGNORECASE)


def bracket_items(name: str, evidence: str) -> list[str]:
    """Items listed in brackets right after `name` in the quote: "Python (pandas, NumPy)" for
    Python gives ["pandas", "NumPy"]. Empty when the bracket does not follow the skill, or holds
    qualifiers ("SQL (3+ years)", "Java (preferred)", "(m/w/d)")."""
    out: list[str] = []
    for m in _BRACKET.finditer(evidence):
        # the bracket must come right after the skill: its last words are the skill's name
        before = evidence[: m.start()].split()
        if not before or not mentioned_in(name, " ".join(before[-len(name.split()) :])):
            continue
        for raw in _LIST_SPLIT.split(m.group(1)):
            item = _LIST_LEAD.sub("", raw.strip(" .:-")).strip(" .:-")
            low = item.lower()
            if (
                len(item) < 2
                or len(item) > 40
                or len(item.split()) > 4
                or not re.search(r"[a-z]", low)
                or low in _NOT_ITEMS
                or _EXPERIENCE.search(item)
                or _compact(item) == _compact(name)
            ):
                continue
            out.append(item)
    return out


def mentioned_in(name: str, evidence: str) -> bool:
    """Does the quoted evidence actually name this skill?

    The verbatim check proves the quote is in the posting; this proves the quote is about the
    skill (a skill "Power BI" quoted as "BI tools" is rejected). Accepted: the name itself
    ignoring spacing and case ("PowerBI"), any alias of it ("k8s" for Kubernetes; aliases of up to
    3 letters must be whole words), or every word of the name by its first 5 letters
    ("financial models" for "financial modelling").
    """
    ev = _compact(evidence)
    if not ev:
        return False
    names = {_compact(name)}
    canon = canonical_name(name)
    if canon:
        names.add(_compact(canon))
        names |= {alias for alias, target in _COMPACT_ALIASES.items() if target == canon}
    words = set(re.findall(r"[a-z0-9+#]+", evidence.lower()))
    # a short name written with inner punctuation ("GD&T", "P&L") is one word, not "gd" and "t"
    words |= {_compact(w) for w in evidence.split()}
    for n in names:
        if not n:
            continue
        if len(n) <= 3:
            if n in words:
                return True
        elif n in ev:
            return True
    name_stems = _stems(name)
    return bool(name_stems) and name_stems <= _stems(evidence)

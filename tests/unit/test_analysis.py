from datetime import UTC, datetime, timedelta

from talent_scout.analysis.confidence import proportion_confidence, salary_confidence
from talent_scout.analysis.dedupe import (
    dedupe,
    has_excluded_term,
    location_matches,
    matches_any_variant,
)
from talent_scout.analysis.grounding import allowed_from, sentence_count, ungrounded_numbers
from talent_scout.analysis.skills import canonical_name, count_skills
from talent_scout.analysis.statsmath import bootstrap_median_ci, wilson_interval
from talent_scout.analysis.text import contains_verbatim
from talent_scout.schemas.analysis import PostingExtraction, SkillMention
from talent_scout.schemas.common import Confidence
from talent_scout.schemas.posting import Posting
from talent_scout.schemas.stats import SalaryStats

NOW = datetime(2026, 12, 12, tzinfo=UTC)


def test_skill_aliases_merge_variants():
    assert canonical_name("Postgres") == canonical_name("postgreSQL") == "PostgreSQL"
    assert canonical_name("k8s") == "Kubernetes"
    assert canonical_name("MS-Excel") == "Excel"
    assert canonical_name("Some Niche Tool", {"some niche tool": "NicheTool"}) == "NicheTool"


def test_skills_counted_once_per_posting():
    exs = [
        PostingExtraction(
            posting_id="a",
            skills=[
                SkillMention(name="SQL", evidence="SQL"),
                SkillMention(name="sql", evidence="sql"),
                SkillMention(name="Postgres", evidence="x"),
            ],
        ),
        PostingExtraction(posting_id="b", skills=[SkillMention(name="PostgreSQL", evidence="x")]),
    ]
    stats = {s.skill: s for s in count_skills(exs, analysed=2)}
    assert stats["SQL"].postings == 1
    assert stats["PostgreSQL"].postings == 2 and stats["PostgreSQL"].share == 1.0


def test_verbatim_evidence_check():
    src = "We need strong SQL skills and Power  BI — remote friendly."
    assert contains_verbatim("power bi", src)
    assert contains_verbatim("Power BI - remote", src)  # dash style normalised
    assert not contains_verbatim("Tableau", src)
    assert not contains_verbatim("a", src)


def test_dedupe_keeps_newest_cross_post():
    p1 = Posting(
        id="1",
        title="Data Analyst (Remote)",
        company="Acme Pvt Ltd",
        location_display="Bangalore",
        created=NOW - timedelta(days=5),
    )
    p2 = Posting(
        id="2",
        title="Data Analyst",
        company="ACME",
        location_display="Bangalore",
        created=NOW - timedelta(days=1),
    )
    p3 = Posting(id="3", title="Data Analyst", company=None, location_display="Bangalore")
    kept, dups = dedupe([p1, p2, p3])
    assert {p.id for p in kept} == {"2", "3"} and dups == {"1": "2"}


def test_title_rules():
    assert matches_any_variant("Senior Data Analysts - Finance", ["data analyst"])
    assert not matches_any_variant("Data Engineer", ["data analyst"])
    assert has_excluded_term("Civil Engineer II", ["civil"]) == "civil"


def test_location_matches_area():
    p = Posting(id="1", title="x", location_area=["US", "Texas", "Travis County", "Austin"])
    assert location_matches(p, ["Texas"]) is True
    assert location_matches(p, ["California"]) is False
    assert location_matches(Posting(id="2", title="x"), ["Texas"]) is None
    # metros spanning several states: listing any one of them counts as local
    gurgaon = Posting(id="3", title="x", location_area=["India", "Haryana", "Gurgaon"])
    assert location_matches(gurgaon, ["Delhi", "Haryana", "Uttar Pradesh"]) is True


def test_metro_lookup():
    from talent_scout.analysis.geo import metro_for

    assert metro_for("in", "Delhi").name == "Delhi NCR"
    assert metro_for("in", "New Delhi", "Delhi").name == "Delhi NCR"
    assert metro_for("in", None, "NCR").name == "Delhi NCR"
    assert metro_for("us", "New York City", "New York").name == "New York metro area"
    assert metro_for("us", "Washington", "District of Columbia").name == "Washington DC metro area"
    assert metro_for("us", "Washington, D.C.").regions[0] == "Washington, D.C."
    assert metro_for("in", "Bangalore", "Karnataka") is None
    assert metro_for("us", "Delhi") is None  # Delhi, NY is not Delhi NCR


def test_wilson_and_bootstrap():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0 and hi < 0.05
    assert wilson_interval(5, 0) == (0.0, 1.0)
    assert bootstrap_median_ci([1, 2, 3, 4, 5]) == bootstrap_median_ci([1, 2, 3, 4, 5])


def test_proportion_confidence_levels():
    assert proportion_confidence(5, 200)[0] is Confidence.HIGH  # rare but precisely measured
    assert proportion_confidence(10, 20)[0] is Confidence.LOW  # half-width ~21pp
    assert proportion_confidence(3, 30)[0] is Confidence.MEDIUM
    assert proportion_confidence(0, 0)[0] is Confidence.LOW


def test_salary_confidence_caps_converted():
    s = SalaryStats(
        currency="USD",
        analysed_postings=100,
        disclosed_postings=50,
        disclosure_share=0.5,
        predicted_excluded=0,
        unparseable=0,
        outliers_removed=0,
        converted_from_other_period=30,
        median=100_000,
        median_ci_low=97_000,
        median_ci_high=103_000,
    )
    assert salary_confidence(s)[0] is Confidence.MEDIUM


def test_grounding_accepts_rounded_and_rejects_invented():
    allowed = allowed_from([652_300, 120, 34], [0.4183], ["USD 652,000"])
    assert (
        ungrounded_numbers("Median pay is USD 652,000 (6.5L) across 120 postings, 42%.", allowed)
        == []
    )
    assert ungrounded_numbers("About 45% of 150 postings", allowed) == ["45%", "150"]
    assert ungrounded_numbers("the top 3 skills in 2026", allowed) == []


def test_sentence_count():
    assert sentence_count("One. Two has 6.5 lakh. Three!") == 3


def test_location_without_country_is_asked_not_aborted():
    from talent_scout.graph.nodes.intake import deterministic_ambiguities
    from talent_scout.schemas.request import HiringRequest

    asks = deterministic_ambiguities(
        HiringRequest(role="Software Engineer", location_text="London", city="London")
    )
    assert [a.field for a in asks] == ["location"] and "country" in asks[0].question
    clear = HiringRequest(role="Data Analyst", city="Bangalore", country="in")
    assert deterministic_ambiguities(clear) == []


def test_skill_spacing_variants_count_once():
    from talent_scout.analysis.skills import canonical_name, count_skills
    from talent_scout.schemas.analysis import PostingExtraction, SkillMention

    assert canonical_name("Big Query") == "BigQuery"
    exs = [
        PostingExtraction(posting_id="a", skills=[SkillMention(name="TensorFlow", evidence="x")]),
        PostingExtraction(posting_id="b", skills=[SkillMention(name="Tensor Flow", evidence="x")]),
    ]
    stats = count_skills(exs, analysed=2)
    assert len(stats) == 1 and stats[0].postings == 2

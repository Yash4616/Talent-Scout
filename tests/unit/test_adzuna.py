import httpx
import pytest
import respx

from talent_scout.infra.ratelimit import SlidingWindowLimiter
from talent_scout.schemas.plan import SearchPlan
from talent_scout.tools.adzuna import AdzunaClient, AdzunaError, make_search_jobs_tool

BASE = "https://api.adzuna.com/v1/api/jobs"


def raw(i: int, **kw) -> dict:
    return {
        "id": str(i),
        "title": f"Data Analyst {i}",
        "description": "SQL <b>and</b> Excel",
        "company": {"display_name": f"Co {i}"},
        "location": {"display_name": "Bangalore", "area": ["India", "Karnataka"]},
        "created": "2026-12-01T10:00:00Z",
        "salary_min": 600000,
        "salary_max": 800000,
        "salary_is_predicted": "0",
        **kw,
    }


def client(**kw) -> AdzunaClient:
    sleeps = []
    c = AdzunaClient(
        "id", "key", BASE, limiter=SlidingWindowLimiter(1000, 60), sleep=sleeps.append, **kw
    )
    c.sleeps = sleeps
    return c


@respx.mock
def test_paginates_until_target_and_parses_defensively():
    page1 = [raw(i) for i in range(50)]
    page2 = [raw(i) for i in range(50, 70)] + [{"title": "no id"}, "garbage"]
    respx.get(f"{BASE}/in/search/1").respond(json={"count": 72, "results": page1})
    respx.get(f"{BASE}/in/search/2").respond(json={"count": 72, "results": page2})
    res = client().search(
        country="in",
        what="data analyst",
        where="Bangalore",
        max_days_old=30,
        distance_km=25,
        max_results=150,
    )
    assert len(res.postings) == 70 and res.malformed == 2 and res.pages_fetched == 2
    p = res.postings[0]
    assert p.description == "SQL and Excel"  # HTML stripped
    assert p.salary_is_predicted is False and p.location_area == ["India", "Karnataka"]
    assert respx.calls[0].request.url.params["distance"] == "25"


@respx.mock
def test_rate_limit_is_retried_honouring_retry_after():
    route = respx.get(f"{BASE}/us/search/1")
    route.side_effect = [
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, json={"count": 1, "results": [raw(1)]}),
    ]
    c = client()
    res = c.search(
        country="us", what="x", where=None, max_days_old=30, distance_km=None, max_results=50
    )
    assert len(res.postings) == 1 and c.sleeps == [3.0]


@respx.mock
def test_bad_credentials_fail_fast_without_retry():
    route = respx.get(f"{BASE}/us/search/1").respond(401)
    res = client().search(
        country="us", what="x", where=None, max_days_old=30, distance_km=None, max_results=50
    )
    assert route.call_count == 1 and res.error.startswith("auth")


@respx.mock
def test_timeouts_exhaust_retries_then_report():
    respx.get(f"{BASE}/us/search/1").mock(side_effect=httpx.ReadTimeout("slow"))
    c = client(max_attempts=3)
    res = c.search(
        country="us", what="x", where=None, max_days_old=30, distance_km=None, max_results=50
    )
    assert res.error.startswith("timeout") and res.postings == [] and len(c.sleeps) == 2


@respx.mock
def test_later_page_failure_keeps_earlier_pages():
    respx.get(f"{BASE}/in/search/1").respond(
        json={"count": 200, "results": [raw(i) for i in range(50)]}
    )
    respx.get(f"{BASE}/in/search/2").respond(500)
    res = client(max_attempts=1).search(
        country="in", what="x", where=None, max_days_old=30, distance_km=None, max_results=200
    )
    assert len(res.postings) == 50 and res.error.startswith("server")


def test_missing_credentials_is_reported_not_raised():
    c = AdzunaClient("", "", BASE)
    res = c.search(
        country="us", what="x", where=None, max_days_old=30, distance_km=None, max_results=50
    )
    assert res.error.startswith("auth")
    with pytest.raises(AdzunaError):
        c.get_page("us", 1, {})


@respx.mock
def test_tool_returns_summary_to_model_and_postings_as_artifact():
    respx.get(f"{BASE}/in/search/1").respond(json={"count": 3, "results": [raw(1), raw(2)]})
    plan = SearchPlan(title_variants=["data analyst"], country_code="in", where="Bangalore")
    tool = make_search_jobs_tool(client(), plan)
    msg = tool.invoke(
        {
            "name": "search_jobs",
            "args": {"what": "data analyst", "max_results": 50},
            "id": "c1",
            "type": "tool_call",
        }
    )
    assert "fetched 2 postings" in msg.content and "Adzuna reports 3 total" in msg.content
    assert len(msg.artifact.postings) == 2 and "SQL" not in msg.content  # no dumps to the model

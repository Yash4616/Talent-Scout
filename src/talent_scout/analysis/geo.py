"""Country support and location heuristics for the Adzuna API.

Adzuna serves a fixed set of country endpoints; a request outside them cannot be researched, so
that becomes a clarifying question rather than a failed run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Adzuna country endpoint -> (display name, local currency)
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}

US_STATES = {
    "alabama",
    "alaska",
    "arizona",
    "arkansas",
    "california",
    "colorado",
    "connecticut",
    "delaware",
    "florida",
    "georgia",
    "hawaii",
    "idaho",
    "illinois",
    "indiana",
    "iowa",
    "kansas",
    "kentucky",
    "louisiana",
    "maine",
    "maryland",
    "massachusetts",
    "michigan",
    "minnesota",
    "mississippi",
    "missouri",
    "montana",
    "nebraska",
    "nevada",
    "new hampshire",
    "new jersey",
    "new mexico",
    "new york",
    "north carolina",
    "north dakota",
    "ohio",
    "oklahoma",
    "oregon",
    "pennsylvania",
    "rhode island",
    "south carolina",
    "south dakota",
    "tennessee",
    "texas",
    "utah",
    "vermont",
    "virginia",
    "washington",
    "west virginia",
    "wisconsin",
    "wyoming",
}

# Largest job markets of the most populous states: the options of the "whole state or one city?"
# question asked without the clarity model (a question with one option is not a choice). Other
# states get the whole-state option and a free-text answer.
US_STATE_CITIES: dict[str, tuple[str, ...]] = {
    "california": ("Los Angeles", "San Francisco", "San Diego", "San Jose"),
    "texas": ("Houston", "Dallas", "Austin", "San Antonio"),
    "florida": ("Miami", "Tampa", "Orlando", "Jacksonville"),
    "new york": ("New York City", "Buffalo", "Rochester", "Albany"),
    "pennsylvania": ("Philadelphia", "Pittsburgh", "Harrisburg", "Allentown"),
    "illinois": ("Chicago", "Springfield", "Peoria", "Rockford"),
    "ohio": ("Columbus", "Cleveland", "Cincinnati", "Dayton"),
    "georgia": ("Atlanta", "Savannah", "Augusta", "Columbus"),
    "north carolina": ("Charlotte", "Raleigh", "Durham", "Greensboro"),
    "michigan": ("Detroit", "Grand Rapids", "Ann Arbor", "Lansing"),
    "new jersey": ("Newark", "Jersey City", "Princeton", "Trenton"),
    "virginia": ("Richmond", "Arlington", "Virginia Beach", "Norfolk"),
    "washington": ("Seattle", "Bellevue", "Spokane", "Tacoma"),
    "arizona": ("Phoenix", "Tucson", "Scottsdale", "Tempe"),
    "massachusetts": ("Boston", "Cambridge", "Worcester", "Springfield"),
    "tennessee": ("Nashville", "Memphis", "Knoxville", "Chattanooga"),
    "colorado": ("Denver", "Boulder", "Colorado Springs", "Aurora"),
    "minnesota": ("Minneapolis", "Saint Paul", "Rochester", "Duluth"),
}

# Single-word roles that span unrelated occupations; used only when the LLM is unavailable.
GENERIC_ROLES = {
    "engineer",
    "manager",
    "analyst",
    "developer",
    "consultant",
    "associate",
    "specialist",
    "technician",
    "designer",
    "officer",
    "assistant",
    "executive",
    "coordinator",
    "nurse",
    "teacher",
    "driver",
    "operator",
    "scientist",
    "architect",
    "administrator",
}


def is_supported_country(code: str | None) -> bool:
    return bool(code) and code.lower() in ADZUNA_COUNTRIES


def country_name(code: str) -> str:
    return ADZUNA_COUNTRIES[code.lower()][0]


def local_currency(code: str) -> str:
    return ADZUNA_COUNTRIES[code.lower()][1]


def supported_country_list() -> str:
    return ", ".join(name for name, _ in sorted(ADZUNA_COUNTRIES.values()))


# ---- city radius and metro areas -----------------------------------------------------------------
CITY_RADIUS_KM = 25  # default Adzuna `distance` around a named city


@dataclass(frozen=True)
class Metro:
    name: str
    radius_km: int
    regions: tuple[str, ...]  # Adzuna location.area labels of every state the metro spans


# Job markets that cross state lines: a 25 km radius plus a one-state filter would miss most of
# their postings. Radii and labels were checked against live Adzuna results on 2026-12-13, e.g.
# "data analyst" within 50 km of Delhi returned 28 Haryana (Gurgaon), 13 Uttar Pradesh (Noida)
# and only 6 Delhi postings. Add a metro only after the same check.
_DELHI = Metro("Delhi NCR", 50, ("Delhi", "Haryana", "Uttar Pradesh"))
_NEW_YORK = Metro("New York metro area", 40, ("New York", "New Jersey", "Connecticut"))
_WASHINGTON = Metro("Washington DC metro area", 40, ("Washington, D.C.", "Maryland", "Virginia"))
METROS: dict[tuple[str, str], Metro] = {
    ("in", "delhi"): _DELHI,
    ("in", "new delhi"): _DELHI,
    ("in", "delhi ncr"): _DELHI,
    ("in", "ncr"): _DELHI,
    ("us", "new york"): _NEW_YORK,
    ("us", "new york city"): _NEW_YORK,
    ("us", "nyc"): _NEW_YORK,
    ("us", "washington dc"): _WASHINGTON,
}
_DC_REGIONS = {"dc", "district of columbia", "washington dc"}


def _place_key(name: str | None) -> str:
    # "Washington, D.C." -> "washington dc": drop periods first so initials stay together
    return " ".join(re.sub(r"[^a-z ]", " ", (name or "").lower().replace(".", "")).split())


def metro_for(country: str | None, city: str | None, region: str | None = None) -> Metro | None:
    """The cross-state metro a city (or, failing that, a region such as "NCR") belongs to,
    if it is one we have verified."""
    if not country:
        return None
    key = _place_key(city)
    if key == "washington" and _place_key(region) in _DC_REGIONS:
        key = "washington dc"
    return METROS.get((country.lower(), key)) or METROS.get((country.lower(), _place_key(region)))

"""Render a MarketBrief as Markdown. A pure function of the brief, so JSON and Markdown always agree."""

from __future__ import annotations

from jinja2 import Environment, StrictUndefined

from talent_scout.schemas.brief import MarketBrief

_TEMPLATE = """\
# Talent market brief: {{ b.role }}, {{ b.location }}

{{ b.summary }}

{% if b.hiring_outlook.sufficient_data -%}
**Hiring outlook: {{ b.hiring_outlook.label.value }}** ({{ b.hiring_outlook.confidence.value }} confidence). {{ b.hiring_outlook.reason }}
{%- else -%}
**Hiring outlook: not enough data to judge.** Too few relevant postings were found; the rubric gives "{{ b.hiring_outlook.label.value }}", which is indicative only. {{ b.hiring_outlook.reason }}
{%- endif %}

## Insights

| # | Finding | Confidence | Supporting postings |
|---|---|---|---|
{% for i in b.insights -%}
| {{ loop.index }} | {{ i.text | cell }} | **{{ i.confidence.value }}**: {{ i.confidence_reason | cell }} | {{ i.supporting_total }} |
{% endfor %}
## Recommendations

- **Suggested job title:** {{ b.recommendations.suggested_title }} ({{ b.recommendations.title_basis }})
{% if b.recommendations.salary_band -%}
{%- set s = b.recommendations.salary_band -%}
- **Salary band:** {{ s.currency }} {{ "{:,.0f}".format(s.low) }} to {{ "{:,.0f}".format(s.high) }} per year (median {{ "{:,.0f}".format(s.median) }}; {{ s.confidence.value }} confidence). {{ b.recommendations.salary_note }}
{% else -%}
- **Salary band:** not recommended. {{ b.recommendations.salary_note }}
{% endif -%}
- **Lead the job description with:** {% for s in b.recommendations.lead_skills %}{{ s.skill }} ({{ "{:.0%}".format(s.share) }}){{ ", " if not loop.last else "." }}{% else %}no skill recommended.{% endfor %}{% if b.recommendations.lead_skills_note %} {{ b.recommendations.lead_skills_note }}{% endif %}

## Outlook signals

{% for s in b.hiring_outlook.signals -%}
- {{ s }}
{% endfor %}
## Run notes

- **Request:** {{ b.run_notes.request_text }}
- **Postings:** {{ b.run_notes.postings_fetched }} fetched, {{ b.run_notes.postings_relevant }} relevant, {{ b.run_notes.postings_analysed }} analysed in depth{% if not b.run_notes.enough_postings %} (**below the reliability threshold; findings are directional**){% endif %}
- **Search broadened:** {{ b.run_notes.broaden_rounds }} time(s). **Plan review:** {{ b.run_notes.plan_review or "n/a" }}
- **Brief text:** {{ b.run_notes.brief_generation }}; models: {{ b.run_notes.models_used | join(", ") or "none" }}; prompt version {{ b.run_notes.prompt_version }}
- **Data:** {{ b.run_notes.data_source }}, generated {{ b.run_notes.generated_at.strftime("%Y-%m-%d %H:%M UTC") }}
{% if b.run_notes.seconds_by_stage -%}
- **Time by stage (s):** {% for k, v in b.run_notes.seconds_by_stage.items() %}{{ k }} {{ v }}{% if not loop.last %} · {% endif %}{% endfor %}
{% endif %}
{% if b.run_notes.questions_asked -%}
**Questions asked**

{% for q in b.run_notes.questions_asked -%}
- Q: {{ q.question }}{% if q.question[-1:] not in "?.!" %}.{% endif %} A: {{ q.answer or "(no answer)" }}{% if q.assumed %} *(assumed)*{% endif %}
{% endfor %}
{% else -%}
**Questions asked:** none (the request was clear)

{% endif -%}
**Assumptions**

{% for a in b.run_notes.assumptions -%}
- {{ a }}
{% endfor %}
{% if b.run_notes.warnings -%}
**Warnings**

{% for w in b.run_notes.warnings -%}
- {{ w }}
{% endfor %}
{% endif -%}
**Searches made**

| Round | Search | Location | Days | Returned | Total available | Error |
|---|---|---|---|---|---|---|
{% for a in b.run_notes.fetch_attempts -%}
| {{ a.round }} | {{ a.what | cell }} | {{ (a.where or "whole country") | cell }} | {{ a.max_days_old }} | {{ a.returned }} | {{ a.total_available if a.total_available is not none else "?" }} | {{ (a.error or "") | cell }} |
{% endfor %}
"""

_env = Environment(
    undefined=StrictUndefined, trim_blocks=False, lstrip_blocks=False, autoescape=False
)
_env.filters["cell"] = lambda s: str(s).replace("|", "/").replace("\n", " ")
_template = _env.from_string(_TEMPLATE)


def render_markdown(brief: MarketBrief) -> str:
    return _template.render(b=brief).strip() + "\n"

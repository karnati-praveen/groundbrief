"""Prompts for every LLM step, kept in one place.

The LLM is used for judgement and extraction only:
  ambiguity check, refining the request, search planning, choosing tool calls,
  suggesting broader titles, extracting skills, and writing the brief's
  judgement (summary, implications, title choice, outlook).
It is never asked to compute a number. Where it writes prose, the prompt
tells it to copy figures from FACTS, and analysis.ungrounded_numbers() checks it did.
"""

from __future__ import annotations

import json

from . import config
from . import reference as ref

AMBIGUITY_SYSTEM = """You check whether a job-market research request is specific enough to search job postings.

A request is AMBIGUOUS only when a sensible search cannot be planned without asking the user, for example:
- the role is a generic word that covers several unrelated disciplines (e.g. "Engineer", "Manager", "Consultant");
- the location cannot be mapped to a single country, or is unclear.
A whole country or a US state is an acceptable location when the role itself is specific.
Missing seniority, work mode or currency is NOT ambiguity: sensible defaults apply.

If ambiguous: set is_ambiguous=true, give the reasons, and write 1-3 short clarifying questions,
most important first, each answerable in a few words, with examples in brackets where helpful.
If not ambiguous: set is_ambiguous=false with no reasons and no questions."""

REFINE_SYSTEM = """You update a job-market research request using the user's answers to clarifying questions.
Return the specific job title and location to research. Keep the user's wording where possible
(e.g. answer "software" to "which kind of engineer" -> role "Software Engineer").
If an answer was not given, keep the original value. Only set seniority if the user stated one."""

PLAN_SYSTEM = f"""You plan a job-postings search on the Adzuna API.

Return:
- title_variants: 2-{config.MAX_TITLE_VARIANTS} job titles employers actually use for this role. The user's role first,
  then the most common other titles for the SAME job (each title costs one API call, so pick the titles with the most postings).
  Every title must be one a recruiter would fill with the same candidate: no neighbouring or different roles
  (for "Data Analyst", not "Data Scientist", "Data Engineer" or "Business Analyst"), because their postings would
  distort the pay and skill figures. Add a seniority word only if the user asked for a seniority. No locations in titles.
- country: the Adzuna country code for the location. Supported codes: {", ".join(sorted(ref.ADZUNA_COUNTRIES))}.
- where: the location text to send to Adzuna, in its common English spelling (e.g. "Bangalore", "Texas").
  Use an empty string to search the whole country (e.g. fully remote roles, or when the location is a country).
- max_days_old: how far back to search. Normally 30.
- target_count: how many unique postings to aim for, between 50 and 300. Normally 150.
- rationale: one sentence explaining your choices.
Use the clarification answers if any are given."""

FETCH_SYSTEM = """You run the search step of a job-market research agent.
Call the search_jobs tool once for each title in the plan that has not been searched yet.
Use exactly the plan's country, where and max_days_old. Split target_count across the calls using max_results.
Do not invent titles that are not in the plan. Do not reply with text; only call the tool."""

BROADEN_SYSTEM = """A job search returned too few postings. Suggest up to 3 more job titles that are close
substitutes for the role: adjacent or slightly more general titles that a recruiter would accept as the same
talent pool. Do not repeat titles already searched. Return an empty list if nothing sensible fits.
Use the search results you are given: a title that returned few or no postings is wording employers in this
market do not use, so prefer titles that resemble the ones that returned the most."""

SKILLS_SYSTEM = """You extract skills from job-posting snippets.

For each posting, list the hard skills, tools, technologies, methods and certifications that its text
explicitly mentions (e.g. "SQL", "Power BI", "AutoCAD", "Six Sigma").
Rules:
- Only skills written in that posting's text. Never infer skills that are not mentioned.
- Use the spelling from the text; do not rename or merge skills (that is done later in code).
- Skip soft skills (communication, teamwork), degrees, years of experience and general duties.
- Skip broad fields and buzzwords that are not a tool or method a candidate could list on a CV
  (e.g. "AI", "automation", "data analytics", "application development") and industry or domain
  names (e.g. "banking domain"). Keep specific methods such as "machine learning" or "A/B testing".
- Return every posting_id you were given, with an empty list when no skills are mentioned."""

BRIEF_SYSTEM = """You are a talent-market analyst writing for a recruiter. You receive FACTS computed in code
from real job postings. Your job is judgement, not arithmetic.

Return:
- summary: 2-3 sentences for a hiring manager on the state of this market and what it means for them.
- recommended_title: the best job title to advertise, copied exactly from TITLE CANDIDATES. Keep the
  role the recruiter asked for: do not pick a title that changes its seniority or narrows it to a
  specialism the request did not name. Prefer the wording with more open postings on Adzuna.
- title_rationale: one sentence.
- implications: for each fact id, one sentence on what it means for hiring. Do not restate the fact.
- outlook_label: "Favourable" (employers should find candidates without much difficulty),
  "Competitive" (many employers chase similar candidates; expect to compete on pay and speed) or
  "Hard to fill" (scarce talent, niche skills or demand well above supply).
- outlook_reason: one line.

Numbers: use only figures that appear in FACTS or TITLE CANDIDATES, copied exactly as written there
(same rounding, units and currency). Never compute new figures, totals, ratios or estimates.
Sizes written in words ("six figures", "over a thousand", "millions") count as figures and are not
allowed. When in doubt, make the point without a size ("pay disclosure is rare").
Claims: rest every claim on FACTS. FACTS hold no benchmark, so never compare with anything outside
them (other regions, state or national averages, earlier periods, trends over time). For the size of
the market use the range in demand_volume, not one title's count or the size of the analysed sample."""


CLAIM_CHECK_SYSTEM = """You review a draft written for a recruiter against FACTS computed in code from job postings.
The draft is SUPPOSED to give judgement: what the figures mean for hiring ("expect to compete on pay",
"candidates will have options", "publish a pay band"). Never flag advice or implications like these,
even when they are phrased as expectations.
Flag only statements of fact that FACTS cannot back:
- a comparison with something FACTS do not contain (other regions, state or national averages, other
  roles, earlier periods, growth or decline over time);
- a figure used for the wrong thing: one title's count quoted as the whole market, the analysed sample
  quoted as the market size, a share of the sample quoted as a share of the market;
- a description that contradicts the figures (calling 27% "most", or 5 employers "dozens");
- a specific fact that is not in FACTS (a named benefit, a company's plans, a cause such as layoffs).
Quote each flagged phrase exactly as it appears in the draft, with a one-line reason.
Return an empty list when nothing needs flagging. Do not flag figures copied correctly from FACTS."""


def claim_check_user(facts: str, judgement) -> str:
    """FACTS (the judgement prompt itself) plus the draft to check."""
    implications = "\n".join(f"[{i.insight_id}] {i.implication}" for i in judgement.implications)
    return (
        facts
        + "\n\nDRAFT TO CHECK:"
        + f"\nsummary: {judgement.summary}"
        + f"\ntitle_rationale: {judgement.title_rationale}"
        + f"\noutlook: {judgement.outlook_label}: {judgement.outlook_reason}"
        + (f"\nimplications:\n{implications}" if implications else "")
    )


def revise_user(facts: str, claims: list, keep_label: str) -> str:
    """The judgement prompt again, with the checker's findings and the voted label to keep."""
    found = "\n".join(f'- "{c.text}": {c.reason}' for c in claims)
    return (
        facts
        + "\n\nREVIEW OF YOUR PREVIOUS DRAFT: a reviewer found claims that FACTS do not support:\n"
        + found
        + f'\nWrite the whole judgement again without them. Keep outlook_label "{keep_label}".'
    )


def ambiguity_user(request: dict) -> str:
    return "Request:\n" + json.dumps(request, indent=2)


def refine_user(request: dict, qa: list[dict]) -> str:
    return (
        "Original request:\n" + json.dumps(request, indent=2)
        + "\n\nClarifying questions and answers:\n" + json.dumps(qa, indent=2)
    )


def plan_user(request: dict, qa: list[dict]) -> str:
    text = "Request:\n" + json.dumps(request, indent=2)
    if qa:
        text += "\n\nClarification answers:\n" + json.dumps(qa, indent=2)
    return text


def fetch_user(plan: dict, already_run: list[dict], per_query: int) -> str:
    searched = [q["title"] for q in already_run if q["max_days_old"] == plan["max_days_old"] and q["where"] == plan["where"]]
    return (
        "Plan:\n" + json.dumps(plan, indent=2)
        + f"\n\nAlready searched with these settings: {json.dumps(searched)}"
        + f"\nSuggested max_results per call: {per_query}"
    )


def broaden_user(request: dict, plan: dict, found: int, minimum: int, queries: list[dict] | None = None) -> str:
    """The tool results so far go back to the model here: one line per search_jobs call."""
    results = [
        f"- '{q['title']}' in {q['where'] or 'the whole country'}, last {q['max_days_old']} days: "
        f"{q['returned']} postings" + (f" ({q['error']})" if q.get("error") else "")
        for q in (queries or [])
    ]
    return (
        f"Role: {request['role']} in {request['location']}\n"
        f"Titles already searched: {json.dumps(plan['title_variants'])}\n"
        f"Unique postings found: {found} (wanted at least {minimum})"
        + ("\n\nSearch results so far:\n" + "\n".join(results) if results else "")
    )


def skills_user(postings: list[dict]) -> str:
    lines = []
    for p in postings:
        lines.append(f"posting_id: {p['id']}\ntitle: {p['title']}\ntext: {p['description'][:700]}\n")
    return "Postings:\n\n" + "\n".join(lines)

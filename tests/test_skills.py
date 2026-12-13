"""Skill merging, once-per-posting counting, grounding and the lexicon fallback.
Also checks that batched analysis gives exactly the same numbers as one pass."""

import pytest

from scout.analysis import (
    BatchAggregate,
    aggregate_batch,
    canonical_skill,
    chunk,
    dedupe_postings,
    finalise_metrics,
    ground_skills,
    lexicon_skills,
)
from scout.tools import parse_posting
from tests.fakes import NOW, adzuna_result, bangalore_results


@pytest.mark.parametrize("variant", ["postgres", "Postgres", "PostgreSQL", "postgresql", "Postgre SQL"])
def test_postgres_variants_merge(variant):
    assert canonical_skill(variant) == "PostgreSQL"


@pytest.mark.parametrize(
    "variant, canonical",
    [("Power-BI", "Power BI"), ("powerbi", "Power BI"), ("k8s", "Kubernetes"), ("NodeJS", "Node.js"),
     ("node.js", "Node.js"), ("MS Excel", "Excel"), ("golang", "Go"), ("c#", "C#"), ("sklearn", "scikit-learn")],
)
def test_known_variants_merge(variant, canonical):
    assert canonical_skill(variant) == canonical


def test_unknown_skill_keeps_its_spelling_and_junk_is_dropped():
    assert canonical_skill("Alteryx") == "Alteryx"
    assert canonical_skill("   ") is None
    assert canonical_skill("x" * 60) is None


@pytest.mark.parametrize("term", ["AI", "Automation", "Intelligent Automation", "Application Development",
                                  "Data Analytics", "data-analytics", "Banking domain", "Healthcare domain knowledge"])
def test_broad_terms_are_not_counted_as_skills(term):
    # All of these were extracted as "skills" in the live Bangalore run, or are the same kind of term.
    assert canonical_skill(term) is None


def test_listed_skills_are_never_treated_as_broad_terms():
    assert canonical_skill("Machine Learning") == "Machine Learning"
    assert canonical_skill("Business Intelligence") == "Business Intelligence"
    assert canonical_skill("Domain-Driven Design") == "Domain-Driven Design"   # "domain" only counts at the end


@pytest.mark.parametrize(
    "variant, canonical",
    [("Azure cloud services", "Azure"), ("Azure cloud technologies", "Azure"), ("data pipelines", "Data Pipelines"),
     ("customer segmentation", "Customer Segmentation"), ("dbt", "dbt"), ("iOS", "iOS"), ("time series analysis", "Time Series Analysis"),
     ("design of experiments", "Design of Experiments")],
)
def test_variants_merge_and_lowercase_phrases_get_consistent_case(variant, canonical):
    assert canonical_skill(variant) == canonical


def test_grounding_skips_broad_terms_without_counting_them_as_invented():
    kept, dropped = ground_skills(["SQL", "AI", "Data Analytics"], "Data Analyst\nUse SQL and AI for data analytics.")
    assert kept == ["SQL"] and dropped == 0


def _postings(n):
    return [parse_posting(adzuna_result(i), "in", "Data Analyst") for i in range(n)]


def test_skill_counted_once_per_posting_and_variants_merged():
    p = _postings(3)
    skills = {
        p[0]["id"]: ["SQL", "sql", "SQL", "Postgres"],      # SQL repeated in one posting -> counts once
        p[1]["id"]: ["PostgreSQL"],
        p[2]["id"]: ["postgresql", "SQL"],
    }
    # Canonicalise as the analyse node does (via ground_skills); here we canonicalise directly.
    canon = {pid: [canonical_skill(s) for s in names] for pid, names in skills.items()}
    metrics = finalise_metrics(aggregate_batch(p, canon, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)
    counts = {s.name: s.postings for s in metrics.skills.top_skills}
    assert counts == {"PostgreSQL": 3, "SQL": 2}
    assert metrics.skills.top_skills[0].share == pytest.approx(1.0)


def test_grounding_drops_skills_not_in_the_text():
    kept, dropped = ground_skills(["SQL", "Kubernetes", "postgres"], "Data Analyst\nWe use SQL on PostgreSQL daily.")
    assert kept == ["SQL", "PostgreSQL"]
    assert dropped == 1


def test_grounding_respects_word_boundaries():
    # "SQL" must not be credited just because "MySQL" appears.
    kept, dropped = ground_skills(["SQL", "MySQL"], "Experience with MySQL")
    assert kept == ["MySQL"] and dropped == 1


def test_grounding_accepts_spacing_variants():
    kept, _ = ground_skills(["Power BI"], "Build dashboards in PowerBI and Power-BI")
    assert kept == ["Power BI"]


def test_lexicon_fallback_skips_ambiguous_words():
    text = "Advanced Excel and Power BI. You will excel at stakeholder work and go the extra mile."
    found = lexicon_skills(text)
    assert "Excel" in found          # matched through "advanced excel"
    assert "Power BI" in found
    assert "Go" not in found         # "go" the verb is not Go the language


def test_lexicon_does_not_find_excel_from_the_verb():
    assert "Excel" not in lexicon_skills("You will excel in a fast-paced team")


def test_dedupe_by_id_and_by_title_company_location():
    a = parse_posting(adzuna_result(1, company="Acme Pvt Ltd", days_ago=1), "in", "q")
    same_id = parse_posting(adzuna_result(1, company="Acme Pvt Ltd", days_ago=1), "in", "q2")
    repost = parse_posting(adzuna_result(2, company="ACME Ltd.", days_ago=5), "in", "q")      # same job, new id
    other = parse_posting(adzuna_result(3, title="Senior Data Analyst", company="Acme"), "in", "q")
    anon1 = parse_posting(adzuna_result(4, company=""), "in", "q")
    anon2 = parse_posting(adzuna_result(5, company=""), "in", "q")                              # unknown company: keep both
    unique, removed = dedupe_postings([a, same_id, repost, other, anon1, anon2])
    assert removed == 2
    assert {p["id"] for p in unique} == {a["id"], other["id"], anon1["id"], anon2["id"]}


def test_one_employer_posting_under_two_names_is_counted_once():
    # Seen in the live Bangalore run: 4 postings as "J&J Family of Companies", 3 as "Johnson & Johnson".
    names = ["J&J Family of Companies"] * 4 + ["Johnson & Johnson"] * 3 + ["JPMorganChase", "JPMorgan Chase & Co."]
    names += ["Johnson Controls"]  # a different company: must stay separate
    postings = [parse_posting(adzuna_result(i, company=name, title=f"Analyst {i}"), "in", "q") for i, name in enumerate(names)]
    metrics = finalise_metrics(aggregate_batch(postings, {}, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)
    employers = {e.name: e.postings for e in metrics.demand.top_employers}
    assert employers == {"Johnson & Johnson": 7, "JPMorgan Chase": 2, "Johnson Controls": 1}
    assert metrics.demand.distinct_employers == 3


def test_batched_analysis_matches_single_pass_exactly():
    postings = [parse_posting(r, "in", "Data Analyst") for r in bangalore_results(250)]
    skills = {p["id"]: lexicon_skills(p["description"]) for p in postings}

    single = finalise_metrics(aggregate_batch(postings, skills, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)
    merged = BatchAggregate()
    batches = chunk(postings, 100)
    for batch in batches:
        merged = merged.merge(aggregate_batch(batch, skills, "INR", NOW))
    batched = finalise_metrics(merged, currency="INR", period="annual", as_of=NOW, batches=len(batches))

    assert len(batches) == 3
    assert batched.model_dump(exclude={"batches"}) == single.model_dump(exclude={"batches"})

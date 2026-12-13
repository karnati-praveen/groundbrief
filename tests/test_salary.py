"""Salary normalisation: pay period detection, annualising, currency, missing/predicted pay, and the pay stats."""

import pytest

from scout.analysis import (
    aggregate_batch,
    convert_currency,
    detect_pay_period,
    finalise_metrics,
    normalise_salary,
    quartiles,
)
from scout.tools import parse_posting
from tests.fakes import NOW, adzuna_result


def posting(country="us", **kwargs):
    return parse_posting(adzuna_result(kwargs.pop("i", 1), **kwargs), country, "test")


# --- period detection --------------------------------------------------------
@pytest.mark.parametrize(
    "amount, currency, expected",
    [
        (25, "USD", "hourly"),
        (4_500, "USD", "monthly"),
        (85_000, "USD", "annual"),
        (45_000, "INR", "monthly"),     # INR 45k is a monthly salary, not annual
        (900_000, "INR", "annual"),
        (40, "GBP", "hourly"),
        (35_000, "GBP", "annual"),
    ],
)
def test_period_from_magnitude(amount, currency, expected):
    assert detect_pay_period(amount, currency) == (expected, "magnitude")


def test_explicit_text_cue_wins_over_magnitude():
    assert detect_pay_period(30, "USD", "Pay: $30/hr, full benefits") == ("hourly", "text")
    assert detect_pay_period(600_000, "INR", "CTC Rs 6 LPA") == ("annual", "text")
    assert detect_pay_period(5_000, "GBP", "Day rate negotiable") == ("daily", "text")


def test_non_pay_phrases_are_not_cues():
    # "40 hours a week" and "annual leave" must not be read as pay periods.
    assert detect_pay_period(85_000, "USD", "Work 40 hours a week with 25 days annual leave")[1] == "magnitude"


def test_conflicting_cues_fall_back_to_magnitude():
    text = "Pay $25 per hour or $52,000 per year depending on contract"
    assert detect_pay_period(26_000, "USD", text) == ("annual", "magnitude")


# --- one posting -> one annual figure ----------------------------------------
def test_hourly_is_annualised():
    result = normalise_salary(posting(salary_min=20, salary_max=30), "USD")  # midpoint 25/h
    assert result.status == "ok" and result.period == "hourly"
    assert result.annual == pytest.approx(25 * 2080)


def test_monthly_is_annualised():
    result = normalise_salary(posting(country="in", salary_min=50_000, salary_max=50_000), "INR")
    assert result.period == "monthly"
    assert result.annual == pytest.approx(600_000)


def test_single_bound_used_when_other_is_missing():
    result = normalise_salary(posting(salary_min=90_000, salary_max=None), "USD")
    assert result.annual == pytest.approx(90_000)


def test_missing_salary_is_counted_not_imputed():
    assert normalise_salary(posting(salary_min=None, salary_max=None), "USD").status == "missing"


def test_adzuna_predicted_salary_is_excluded():
    assert normalise_salary(posting(salary_min=80_000, salary_max=90_000, predicted=True), "USD").status == "predicted"


def test_implausible_value_is_an_outlier():
    assert normalise_salary(posting(salary_min=1, salary_max=1), "USD").status == "outlier"


def test_currency_conversion_uses_static_rates():
    result = normalise_salary(posting(country="in", salary_min=850_000, salary_max=850_000), "USD")
    assert result.currency_converted is True
    assert result.annual == pytest.approx(10_000)  # 850,000 INR / 85 per USD
    assert convert_currency(100, "USD", "XYZ") is None


# --- pay metrics over many postings -------------------------------------------
def test_quartiles():
    assert quartiles([]) is None
    assert quartiles([10.0]) == (10.0, 10.0, 10.0)
    assert quartiles([10.0, 20.0, 30.0, 40.0, 50.0]) == (20.0, 30.0, 40.0)


def test_pay_metrics_mix_hourly_annual_missing_and_predicted():
    postings = [
        posting(i=1, salary_min=50_000, salary_max=50_000),      # annual 50k
        posting(i=2, salary_min=60_000, salary_max=80_000),      # annual 70k
        posting(i=3, salary_min=40, salary_max=40),              # hourly -> 83,200
        posting(i=4, salary_min=None, salary_max=None),          # missing
        posting(i=5, salary_min=99_000, salary_max=99_000, predicted=True),  # excluded
    ]
    agg = aggregate_batch(postings, {}, "USD", NOW)
    pay = finalise_metrics(agg, currency="USD", period="annual", as_of=NOW, batches=1).pay

    assert pay.postings_total == 5
    assert pay.postings_with_pay == 3
    assert pay.share_disclosing == pytest.approx(0.6)
    assert pay.median == pytest.approx(70_000)
    assert (pay.p25, pay.p75) == (pytest.approx(60_000), pytest.approx(76_600))
    assert pay.missing == 1 and pay.predicted_excluded == 1
    assert pay.period_conversions == {"hourly": 1}


def test_pay_metrics_reported_per_month_and_hour():
    postings = [posting(i=1, salary_min=120_000, salary_max=120_000)]
    agg = aggregate_batch(postings, {}, "USD", NOW)
    assert finalise_metrics(agg, currency="USD", period="monthly", as_of=NOW, batches=1).pay.median == pytest.approx(10_000)
    assert finalise_metrics(agg, currency="USD", period="hourly", as_of=NOW, batches=1).pay.median == pytest.approx(57.69, abs=0.01)


def test_no_disclosed_pay_gives_empty_stats_not_an_error():
    agg = aggregate_batch([posting(i=1), posting(i=2)], {}, "USD", NOW)
    pay = finalise_metrics(agg, currency="USD", period="annual", as_of=NOW, batches=1).pay
    assert pay.postings_with_pay == 0 and pay.median is None and pay.share_disclosing == 0

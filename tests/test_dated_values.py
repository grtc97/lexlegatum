"""Dated legal values and prices, and the time and cost of agent runs."""
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from backend import config, engine
from backend.dated_values import DatedValueError, NotInForce, legal, legal_int, load_table, period_on
from backend.schemas import load_case
from backend.usage import Usage, usage_line


@pytest.fixture
def case():
    return load_case(config.GOLDEN_PATH)


def completed(case, on, as_of):
    """The golden case with account A's papers complete on another date."""
    claim = case.accounts[0].claim.model_copy(update={"documents_complete_on": on})
    account = case.accounts[0].model_copy(update={"claim": claim})
    return case.model_copy(update={"accounts": [account], "as_of_date": as_of})


# --- The tables ---

@pytest.mark.parametrize("on, rate", [
    (date(2026, 10, 6), "5.50"), (date(2026, 10, 7), "5.75"), (date(2026, 12, 3), "5.75"), (date(2026, 12, 4), "6.25"),
])
def test_bank_rate_changes_on_the_day_rbi_announced_it(on, rate):
    assert legal("bank_rate", on) == Decimal(rate)


def test_no_value_is_guessed_for_dates_before_the_table():
    with pytest.raises(NotInForce):
        legal("bank_rate", date(2020, 1, 1))


@pytest.mark.parametrize("path", [config.LEGAL_VALUES_PATH, config.MODEL_PRICES_PATH])
def test_every_value_is_current_and_has_an_official_source(path):
    for name, periods in load_table(path).items():
        assert periods[-1].end is None, name
        assert all(p.source and p.url.startswith(("https://www.rbi.org.in/", "https://ai.google.dev/")) for p in periods), name


@pytest.mark.parametrize("second_start", ["2026-01-12", "2026-01-10"])
def test_gaps_and_overlaps_are_refused(tmp_path, second_start):
    row = {"value": "1", "source": "s", "url": "u"}
    periods = [{**row, "from": "2026-01-01", "to": "2026-01-10"}, {**row, "from": second_start, "to": None}]
    path = tmp_path / "values.json"
    path.write_text(json.dumps({"values": {"x": {"periods": periods}}}), encoding="utf-8")
    with pytest.raises(DatedValueError, match="gap or overlap"):
        period_on(path, "x", date(2026, 1, 1))


def test_a_broken_table_gives_a_clear_error(tmp_path):
    path = tmp_path / "values.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(DatedValueError, match="Could not read values.json"):
        load_table(path)


# --- The engine uses the value for the claim's own date ---

def test_golden_compensation_comes_from_the_table(case):
    assert engine.run_case(case).get("TAT-02").outputs["compensation"] == 3_993


def test_compensation_uses_the_rate_on_the_day_the_papers_were_complete(case):
    before = engine.run_case(completed(case, date(2026, 12, 3), date(2027, 1, 20))).get("TAT-02")
    after = engine.run_case(completed(case, date(2026, 12, 4), date(2027, 1, 20))).get("TAT-02")
    assert before.outputs["rate_percent"] == Decimal("9.75") and after.outputs["rate_percent"] == Decimal("10.25")


def test_a_claim_older_than_the_directions_goes_to_a_human(case):
    outcome = engine.run_case(completed(case, date(2026, 3, 30), date(2026, 11, 29)))
    assert outcome.hitl and outcome.get("DATE-01") and not outcome.get("TAT-02")
    assert not engine.run_case(completed(case, date(2026, 3, 31), date(2026, 11, 29))).hitl


def test_an_old_grievance_uses_the_2026_scheme():
    assert engine.ombudsman_dates(date(2026, 6, 20)).outputs["eligible_on"] == date(2026, 7, 20)
    assert legal_int("ombudsman_wait_days", date(2026, 7, 1)) == 30


# --- Time and cost ---

def tokens(prompt=0, cached=0, answer=0, thoughts=0):
    return SimpleNamespace(prompt_token_count=prompt, cached_content_token_count=cached,
                           candidates_token_count=answer, thoughts_token_count=thoughts)


@pytest.mark.parametrize("on, cost", [(date(2026, 12, 31), 4.5), (date(2027, 1, 1), 9.0)])
def test_cost_uses_the_price_on_the_day_and_counts_thinking(on, cost):
    usage = Usage()
    usage.add("gemini-3.8-flash", tokens(prompt=1_000_000, answer=600_000, thoughts=400_000), on)
    assert usage.cost_usd == pytest.approx(cost) and usage.output_tokens == 1_000_000


def test_cached_tokens_are_not_charged_twice():
    usage = Usage()
    usage.add("gemini-3.8-flash", tokens(prompt=1_000_000, cached=1_000_000), date(2026, 12, 23))
    assert usage.cost_usd == pytest.approx(0.075) and usage.input_tokens == 1_000_000


def test_an_unknown_model_is_not_shown_as_free():
    usage = Usage()
    usage.add("some-new-model", tokens(prompt=10), date(2026, 12, 23))
    usage.add("gemini-3.8-flash", tokens(prompt=10), date(2026, 12, 23))
    assert usage.cost_usd is None and "cost not known" in usage_line(usage.as_dict())

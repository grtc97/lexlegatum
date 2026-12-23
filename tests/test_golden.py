"""Golden-case specification: the expected legal outcomes for the Deshmukh family."""
import json
from datetime import date, time
from decimal import Decimal

import pytest

from backend import config, corpus, ds, engine
from backend.schemas import CaseLoadError, WillStatus, load_case

BANK_RATE = Decimal("5.75")


@pytest.fixture
def case():
    return load_case(config.GOLDEN_PATH)


@pytest.fixture
def outcome(case):
    return engine.run_case(case, BANK_RATE)


@pytest.fixture
def contested():
    return load_case(config.CONTESTED_WILL_PATH)


# T1 identity
def test_identity_same_person_spelling_variant(outcome):
    identity = outcome.identity[0]
    assert identity.verdict == ds.SAME_PERSON
    assert identity.name_score == pytest.approx(90)
    assert identity.raw_token_sort == pytest.approx(79, abs=0.5)
    assert identity.pan_match and identity.dob_match


def test_identity_mismatched_pan_is_possible_impersonation(case):
    account = case.accounts[0].model_copy(update={"pan_on_record": "ZZZPZ9999Z"})
    changed = case.model_copy(update={"accounts": [account]})
    result = engine.run_case(changed, BANK_RATE)
    assert result.identity[0].verdict == ds.IMPERSONATION
    assert result.hitl and not result.drafting_allowed


def test_exact_match_raises_readiness_before(case):
    accounts = [a.model_copy(update={"name_on_record": "Late Rajeshwar Vinayak Deshmukh"}) for a in case.accounts]
    result = engine.run_case(case.model_copy(update={"accounts": accounts}), BANK_RATE)
    assert {i.verdict for i in result.identity} == {ds.EXACT_MATCH}
    assert (result.readiness_before, result.readiness_after) == (75, 95)


def test_one_variant_account_blocks_exact_readiness(case):
    first = case.accounts[0].model_copy(update={"name_on_record": case.deceased.name})
    result = engine.run_case(case.model_copy(update={"accounts": [first, case.accounts[1]]}), BANK_RATE)
    assert (result.readiness_before, result.readiness_after) == (60, 95)


def test_omitted_middle_name_is_not_an_exact_match():
    dob = date(1977, 5, 14)
    result = ds.check_identity("Rajeshwar Vinayak Deshmukh", "P", dob, "RAJESHWAR DESHMUKH", "P", dob)
    assert result.verdict == ds.SAME_PERSON


@pytest.mark.parametrize("other", ["RAJESH V. PATIL", "SURESH K. DESHMUKH", "DESHMUKH", ""])
def test_identity_weak_name_needs_review(other):
    result = ds.check_identity(
        "Rajeshwar Vinayak Deshmukh", "P", date(1977, 5, 14), other, "P", date(1977, 5, 14)
    )
    assert result.verdict == ds.NEEDS_REVIEW


def test_unresolved_name_stops_for_a_human(case):
    accounts = [a.model_copy(update={"name_on_record": "SURESH K. DESHMUKH"}) for a in case.accounts]
    result = engine.run_case(case.model_copy(update={"accounts": accounts}), BANK_RATE)
    assert result.identity[0].verdict == ds.NEEDS_REVIEW
    assert result.hitl and not result.drafting_allowed and result.readiness_after is None
    assert "proof is needed" in result.get("HITL-01").conclusion


# T2 Account A
def test_account_a_simplified_route(outcome):
    route = outcome.get("DEP-02", "A")
    assert route is not None
    assert "ANNEX_I_C" in route.outputs["prescribed_documents"]
    assert outcome.get("DEP-04", "A") is None


def test_account_a_demands_unlawful(outcome):
    flag = outcome.get("DEP-06", "A")
    assert set(flag.outputs["unlawful_demands"]) == {"SUCCESSION_CERTIFICATE", "THIRD_PARTY_SURETY"}


@pytest.mark.parametrize(
    "bank_type,amount,rule_id",
    [
        ("commercial", 1_500_000, "DEP-02"),
        ("commercial", 1_500_001, "DEP-04"),
        ("cooperative", 500_000, "DEP-03"),
        ("cooperative", 800_000, "DEP-04"),
    ],
)
def test_route_thresholds(case, bank_type, amount, rule_id):
    account = case.accounts[0].model_copy(update={"bank_type": bank_type, "amount": amount})
    assert engine.route_deposit(account, case).rule_id == rule_id


def test_threshold_uses_aggregate_at_the_same_bank(case):
    second = case.accounts[0].model_copy(update={"account_id": "C", "amount": 400_000})
    bigger = case.model_copy(update={"accounts": case.accounts + [second]})
    assert engine.route_deposit(case.accounts[0], bigger).rule_id == "DEP-04"


def test_missing_heirship_proof_lowers_readiness(case):
    account = case.accounts[0]
    claim = account.claim.model_copy(update={"documents_submitted": account.claim.documents_submitted[:-1]})
    changed = case.model_copy(update={"accounts": [account.model_copy(update={"claim": claim})]})
    assert engine.run_case(changed, BANK_RATE).readiness_before == 55


def test_legal_heir_certificate_demand_is_not_flagged(case):
    account = case.accounts[0]
    claim = account.claim.model_copy(update={"bank_demands": ["LEGAL_HEIR_CERTIFICATE"]})
    account = account.model_copy(update={"claim": claim})
    assert engine.flag_unlawful_demands(account, engine.route_deposit(account, case)) is None


def test_above_threshold_certificate_demand_is_not_flagged(case):
    account = case.accounts[0].model_copy(update={"amount": 2_000_000})
    route = engine.route_deposit(account, case)
    assert engine.flag_unlawful_demands(account, route) is None


# T3 deadline and compensation
def test_account_a_delay_compensation(outcome):
    delay = outcome.get("TAT-02", "A")
    assert delay.outputs["due_date"] == date(2026, 11, 16)
    assert delay.outputs["delay_days"] == 13
    assert delay.outputs["rate_percent"] == Decimal("9.75")
    assert delay.outputs["compensation"] == 3993
    assert round(delay.outputs["per_day"]) == 307


def test_within_window_has_days_left(case):
    early = case.model_copy(update={"as_of_date": date(2026, 11, 10)})
    assert engine.run_case(early, BANK_RATE).get("TAT-01", "A").outputs["days_left"] == 6


def test_due_date_itself_is_not_late(case):
    on_due = case.model_copy(update={"as_of_date": date(2026, 11, 16)})
    result = engine.run_case(on_due, BANK_RATE)
    assert result.get("TAT-01", "A").outputs["days_left"] == 0
    assert result.get("TAT-02", "A") is None


def test_no_compensation_when_bank_not_at_fault(case):
    account = case.accounts[0]
    claim = account.claim.model_copy(update={"delay_attributable_to_bank": False})
    account = account.model_copy(update={"claim": claim})
    assert engine.settlement_deadline(account, case.as_of_date, BANK_RATE).outputs["compensation"] == 0


# T4 Account B
def test_account_b_nominee_is_trustee(outcome):
    route = outcome.get("DEP-01", "B")
    assert route.outputs["trustee"] == "Kusum"
    assert route.outputs["per_heir"] == {"Sunita": 100000, "Aditya": 100000, "Kusum": 100000}
    assert "SC-TALWAR10" in route.citation_ids


# T5 heirs
def test_heirs_one_third_each(outcome):
    assert outcome.get("HEIR-01").outputs["shares"] == {"Sunita": "1/3", "Aditya": "1/3", "Kusum": "1/3"}


def test_married_daughter_shares_equally(case):
    daughter = case.heirs[1].model_copy(update={"name": "Meera", "relation": "daughter", "age": 28})
    bigger = case.model_copy(update={"heirs": case.heirs + [daughter]})
    assert set(engine.heir_shares(bigger).outputs["shares"].values()) == {"1/4"}


def test_split_amount_keeps_every_rupee(case):
    parts = engine.split_amount(1_150_000, engine.heir_shares(case).outputs["shares"])
    assert sum(parts.values()) == 1_150_000


@pytest.mark.parametrize("field,value", [("religion", "Christian"), ("gender", "female")])
def test_out_of_scope_succession_goes_to_human(case, field, value):
    deceased = case.deceased.model_copy(update={field: value})
    result = engine.run_case(case.model_copy(update={"deceased": deceased}), BANK_RATE)
    assert result.get("HEIR-02") is not None
    assert result.hitl and not result.drafting_allowed


def test_minor_heir_goes_to_human(case):
    minor = case.heirs[1].model_copy(update={"age": 15})
    changed = case.model_copy(update={"heirs": [case.heirs[0], minor, case.heirs[2]]})
    assert engine.run_case(changed, BANK_RATE).hitl


def test_uncontested_will_is_flagged_not_handed_off(case):
    deceased = case.deceased.model_copy(update={"will": WillStatus.UNCONTESTED})
    result = engine.run_case(case.model_copy(update={"deceased": deceased}), BANK_RATE)
    will = result.get("DEP-07", "A")
    assert "default is probate" in will.conclusion and "discretion" in will.conclusion
    assert will.outputs["prescribed_documents"] == engine.WILL_DOCS
    assert will.citation_ids == ["RBI-DC25-WILL", "RBI-DC25-DISP"]
    assert result.get("HEIR-01") is None
    assert not result.hitl


# T6 loan
def test_loan_breakdown(outcome):
    liability = outcome.get("LOAN-01")
    assert liability.outputs["own_assets_liability"] == 0
    assert liability.outputs["zero_flag"] is True
    assert outcome.get("LOAN-03").outputs["not_leviable"] == 12000
    assert outcome.get("LOAN-04").outputs["credit_life_claim"] == 168000
    assert liability.outputs["estate_only_max"] == 12400
    assert liability.citation_ids == ["CPC-50-2", "CPC-52"]


def test_wording_rules(outcome):
    text = " ".join(r.conclusion + r.action_required for r in outcome.results).lower()
    assert "void" not in text
    assert "₹0 from own assets, capped at the estate" in text


def test_consented_charge_is_leviable(case):
    charge = case.loan.demand.charges[0].model_copy(update={"explicit_consent": True})
    demand = case.loan.demand.model_copy(update={"charges": [charge]})
    loan = case.loan.model_copy(update={"demand": demand})
    assert engine.flag_unlisted_charges(loan) is None


# T7 co-borrower toggle
def test_co_borrower_removes_zero_flag(case):
    result = engine.run_case(case.with_co_borrower("Sunita", True), BANK_RATE)
    assert result.get("LOAN-01") is None
    liable = result.get("LOAN-02")
    assert liable.outputs["zero_flag"] is False
    assert liable.citation_ids == ["CPC-50-2"]
    assert result.get("LOAN-03").outputs["not_leviable"] == 12000
    assert "PERSONAL_LIABILITY_CLAIM" not in result.get("LOAN-05").outputs["breaches"]


def test_toggle_back_restores_zero_flag(case):
    toggled = case.with_co_borrower("Sunita", True).with_co_borrower("Sunita", False)
    assert engine.run_case(toggled, BANK_RATE).get("LOAN-01") is not None


# T8 section 45
def test_section_45_within_three_years(outcome):
    check = outcome.get("INS-01")
    assert check.outputs["policy_age_months"] == 19
    assert "written grounds" in check.conclusion
    assert "onus of disproving it on the beneficiaries" in check.conclusion
    assert "must prove" not in check.conclusion


def test_section_45_after_three_years():
    assert engine.section45_check(date(2023, 3, 10), date(2026, 10, 12)).rule_id == "INS-02"
    assert engine.section45_check(date(2023, 10, 13), date(2026, 10, 12)).rule_id == "INS-01"


# T9 recovery conduct
def test_recovery_conduct_breaches(outcome):
    conduct = outcome.get("LOAN-05")
    assert set(conduct.outputs["breaches"]) == {
        "CALL_OUTSIDE_HOURS", "WORKPLACE_THREAT", "PERSONAL_LIABILITY_CLAIM", "PAN_THREAT",
    }
    assert conduct.citation_ids == ["RBI-RA22"]


@pytest.mark.parametrize("at,late", [(time(8, 0), False), (time(19, 0), False), (time(7, 59), True), (time(19, 1), True)])
def test_call_window_boundaries(at, late):
    assert engine.is_outside_call_hours(at) is late


def test_new_recovery_rules_apply_from_2027(case):
    event = case.loan.recovery_events[0].model_copy(update={"on": date(2027, 1, 2)})
    loan = case.loan.model_copy(update={"recovery_events": [event]})
    assert engine.recovery_conduct(loan).citation_ids == ["RBI-REC27"]
    text = corpus.load_corpus()["RBI-REC27"].verbatim_text
    assert "between 08:00 hours and 19:00 hours" in text and "bereavement in the family" in text


# Bereavement (RBI 2027, para 100Y(6))
def bereaved(case, died, *events, until=None, signed=False):
    """The golden case moved to 2027, with the given (kind, date, time) contacts."""
    contacts = [case.loan.recovery_events[0].model_copy(update={"kind": k, "on": d, "at": t}) for k, d, t in events]
    loan = case.loan.model_copy(update={"recovery_events": contacts, "co_borrowers": ["Sunita"] if signed else []})
    deceased = case.deceased.model_copy(update={"date_of_death": died})
    return engine.run_case(case.model_copy(update={"loan": loan, "deceased": deceased, "bereavement_until": until}),
                           BANK_RATE)


NOON = time(12, 0)


def test_contact_during_bereavement_is_flagged(case):
    outcome = bereaved(case, date(2027, 1, 5), ("CALL", date(2027, 1, 10), NOON), ("VISIT", date(2027, 1, 12), NOON))
    found = outcome.get("LOAN-06")
    assert found.citation_ids == ["RBI-REC27"]
    assert found.outputs["contact_dates"] == [date(2027, 1, 10), date(2027, 1, 12)]
    assert "5 days after the death" in found.conclusion and "set no number of days" in found.conclusion
    assert outcome.get("LOAN-05") is None  # polite, in-hours contact is not a counted breach


@pytest.mark.parametrize("died,contact,flagged", [
    (date(2026, 12, 20), date(2026, 12, 31), False),  # before the rules start
    (date(2026, 12, 20), date(2027, 1, 1), True),  # first day of the rules
    (date(2027, 1, 5), date(2027, 1, 5), True),  # day of the death
    (date(2027, 1, 5), date(2027, 2, 4), True),  # last day of our period
    (date(2027, 1, 5), date(2027, 2, 5), False),
    (date(2027, 1, 5), date(2027, 1, 4), False),  # before the death
])
def test_bereavement_dates(case, died, contact, flagged):
    assert (bereaved(case, died, ("CALL", contact, NOON)).get("LOAN-06") is not None) is flagged


def test_family_can_set_the_bereavement_period(case):
    call = ("CALL", date(2027, 2, 20), NOON)
    assert bereaved(case, date(2027, 1, 5), call).get("LOAN-06") is None
    longer = bereaved(case, date(2027, 1, 5), call, until=date(2027, 2, 28)).get("LOAN-06")
    assert "the period the family gave" in longer.conclusion


def test_bereavement_wording_depends_on_who_signed(case):
    call = ("CALL", date(2027, 1, 10), NOON)
    assert "a lawyer should confirm" in bereaved(case, date(2027, 1, 5), call).get("LOAN-06").conclusion
    assert "a lawyer should confirm" not in bereaved(case, date(2027, 1, 5), call, signed=True).get("LOAN-06").conclusion


def test_visit_hours_apply_only_from_2027(case):
    late = time(21, 0)
    assert bereaved(case, date(2026, 6, 1), ("VISIT", date(2026, 12, 1), late)).get("LOAN-05") is None
    new = bereaved(case, date(2026, 6, 1), ("VISIT", date(2027, 1, 10), late)).get("LOAN-05")
    assert new.outputs["breaches"] == ["VISIT_OUTSIDE_HOURS"]


def test_2027_sample_case():
    outcome = engine.run_case(load_case(config.BEREAVEMENT_PATH), BANK_RATE)
    found = outcome.get("LOAN-06")
    assert found.outputs["contact_dates"] == [date(2027, 1, 9), date(2027, 1, 12)]
    assert "4 days after the death) and a visit" in found.conclusion
    assert outcome.get("LOAN-05") is None and outcome.get("LOAN-04") is None and not outcome.hitl
    assert outcome.get("LOAN-01").outputs["estate_only_max"] == 90_500
    entries = corpus.load_corpus()
    assert all(not corpus.unknown_citations(r.citation_ids, entries) for r in outcome.results)


def test_no_insurance_wording_without_cover(case):
    without = load_case(config.BEREAVEMENT_PATH).with_co_borrower("Meena", True)
    liable = engine.run_case(without, BANK_RATE).get("LOAN-02")
    assert "₹90,500" in liable.conclusion and "insurance" not in liable.conclusion + liable.action_required
    covered = engine.run_case(case.with_co_borrower("Sunita", True), BANK_RATE).get("LOAN-02")
    assert "before any insurance payment" in covered.conclusion


def test_golden_case_has_no_bereavement_finding(outcome):
    assert outcome.get("LOAN-06") is None


# T10 ombudsman
def test_ombudsman_dates(outcome):
    result = outcome.get("OMB-01")
    assert result.outputs["eligible_on"] == date(2026, 12, 29)
    assert result.outputs["file_by"] == date(2027, 3, 29)


# T11 readiness
def test_readiness_60_to_95(outcome):
    assert (outcome.readiness_before, outcome.readiness_after) == (60, 95)


# T12 contested Will
def test_contested_will_hands_off(contested):
    result = engine.run_case(contested, BANK_RATE)
    assert result.get("DEP-05") is not None and result.get("HITL-01") is not None
    assert result.hitl and not result.drafting_allowed
    assert result.get("DEP-04") is None and result.get("HEIR-01") is None
    assert result.readiness_after is None


@pytest.mark.parametrize("will", ["contested", WillStatus.CONTESTED])
def test_will_status_compares_safely_as_plain_string(case, will):
    deceased = case.deceased.model_copy(update={"will": will})
    result = engine.run_case(case.model_copy(update={"deceased": deceased}), BANK_RATE)
    assert result.get("DEP-05") is not None and not result.drafting_allowed


def test_plain_string_none_will_still_gives_shares(case):
    deceased = case.deceased.model_copy(update={"will": "none"})
    result = engine.run_case(case.model_copy(update={"deceased": deceased}), BANK_RATE)
    assert result.get("HEIR-01") is not None and not result.hitl


@pytest.mark.parametrize("city", ["Mumbai", "Pune"])
def test_handoff_names_the_city(contested, city):
    deceased = contested.deceased.model_copy(update={"place_of_death": city})
    result = engine.run_case(contested.model_copy(update={"deceased": deceased}), BANK_RATE)
    assert f"{city} District Legal Services Authority" in result.get("HITL-01").action_required


def test_handoff_without_city():
    assert "Contact the District Legal Services Authority" in engine.human_handoff(["x"], []).action_required


# T13 citations
def test_every_citation_is_in_the_corpus(case, contested):
    entries = corpus.load_corpus()
    for item in (case, case.with_co_borrower("Sunita", True), contested):
        for result in engine.run_case(item, BANK_RATE).results:
            assert corpus.unknown_citations(result.citation_ids, entries) == []


def test_lexeval_citations_are_in_the_corpus():
    questions = json.loads((config.DATA_DIR / "lexeval20.json").read_text(encoding="utf-8"))["questions"]
    ids = [c for q in questions for c in q["citation_ids"]]
    assert corpus.unknown_citations(ids, corpus.load_corpus()) == []


def test_llm_text_with_unknown_citation_is_rejected():
    entries = corpus.load_corpus()
    assert corpus.text_citations_ok("See CPC-50-2 and RBI-DC25-TAT.", entries)
    assert not corpus.text_citations_ok("See RBI-FAKE99.", entries)


def test_empty_verbatim_is_never_replaced_with_invented_text():
    entry = corpus.Citation(citation_id="X-1", instrument="X")
    assert entry.display_text() == corpus.PENDING_TEXT


# Other rules
def test_remaining_rules():
    assert engine.locker_penalty(3).outputs["penalty"] == 15000
    assert engine.claim_timeline(date(2026, 11, 29)).outputs["settle_by"] == date(2026, 12, 14)
    assert engine.health_moratorium(72).outputs["protected"] is True
    assert engine.health_moratorium(59).outputs["protected"] is False


def test_bad_case_file_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(CaseLoadError):
        load_case(bad)


def test_settings_defaults_and_voice_fields(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "secret-voice-key")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-1")
    monkeypatch.delenv("ELEVENLABS_MODEL_ID", raising=False)
    settings = config.get_settings()
    assert settings.gemini_fallback_model == "gemini-3.6-flash"
    assert settings.elevenlabs_api_key == "secret-voice-key"
    assert settings.elevenlabs_voice_id == "voice-1" and settings.elevenlabs_model_id == ""
    assert "secret-voice-key" not in repr(settings)


def test_pi_exposure_on_sample_claims():
    df, summary = ds.summarize_pi_exposure(config.PI_CLAIMS_PATH, date(2026, 11, 29), BANK_RATE)
    assert len(df) == summary["total_claims"] == 15
    assert summary["total_exposure_inr"] > 0 and summary["breached_claims"] > 0
    assert summary["total_exposure_inr"] == df["compensation_inr"].sum()
    assert df["compensation_inr"].is_monotonic_decreasing
    by_id = df.set_index("claim_id")
    assert by_id.loc["PI-001", "compensation_inr"] == 3993
    assert by_id.loc["PI-001", "ombudsman_eligible_on"] == date(2026, 12, 29)
    assert by_id.loc["PI-014", "days_overdue"] == 15 and by_id.loc["PI-014", "compensation_inr"] == 75000
    assert by_id.loc["PI-009", "compensation_inr"] == 0  # late, but not attributable to the bank
    assert by_id.loc["PI-004", "days_overdue"] == 0  # settled on time
    overdue_lockers = df[(df["claim_type"] == "locker") & df["breached"]]
    assert len(overdue_lockers) == 2


def test_pi_exposure_bad_file_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("claim_id\nX\n", encoding="utf-8")
    with pytest.raises(ds.PiDataError):
        ds.summarize_pi_exposure(bad, date(2026, 11, 29), BANK_RATE)


def test_bad_timeout_setting_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "abc")
    assert config.get_settings().llm_timeout_s == 15

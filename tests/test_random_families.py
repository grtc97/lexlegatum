"""Rules that must hold for every family, checked on many generated ones. Seeds are fixed, so failures repeat."""
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest

from backend import drafts, engine, sheets
from backend.corpus import load_corpus
from backend.llm import wording_ok
from backend.schemas import CaseFile

RATE = Decimal("5.75")
FAMILIES = 400
RELATIONS = ["widow", "son", "daughter", "mother", "father", "brother", "sister"]


def _claim(rng, as_of):
    done = as_of - timedelta(days=rng.randint(0, 60))
    return {"documents_submitted": ["DEATH_CERTIFICATE"], "documents_complete_on": str(done),
            "settled_on": str(done + timedelta(days=rng.randint(0, (as_of - done).days))) if rng.random() < 0.3 else None,
            "delay_attributable_to_bank": rng.random() < 0.8,
            "grievance_date": str(as_of) if rng.random() < 0.4 else None}


def _account(rng, number, heirs, as_of):
    amount = rng.choice([1, 999, 40_000, 500_000, 1_500_000, 1_500_001, rng.randint(1, 9_000_000)])
    return {"account_id": f"A{number}", "bank_name": f"Bank {rng.randint(1, 2)}",
            "bank_type": rng.choice(["commercial", "cooperative"]), "amount": amount, "components": {"savings": amount},
            "nominee": rng.choice([None, heirs[0]["name"]]), "name_on_record": "RAMESH K. PATIL",
            "pan_on_record": "ABCPP1234K", "dob_on_record": "1970-01-01",
            "claim": _claim(rng, as_of) if rng.random() < 0.7 else None}


def _loan(rng, number, person, as_of):
    principal, interest, fee = rng.randint(1, 900_000), rng.randint(0, 50_000), rng.randint(1, 20_000)
    events = [{"kind": rng.choice(["CALL", "VISIT", "PAN_THREAT", "PERSONAL_LIABILITY_CLAIM"]), "on": str(as_of),
               "at": f"{rng.randint(0, 23):02d}:30", "description": "The agent contacted the family"}]
    return {"lender": f"Lender {number}", "sourced_via": "app", "sanctioned_on": "2025-01-01", "sanctioned_amount": 900_000,
            "kfs_charge_codes": rng.choice([[], ["FEE"]]), "co_borrowers": rng.choice([[], [], [person]]),
            "demand": {"notice_date": str(as_of), "demanded_from": person, "total": principal + interest + fee,
                       "principal": principal, "interest": interest,
                       "charges": [{"code": "FEE", "label": "Fee", "amount": fee}]},
            "recovery_events": rng.choice([[], events]),
            "grievance_date": str(as_of - timedelta(days=rng.randint(0, 9))) if rng.random() < 0.5 else None}


def family(seed: int) -> CaseFile:
    rng = random.Random(seed)
    death = date(2026, 6, 1) + timedelta(days=rng.randint(0, 300))
    as_of = death + timedelta(days=rng.randint(61, 200))
    heirs = [{"name": f"Person{i}", "relation": rng.choice(RELATIONS + ["cousin"] * (rng.random() < 0.1)),
              "age": rng.choice([17, 18, 40, 70]) if rng.random() < 0.2 else rng.randint(18, 90)}
             for i in range(rng.randint(1, 6))]
    loans = [_loan(rng, i, heirs[0]["name"], as_of) for i in range(rng.randint(0, 3))]
    return CaseFile.model_validate_json(json.dumps({
        "case_id": f"random-{seed}", "title": "Random family", "disclaimer": "SAMPLE - FICTIONAL", "as_of_date": str(as_of),
        "deceased": {"name": "Ramesh Kumar Patil", "dob": "1970-01-01", "pan": "ABCPP1234K", "date_of_death": str(death),
                     "religion": rng.choice(["Hindu"] * 6 + ["Muslim"]), "gender": rng.choice(["male"] * 6 + ["female"]),
                     "place_of_death": "Pune", "will": rng.choice(["none"] * 6 + ["uncontested", "contested"])},
        "heirs": heirs, "dispute_among_heirs": rng.random() < 0.1,
        "accounts": [_account(rng, i, heirs, as_of) for i in range(rng.randint(0, 4))],
        "loan": loans[0] if loans else None, "other_loans": loans[1:],
        "grievance_date": str(as_of) if rng.random() < 0.5 else None}))


@pytest.fixture(scope="module")
def solved():
    cases = [family(seed) for seed in range(FAMILIES)]
    return [(case, engine.run_case(case, RATE)) for case in cases]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_the_families_cover_the_awkward_cases(solved):
    rules = {r.rule_id for _, outcome in solved for r in outcome.results}
    assert {"HEIR-01", "HEIR-02", "HITL-01", "LOAN-01", "LOAN-02", "LOAN-05", "DEP-04", "DEP-05", "TAT-01", "TAT-02"} <= rules
    assert any(sum(r.outputs["dues"] for r in o.results if r.rule_id == "LOAN-01") > (engine.estate_value(c) or 0) > 0
               for c, o in solved)


def test_shares_always_add_up_to_one(solved):
    for case, outcome in solved:
        heirs = outcome.get("HEIR-01")
        if heirs:
            shares = [Fraction(s) for s in heirs.outputs["shares"].values()]
            assert sum(shares) == 1 and all(s > 0 for s in shares), case.case_id
            assert set(heirs.outputs["shares"]) | set(heirs.outputs["left_out"]) == {h.name for h in case.heirs}


def test_nobody_who_did_not_sign_pays_from_own_assets_or_beyond_the_estate(solved):
    for case, outcome in solved:
        estate = engine.estate_value(case)
        for loan in case.loans:
            heir = outcome.get("LOAN-01", lender=loan.lender)
            if heir:
                assert not loan.co_borrowers and heir.outputs["own_assets_liability"] == 0, case.case_id
                assert estate is None or heir.outputs["estate_only_max"] <= estate, case.case_id
            assert (outcome.get("LOAN-02", lender=loan.lender) is not None) == bool(loan.co_borrowers and not outcome.hitl)


def test_the_balance_sheet_always_balances(solved):
    for case, outcome in solved:
        sheet = sheets.balance_sheet(case, outcome)
        assert (sheet is None) == outcome.hitl, case.case_id
        if sheet:
            assert sheet.left_for_heirs >= 0 and sheet.paid_from_estate + sheet.left_for_heirs == sheet.deposits
            assert not sheet.per_heir or sum(sheet.per_heir.values()) == sheet.left_for_heirs, case.case_id


def test_a_human_stop_never_gives_shares_or_letters(solved, corpus):
    for case, outcome in solved:
        if outcome.hitl:
            assert not outcome.get("HEIR-01") and not outcome.get("LOAN-01"), case.case_id
            with pytest.raises(drafts.DraftingBlocked):
                drafts.build_letters(case, outcome, corpus)


def test_letters_and_sources_are_always_safe(solved, corpus):
    for case, outcome in solved:
        assert all(c in corpus for r in outcome.results for c in r.citation_ids), case.case_id
        if not outcome.hitl:
            letters = drafts.build_letters(case, outcome, corpus)
            assert len({x.key for x in letters}) == len(letters), case.case_id
            assert all(wording_ok(" ".join(x.paragraphs)) for x in letters), case.case_id


def test_ombudsman_dates_follow_each_complaint(solved):
    for case, outcome in solved:
        for result in outcome.results:
            if result.rule_id == "OMB-01":
                gap = result.outputs["file_by"] - result.facts_used["grievance_on"]
                assert gap.days == 120, case.case_id

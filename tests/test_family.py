"""Estate cap, disputes, several loans, sheets, family tools and the summary check."""
import io
from datetime import date, time
from decimal import Decimal

import pytest
from docx import Document

from backend import config, drafts, engine, family_tools as tools, sheets
from backend.corpus import load_corpus
from backend.schemas import CaseFile, load_case
from backend.summary_check import key_results, misplaced_figures

RATE = Decimal("5.75")


@pytest.fixture
def two():
    return load_case(config.TWO_LOANS_PATH)


@pytest.fixture
def golden():
    return load_case(config.GOLDEN_PATH)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def run(case):
    return engine.run_case(case, RATE)


def words(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    return "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells])


# --- The five fixes ---

def test_dues_are_capped_at_a_smaller_estate(two):
    first = run(two).get("LOAN-01", lender="FinTrust Digital NBFC")
    assert first.outputs["dues"] == 49_000 and first.outputs["estate_only_max"] == 40_000
    assert "up to ₹40,000 is payable, only from the estate" in first.conclusion
    assert "All lenders together cannot take more than the estate of ₹40,000." in first.conclusion


def test_illegal_calls_are_still_shown_when_heirs_are_in_dispute(golden, corpus):
    outcome = run(golden.model_copy(update={"dispute_among_heirs": True, "dispute_note": "Two sons disagree."}))
    assert outcome.hitl and not outcome.drafting_allowed
    assert outcome.get("LOAN-05") and outcome.get("OMB-01")
    assert not outcome.get("LOAN-01") and not outcome.get("HEIR-01")
    with pytest.raises(drafts.DraftingBlocked):
        drafts.build_letters(golden, outcome, corpus)


def test_an_identity_doubt_still_stops_everything(golden):
    account = golden.accounts[0].model_copy(update={"pan_on_record": "ZZZPZ9999Z"})
    outcome = run(golden.model_copy(update={"accounts": [account]}))
    assert outcome.hitl and not outcome.get("LOAN-05")


def test_a_bank_that_paid_late_is_asked_only_for_compensation(two, corpus):
    outcome = run(two)
    assert "The bank paid on 30 Nov 2026." in outcome.get("TAT-02").conclusion
    letters = {x.key: " ".join(x.paragraphs) for x in drafts.build_letters(two, outcome, corpus)}
    assert "I request payment of the delay compensation" in letters["bank"]
    assert "settlement of the claim" not in letters["bank"]
    assert "affidavit" not in letters  # nothing left to prove to the bank


def test_a_bank_that_paid_in_time_gets_no_letter(two, corpus):
    claim = two.accounts[0].claim.model_copy(update={"settled_on": date(2026, 11, 10)})
    case = two.model_copy(update={"accounts": [two.accounts[0].model_copy(update={"claim": claim})]})
    outcome = run(case)
    assert outcome.get("TAT-01").conclusion.startswith("No. The bank paid on 10 Nov 2026")
    assert not any(x.key.startswith("bank") for x in drafts.build_letters(case, outcome, corpus))


def test_a_father_is_told_why_he_gets_no_share(two):
    heirs = run(two).get("HEIR-01")
    assert heirs.outputs["left_out"] == ["Ramesh"] and "Ramesh (father) takes no share" in heirs.conclusion


def test_an_unknown_relative_goes_to_a_human(two):
    heirs = [*two.heirs[:2], two.heirs[2].model_copy(update={"relation": "cousin"})]
    outcome = run(two.model_copy(update={"heirs": heirs}))
    assert outcome.hitl and outcome.get("HEIR-02")


def test_each_institution_has_its_own_ombudsman_dates(two, golden):
    outcome = run(two)
    assert outcome.ombudsman_for("Krishna Commercial Bank").outputs["eligible_on"] == date(2026, 12, 31)
    assert outcome.ombudsman_for("FinTrust Digital NBFC").outputs["eligible_on"] == date(2027, 1, 4)
    assert len([r for r in run(golden).results if r.rule_id == "OMB-01"]) == 1  # one shared date stays one card


# --- Several loans ---

def test_each_loan_has_its_own_results_and_letter(two, corpus):
    signed = two.with_co_borrower("Kavita", True, "Sahay Credit NBFC")
    outcome = run(signed)
    assert outcome.get("LOAN-01", lender="FinTrust Digital NBFC")
    assert outcome.get("LOAN-02", lender="Sahay Credit NBFC").outputs["own_assets_liability"] == 41_000
    letters = {x.key: " ".join(x.paragraphs) for x in drafts.build_letters(two, run(two), corpus)}
    assert "₹52,000" in letters["lender"] and "₹41,000" not in letters["lender"]
    assert "8:15 PM" in letters["lender_2"] and "8:15 PM" not in letters["lender"]


def test_two_loans_from_one_lender_need_different_names(two):
    data = two.model_dump()
    data["other_loans"][0]["lender"] = data["loan"]["lender"]
    with pytest.raises(ValueError, match="different lender name"):
        CaseFile.model_validate(data)


# --- Sheets ---

def test_balance_sheet_for_the_golden_family(golden):
    sheet = sheets.balance_sheet(golden, run(golden))
    assert (sheet.deposits, sheet.dues, sheet.left_for_heirs) == (1_450_000, 12_400, 1_437_600)
    assert sheet.per_heir == {"Sunita": 479_200, "Aditya": 479_200, "Kusum": 479_200}


def test_summary_and_advocate_files(golden, corpus):
    text = words(sheets.summary_docx(golden, run(golden), corpus))
    assert "₹14,50,000" in text and golden.deceased.pan not in text
    stopped = golden.model_copy(update={"dispute_among_heirs": True, "dispute_note": "Two sons disagree."})
    data = sheets.advocate_file(stopped, run(stopped), corpus)
    text = words(data)
    assert "Two sons disagree." in text and "Is the Will valid" in text and golden.deceased.pan not in text
    props = Document(io.BytesIO(data)).core_properties
    assert props.author == "" and props.comments == ""


# --- Family tools ---

def test_reply_checker_shows_what_was_and_was_not_mentioned(golden):
    outcome = run(golden)
    points = tools.points_raised(golden, outcome, tools.LENDER, golden.loan.lender)
    results, warnings = tools.check_reply("The fee is correct as per policy terms. You are personally liable.", points)
    mentioned = {p.label: p.mentioned for p in results}
    assert mentioned[tools._LENDER_POINTS["LOAN-03"].label] and not mentioned[tools._LENDER_POINTS["LOAN-05"].label]
    assert warnings == ["It talks about your personal liability"]


def test_an_early_reply_opens_the_ombudsman_and_keeps_the_later_deadline():
    early = engine.ombudsman_after_reply(date(2026, 11, 29), date(2026, 12, 5)).outputs
    late = engine.ombudsman_after_reply(date(2026, 11, 29), date(2027, 1, 20)).outputs
    assert early["eligible_on"] == date(2026, 12, 5) and early["file_by"] == date(2027, 3, 29)
    assert late["file_by"] == date(2027, 4, 20)


def test_a_reply_dated_before_the_complaint_is_refused(golden):
    assert tools.next_step_after_reply(run(golden), golden.loan.lender, date(2026, 11, 1)) is None


@pytest.mark.parametrize("answers, at, level", [
    ({"otp": tools.YES, "listed": tools.YES}, time(11, 0), "stop"),
    ({"listed": tools.NO}, time(11, 0), "check"),
    ({"listed": tools.YES}, time(20, 0), "check"),
    ({}, time(11, 0), "check"),
    ({"listed": tools.YES}, time(11, 0), "consistent"),
])
def test_contact_check(answers, at, level):
    assert tools.check_contact(False, date(2027, 1, 5), at, answers).level == level


def test_contact_check_says_when_the_rules_start():
    message = tools.check_contact(True, date(2026, 12, 20), None, {}).message
    assert "start on 1 January 2027" in message


def test_every_plan_item_has_a_real_source_or_says_it_is_advice(corpus):
    for item in tools.PLAN_AHEAD:
        assert all(corpus[c].verbatim_text for c in item.citation_ids) if item.citation_ids else "our advice" in item.why


# --- A second look at AI summaries ---

@pytest.mark.parametrize("text, wrong", [
    ("The insurer will pay ₹12,000 and ₹1,68,000 is not leviable.", True),
    ("You can go to the RBI Ombudsman from 14 Dec 2026.", True),
    ("The bank owes compensation of ₹12,400.", True),
    ("The ₹12,000 fee is not leviable, and ₹1,68,000 is to be claimed from the insurer.", False),
    ("The bank is 13 days late and owes delay compensation of at least ₹3,993.", False),
])
def test_figures_must_be_used_for_the_right_thing(golden, text, wrong):
    assert bool(misplaced_figures(text, run(golden).results)) == wrong


def test_recorded_summaries_pass_the_second_look(golden):
    import json
    cases = {c.case_id: c for c in (golden, load_case(config.BEREAVEMENT_PATH))}
    for row in json.loads((config.DATA_DIR / "agent_runs.json").read_text(encoding="utf-8")):
        case = cases.get(row["case_id"])
        if case and row["co_borrower"] is not None:
            case = case.with_co_borrower(case.loan.demand.demanded_from, row["co_borrower"])
            assert misplaced_figures(row["final"], run(case).results) == []


def test_key_results_name_the_lender_when_there_are_several(two):
    assert any(line.startswith("Sahay Credit NBFC: ") for line in key_results(run(two)))


def test_a_complaint_to_the_bank_alone_gives_no_date_for_the_lender(two):
    loans = [loan.model_copy(update={"grievance_date": None}) for loan in two.loans]
    outcome = run(two.model_copy(update={"loan": loans[0], "other_loans": loans[1:]}))
    assert outcome.ombudsman_for("Krishna Commercial Bank") and not outcome.ombudsman_for("FinTrust Digital NBFC")

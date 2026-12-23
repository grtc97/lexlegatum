"""A family's answers: what is refused, what is built, and what the results then say."""
import copy
import random
from datetime import date, time, timedelta

import pytest

from backend import case_builder as builder
from backend import drafts, engine, sheets
from backend.corpus import load_corpus
from backend.llm import wording_ok

TODAY = date(2026, 12, 23)


def answers(**changes):
    base = {
        "name": "Mohan Lal Verma", "dob": date(1970, 3, 1), "died": date(2026, 10, 1), "place": "Nashik", "religion": "Hindu",
        "gender": "male", "will": "none", "applicant": "Asha Verma", "dispute": "no", "all_listed": True,
        "heirs": [{"name": "Asha Verma", "relation": "widow", "age": 50}, {"name": "Ravi", "relation": "son", "age": 25}],
        "accounts": [{
            "bank": "Example Bank", "type": "commercial", "amount": 800_000, "name_on_record": "MOHAN L VERMA",
            "records_match": "yes", "has_nominee": "no", "stage": "complete", "complete_on": date(2026, 11, 20),
            "our_delay": "no", "demands": ["SUCCESSION_CERTIFICATE"], "complained": "yes", "complained_on": date(2026, 12, 20)}],
        "loans": [{
            "lender": "Example Credit", "taken_on": date(2025, 5, 1), "amount": 200_000, "person": "Asha Verma", "signed": "no",
            "notice_on": date(2026, 12, 1), "total": 110_000, "has_parts": "yes", "principal": 90_000, "interest": 15_000,
            "charges": [{"label": "Field visit fee", "amount": 5_000, "in_kfs": "no"}], "cover": "no",
            "events": [{"kind": "CALL", "on": date(2026, 12, 2), "at": time(21, 5)}], "complained": "no"}],
    }
    return {**base, **changes}


def built(given):
    result = builder.build(given, TODAY)
    assert result.problems == []
    return result.case, engine.run_case(result.case), result.reminders


def changed(part, **values):
    """The base answers with one account or loan changed."""
    given = answers()
    given[part][0] |= values
    return given


def text_of(case, outcome):
    return {x.key: " ".join(x.paragraphs) for x in drafts.build_letters(case, outcome, load_corpus())}


def test_a_full_case_gives_results_and_letters():
    case, outcome, reminders = built(answers())
    assert reminders == [] and not outcome.hitl
    assert outcome.get("HEIR-01").outputs["shares"] == {"Asha Verma": "1/2", "Ravi": "1/2"}
    assert outcome.get("TAT-02").outputs["delay_days"] == 18
    assert outcome.get("LOAN-01").outputs["estate_only_max"] == 105_000
    assert outcome.ombudsman_for("Example Bank") and not outcome.ombudsman_for("Example Credit")
    letters = text_of(case, outcome)
    assert "Recovery agent called me on 02 Dec 2026 at 9:05 PM" in letters["lender"]
    assert "[PAN]" in letters["affidavit"]


def test_a_family_unsure_about_the_papers_gets_a_reminder_and_no_late_claim():
    given = changed("accounts", stage="unsure", complete_on=None)
    case, outcome, reminders = built(given)
    assert case.not_sure == ["papers_A"] and outcome.get("TAT-02") is None
    assert any("every paper for account A" in r for r in reminders)
    assert "with complete documents" not in text_of(case, outcome)["bank"]
    assert builder.build(changed("accounts", stage="unsure", our_delay=None), TODAY).problems


def test_the_person_who_signs_is_the_one_the_family_chose():
    case, outcome, _ = built(answers(applicant="Ravi"))
    letters = text_of(case, outcome)
    assert letters["bank"].startswith("I am Ravi, son and legal heir")
    assert letters["lender"].startswith("I am Asha Verma, widow and legal heir")


def test_a_father_asked_to_pay_is_not_called_an_heir():
    heirs = [*answers()["heirs"], {"name": "Hari", "relation": "father", "age": 75}]
    case, outcome, _ = built({**changed("loans", person="Hari"), "heirs": heirs})
    assert text_of(case, outcome)["lender"].startswith("I am Hari, father of the late")
    refused = builder.build(answers(heirs=heirs, applicant="Hari"), TODAY).problems
    assert any("someone who inherits" in p for p in refused)


@pytest.mark.parametrize("given, words", [
    (answers(name=" "), "Enter the full name"),
    (answers(name="<b>Mohan</b>"), "Check the full name"),
    (answers(died=date(2027, 1, 1)), "in the future"),
    (answers(died=date(1960, 1, 1)), "before the date of birth"),
    (answers(all_listed=False), "Confirm that every close relative is listed"),
    (answers(heirs=[]), "Add at least one family member"),
    (answers(applicant=None), "Choose who will sign"),
    (answers(accounts=[], loans=[]), "at least one bank account or one loan"),
    (changed("accounts", complete_on=date(2026, 9, 1)), "before the date of death"),
    (changed("accounts", amount=0), "Enter the balance"),
    (changed("accounts", stage="paid", paid_on=date(2026, 11, 1)), "before the day the bank had all papers"),
    (changed("loans", total=100_000), "the parts add up to ₹1,10,000 but the total is ₹1,00,000"),
    (changed("loans", taken_on=date(2026, 10, 5)), "dated after the death"),
    (changed("loans", has_parts="no", cover="yes"), "needs the outstanding principal"),
    (changed("loans", person="Someone Else"), "Choose who"),
])
def test_wrong_or_missing_answers_are_explained(given, words):
    result = builder.build(given, TODAY)
    assert result.case is None and any(words in p for p in result.problems), result.problems


def test_two_relatives_with_one_name_are_refused():
    twins = [{"name": n, "relation": "son", "age": 30} for n in ("Ravi", "ravi ")]
    assert any("same name" in p for p in builder.check_family(answers(heirs=twins, applicant="Ravi"), TODAY))


def test_an_unchecked_bank_record_blocks_letters_and_says_what_to_do():
    _, outcome, reminders = built(changed("accounts", records_match="unsure"))
    assert outcome.hitl and "have not been checked yet" in outcome.get("HITL-01").conclusion
    assert "does not match" not in outcome.get("HITL-01").conclusion
    assert any("Letters stay blocked" in r for r in reminders)


def test_a_different_bank_record_goes_to_a_human():
    _, outcome, _ = built(changed("accounts", records_match="no"))
    assert outcome.hitl and "does not match" in outcome.get("HITL-01").conclusion


def test_every_not_sure_becomes_a_reminder():
    given = {**changed("loans", signed="unsure", cover="unsure"), "will": "unsure"}
    given["loans"][0]["charges"][0]["in_kfs"] = "unsure"
    given["accounts"][0]["has_nominee"] = "unsure"
    _, outcome, reminders = built(given)
    assert len(reminders) == 5
    assert not outcome.get("LOAN-03")  # an uncertain charge is never called "not leviable"


def test_charges_on_a_loan_older_than_the_rbi_rule_are_not_flagged():
    _, outcome, reminders = built(changed("loans", taken_on=date(2024, 9, 30)))
    assert not outcome.get("LOAN-03") and any("before 01 Oct 2024" in r for r in reminders)
    assert built(changed("loans", taken_on=date(2024, 10, 1)))[1].get("LOAN-03")


@pytest.mark.parametrize("changes", [
    {"gender": "female"}, {"religion": "Sikh"}, {"dispute": "yes"}, {"will": "contested"},
    {"heirs": [*answers()["heirs"], {"name": "Tara", "relation": "grandchild", "age": 20}]},
    {"heirs": [*answers()["heirs"], {"name": "Tara", "relation": "daughter", "age": 9}]},
])
def test_cases_outside_the_rules_go_to_a_human(changes):
    assert built(answers(**changes))[1].hitl


def test_a_signed_loan_makes_that_person_liable():
    _, outcome, _ = built(changed("loans", signed="yes"))
    assert outcome.get("LOAN-02").outputs["own_assets_liability"] == 105_000


def test_the_summary_does_not_show_a_pan_that_was_never_entered():
    import io
    from docx import Document
    case, outcome, _ = built(answers())
    text = "\n".join(p.text for p in Document(io.BytesIO(sheets.summary_docx(case, outcome, load_corpus()))).paragraphs)
    assert "PAN" not in text and "Entered by the family" in text


def _random(rng):
    """Random answers; about half have something removed or out of range."""
    given = copy.deepcopy(answers())
    pick = lambda options: rng.choice(list(options))  # noqa: E731
    given |= {"will": pick(builder.WILLS), "religion": pick(builder.RELIGIONS[:2]), "gender": pick(["male", "male", "female"]),
              "dispute": pick(["no", "no", "yes"])}
    given["heirs"] = [{"name": f"Person {chr(65 + i)}", "relation": pick(list(builder.RELATIONS)[:8]), "age": rng.randint(10, 80)}
                      for i in range(rng.randint(1, 5))]
    names = [h["name"] for h in given["heirs"]]
    given["applicant"] = pick(names)
    account, loan = given["accounts"][0], given["loans"][0]
    given["accounts"] = [{**account, "bank": f"Bank {i}", "amount": rng.randint(1, 3_000_000), "stage": pick(builder.STAGES),
                          "records_match": pick(["yes", "yes", "yes", "unsure", "no"]), "has_nominee": pick(builder.YES_NO),
                          "nominee": names[0], "paid_on": TODAY, "our_delay": pick(builder.YES_NO),
                          "complete_on": TODAY - timedelta(days=rng.randint(0, 100))} for i in range(rng.randint(0, 3))]
    given["loans"] = [{**copy.deepcopy(loan), "lender": f"Lender {i}", "person": pick(names), "signed": pick(builder.YES_NO_UNSURE),
                       "has_parts": pick(builder.YES_NO), "cover": pick(builder.YES_NO_UNSURE), "insurer": "Insurer",
                       "policy_number": "P-1", "policy_start": date(2025, 5, 1),
                       "events": [{"kind": pick(builder.EVENTS), "on": TODAY, "at": pick([None, time(12), time(22)])}]}
                      for i in range(rng.randint(0, 3))]
    if rng.random() < 0.5:
        target = pick([given, *given["heirs"], *given["accounts"], *given["loans"]])
        key = pick(k for k in target if not isinstance(target[k], list))
        target[key] = pick([None, ""]) if isinstance(target[key], str) else None
    return given


def test_random_answers_give_a_safe_case_or_a_clear_problem():
    corpus, cases = load_corpus(), 0
    for seed in range(500):
        result = builder.build(_random(random.Random(seed)), TODAY)
        assert (result.case is None) == bool(result.problems), seed
        if result.case is None:
            assert "Some answers do not fit together" not in " ".join(result.problems), seed  # always a specific problem
            continue
        cases += 1
        outcome = engine.run_case(result.case)
        if not outcome.hitl:
            letters = drafts.build_letters(result.case, outcome, corpus)
            assert all(wording_ok(" ".join(x.paragraphs)) for x in letters), seed
            assert sheets.summary_docx(result.case, outcome, corpus)
    assert cases > 50


def test_the_date_of_birth_never_reaches_the_ai():
    from backend import agent, llm
    case, outcome, _ = built(answers())
    run = agent.AgentRun(case, None, load_corpus(), "goal")
    sent = [llm.build_facts(case, outcome)]
    for name, tool in agent._RUNNERS.items():
        try:
            sent.append(str(tool(run, {"account_id": "A", "citation_id": "CPC-50-2"})))
        except agent.ToolError:
            continue
    for letter in drafts.build_letters(case, outcome, load_corpus()):
        sent += [p for p in letter.paragraphs if p not in letter.locked]  # only these can be polished
    assert len(sent) > 10 and "Mohan Lal Verma" in " ".join(sent)
    assert not any(x in " ".join(sent) for x in ("1970", "[PAN]"))


def test_an_age_can_be_left_out_if_the_person_is_known_to_be_an_adult():
    heirs = answers()["heirs"]
    blank = {**heirs[1], "age": None}
    assert any("choose if the person is 18 or older" in p for p in builder.build(answers(heirs=[heirs[0], blank]), TODAY).problems)
    _, outcome, _ = built(answers(heirs=[heirs[0], {**blank, "adult": "yes"}]))
    assert not outcome.hitl
    for adult in ("no", "unsure"):
        case, outcome, reminders = built(answers(heirs=[heirs[0], {**blank, "adult": adult}]))
        assert outcome.hitl and case.not_sure == (["age_Ravi"] if adult == "unsure" else [])
        assert bool(reminders) == (adult == "unsure")

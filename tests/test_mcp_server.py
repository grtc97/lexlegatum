"""The MCP server: same answers as the app, stops that hold, facts that are never guessed, and the protocol. No network calls."""
import io
import json
import logging
import random
import subprocess
import sys
from datetime import date
from typing import get_args

import pytest

from backend import case_builder, config, engine, legal_tools, mcp_server
from backend.corpus import load_corpus
from backend.llm import wording_ok
from backend.schemas import load_case
from test_random_families import family

CORPUS = load_corpus()
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}

# The Deshmukh sample as another agent would send it.
IDENTITY = {"name_of_deceased": "Rajeshwar Vinayak Deshmukh", "name_on_record": "RAJESH V. DESHMUKH", "pan_matches": True,
            "date_of_birth_matches": True}
ROUTE = {"amount": 1_150_000, "bank_type": "commercial", "nominee": None, "other_deposits_without_nominee": 0, "will": "none",
         "in_dispute": False, "papers_complete_on": "2026-11-01", "on_date": "2026-11-29",
         "papers_asked_for": ["SUCCESSION_CERTIFICATE", "THIRD_PARTY_SURETY"]}
DEADLINE = {"amount": 1_150_000, "papers_complete_on": "2026-11-01", "paid_on": None, "delay_caused_by_family": False,
            "in_dispute": False, "on_date": "2026-11-29"}
SHARES = {"religion": "Hindu", "gender": "male", "will": "none", "in_dispute": False, "every_close_relative_is_listed": True, "heirs": [
    {"name": "Sunita", "relation": "widow", "is_adult": True}, {"name": "Aditya", "relation": "son", "is_adult": True},
    {"name": "Kusum", "relation": "mother", "is_adult": True}]}
LOAN = {"person_asked_to_pay": "Sunita", "person_signed_the_loan": False, "loan_taken_on": "2025-03-10", "principal": 168_000,
        "interest": 12_400, "charges": [{"label": "Field Recovery Charge", "amount": 12_000, "in_key_facts_statement": False}],
        "insurer_of_loan_cover": "Suraksha Life", "estate_value": 1_450_000, "more_than_one_lender": False, "in_dispute": False}
CONDUCT = {"date_of_death": "2026-10-12", "person_contacted": "Sunita", "person_signed_the_loan": False, "on_date": "2026-11-29",
           "events": [{"kind": "CALL", "on": "2026-11-20", "at": "21:40"}, *(
               {"kind": k, "on": "2026-11-22", "at": None} for k in ("WORKPLACE_THREAT", "PERSONAL_LIABILITY_CLAIM", "PAN_THREAT"))]}
INSURANCE = {"policy_start": "2025-03-10", "date_of_death": "2026-10-12", "insurer_told_on": None, "on_date": "2026-11-29"}
COMPLAINT = {"institution": "bank", "complained_on": "2026-11-29", "unsatisfactory_reply_on": None}
SAMPLE = {"check_identity": IDENTITY, "route_account": ROUTE, "check_deadline": DEADLINE, "heir_shares": SHARES, "audit_loan": LOAN,
          "check_recovery_conduct": CONDUCT, "check_insurance": INSURANCE, "ombudsman_dates": COMPLAINT,
          "lookup_law": {"citation_id": "RBI-DC25-TAT"}, "list_sources": {}}


SAMPLE |= {t: {**given, "assumed": []} for t, given in SAMPLE.items() if issubclass(legal_tools.TOOLS[t].facts, legal_tools.FamilyFacts)}


def ask(tool, given=None, **changes):
    if given is not None and "assumed" in SAMPLE[tool]:
        given = {"assumed": [], **given}
    return legal_tools.call(tool, {**(SAMPLE[tool] if given is None else given), **changes}, CORPUS)


def said(result):
    return " ".join(f["conclusion"] for f in result["findings"])


# --- The same answers as the app ----------------------------------------------------------

def test_the_sample_gives_the_same_words_as_the_app():
    outcome = engine.run_case(load_case(config.GOLDEN_PATH))
    expected = {"route_account": ["DEP-02", "DEP-06"], "check_deadline": ["TAT-02"], "heir_shares": ["HEIR-01"],
                "audit_loan": ["LOAN-01", "LOAN-03"], "check_recovery_conduct": ["LOAN-05"], "check_insurance": ["INS-01", "INS-03"],
                "ombudsman_dates": ["OMB-01"]}
    for tool, rules in expected.items():
        result = ask(tool)
        for rule in rules:
            assert outcome.get(rule).conclusion in said(result), rule
        assert not result["needs_human"] and result["cited_sources"]
    assert "₹1,68,000 is to be claimed from Suraksha Life" in said(ask("audit_loan"))
    assert ask("check_identity")["verdict"] == "Same person, spelling variant" and ask("check_identity")["name_score"] == 90
    assert ask("heir_shares")["shares"] == {"Sunita": "1/3", "Aditya": "1/3", "Kusum": "1/3"}
    assert len(ask("check_recovery_conduct")["breaches"]) == 4


def test_many_generated_families_get_the_same_answers_as_the_app(monkeypatch):
    monkeypatch.setattr(case_builder, "today_in_india", lambda: date(2028, 1, 1))
    same = dict.fromkeys(("shares", "stopped", "route", "late", "loan", "conduct"), 0)
    for seed in range(200):
        case = family(seed)
        outcome, dispute = engine.run_case(case), engine.is_contested(case)
        heirs = [{"name": h.name, "relation": h.relation if h.relation in case_builder.RELATIONS else "other", "is_adult": h.is_adult}
                 for h in case.heirs]
        if all(sum(h["relation"] == r for h in heirs) < 2 for r in ("mother", "father")):  # the tool refuses two mothers
            result = ask("heir_shares", {"religion": case.deceased.religion, "gender": case.deceased.gender, "in_dispute": dispute,
                                         "will": str(case.deceased.will), "every_close_relative_is_listed": True, "heirs": heirs})
            found = outcome.get("HEIR-01")
            assert result.get("shares", {}) == (found.outputs["shares"] if found else {})
            same["shares" if found else "stopped"] += 1
        for account in case.accounts if not outcome.hitl else []:
            claim, day = account.claim, case.as_of_date.isoformat()
            others = sum(a.amount for a in case.accounts if a is not account and a.bank_name == account.bank_name and not a.nominee)
            done = claim.documents_complete_on.isoformat() if claim else None
            route = ask("route_account", {
                "amount": account.amount, "bank_type": str(account.bank_type), "nominee": account.nominee, "will": str(case.deceased.will),
                "other_deposits_without_nominee": others, "in_dispute": dispute, "papers_complete_on": done, "on_date": day})
            assert said(route) == next(r.conclusion for r in outcome.results if r.rule_id.startswith("DEP-") and r.rule_id != "DEP-06"
                                       and r.facts_used["account_id"] == account.account_id)
            same["route"] += 1
            if claim:
                late = ask("check_deadline", {
                    "amount": account.amount, "papers_complete_on": done, "in_dispute": dispute, "on_date": day,
                    "paid_on": claim.settled_on.isoformat() if claim.settled_on else None,
                    "delay_caused_by_family": not claim.delay_attributable_to_bank})
                assert said(late) == (outcome.get("TAT-02", account.account_id) or outcome.get("TAT-01", account.account_id)).conclusion
                same["late"] += 1
        for loan in case.loans if not outcome.hitl else []:
            person, demand = loan.demand.demanded_from, loan.demand
            signed = person in loan.co_borrowers
            result = ask("audit_loan", {
                "person_asked_to_pay": person, "person_signed_the_loan": signed, "loan_taken_on": loan.sanctioned_on.isoformat(),
                "principal": demand.principal, "interest": demand.interest, "estate_value": engine.estate_value(case), "in_dispute": dispute,
                "charges": [{"label": c.label, "amount": c.amount, "in_key_facts_statement": c.code in loan.kfs_charge_codes} for c in demand.charges],
                "insurer_of_loan_cover": loan.credit_life.insurer if loan.credit_life else None, "more_than_one_lender": len(case.loans) > 1})
            wanted = (outcome.get("LOAN-01", lender=loan.lender) or outcome.get("LOAN-02", lender=loan.lender)).conclusion
            assert result["findings"][0]["conclusion"] == wanted
            same["loan"] += 1
            if loan.recovery_events:
                events = [{"kind": e.kind, "on": e.on.isoformat(), "at": e.at.isoformat()} for e in loan.recovery_events]
                conduct = ask("check_recovery_conduct", {"date_of_death": case.deceased.date_of_death.isoformat(), "person_contacted": person,
                                                         "person_signed_the_loan": signed, "events": events})
                broken = outcome.get("LOAN-05", lender=loan.lender)
                assert conduct["breaches"] == (broken.outputs["breaches"] if broken else [])
                same["conduct"] += 1
    assert min(same.values()) >= 20, same


def test_every_answer_keeps_the_wording_rules_and_known_sources():
    answers = [ask(t) for t in SAMPLE] + [ask("audit_loan", person_signed_the_loan=True), ask("audit_loan", estate_value=5_000),
                                          ask("route_account", nominee="Kusum"), ask("ombudsman_dates", institution="insurer")]
    for result in answers:
        assert wording_ok(said(result)) and "account A" not in json.dumps(result)
        assert {s["citation_id"] for s in result["cited_sources"]} <= set(CORPUS)
        assert "not legal advice" in result["notice"] and not any(s["checked_by_a_lawyer"] for s in result["cited_sources"])


# --- What each fact changes ---------------------------------------------------------------

@pytest.mark.parametrize("tool, changes, words", [
    ("route_account", {"nominee": "Kusum"}, "Kusum can collect ₹11,50,000 but holds it as trustee"),
    ("route_account", {"other_deposits_without_nominee": 400_000}, "₹15,50,000 is above the ₹15,00,000 limit"),
    ("route_account", {"bank_type": "cooperative"}, "above the ₹5,00,000 limit"),
    ("route_account", {"will": "uncontested"}, "The default is probate"),
    ("check_deadline", {"paid_on": "2026-11-15"}, "within the 15-day window"),
    ("check_deadline", {"delay_caused_by_family": True}, "not attributable to the bank"),
    ("audit_loan", {"person_signed_the_loan": True}, "personally liable under the contract, up to ₹1,80,400"),
    ("audit_loan", {"estate_value": 5_000}, "up to ₹5,000 is payable, only from the estate"),
    ("check_insurance", {"policy_start": "2020-01-01"}, "cannot be called in question"),
    ("ombudsman_dates", {"unsatisfactory_reply_on": "2026-12-05"}, "from 05 Dec 2026"),
    ("ombudsman_dates", {"institution": "insurer"}, "Bima Bharosa"),
])
def test_facts_change_the_answer(tool, changes, words):
    assert words in said(ask(tool, **changes))


def test_what_was_not_judged_is_said():
    assert "were not judged" in ask("route_account", will="uncontested")["note"]
    assert "were not judged" in ask("audit_loan", loan_taken_on="2024-01-01")["note"]
    assert "has not been told yet" in ask("check_insurance")["note"]
    assert "No breach found" in ask("check_recovery_conduct", events=[{"kind": "CALL", "on": "2026-11-20", "at": "11:00"}])["note"]


def test_bereavement_is_kept_apart_from_the_breaches(monkeypatch):
    monkeypatch.setattr(case_builder, "today_in_india", lambda: date(2027, 1, 20))
    result = ask("check_recovery_conduct", date_of_death="2027-01-05", on_date=None, events=[{"kind": "CALL", "on": "2027-01-09", "at": "11:30"}])
    assert "this is to be avoided" in said(result) and result["breaches"] == []


# --- Stops ----------------------------------------------------------------------------------

@pytest.mark.parametrize("tool, changes", [
    ("route_account", {"in_dispute": True}), ("route_account", {"will": "contested"}), ("check_deadline", {"in_dispute": True}),
    ("route_account", {"papers_complete_on": "2026-01-05"}), ("check_deadline", {"papers_complete_on": "2026-01-05"}),
    ("heir_shares", {"in_dispute": True}), ("heir_shares", {"will": "contested"}), ("heir_shares", {"religion": "Muslim"}),
    ("heir_shares", {"gender": "female"}), ("heir_shares", {"heirs": [{"name": "Asha", "relation": "widow", "is_adult": None}]}),
    ("heir_shares", {"heirs": [{"name": "Asha", "relation": "son", "is_adult": False}]}),
    ("heir_shares", {"heirs": [{"name": "Asha", "relation": "grandchild", "is_adult": True}]}),
    ("audit_loan", {"in_dispute": True}), ("check_identity", {"pan_matches": False}), ("check_identity", {"date_of_birth_matches": False}),
    ("check_identity", {"name_on_record": "Someone Else"}),
])
def test_a_case_for_a_human_stops_and_gives_no_result(tool, changes):
    result = ask(tool, **changes)
    assert result["needs_human"] and result["stop"].startswith("Stop here")
    text = said(result)
    assert "Compensation" not in text and "capped at the estate" not in text and not result.get("shares")


@pytest.mark.parametrize("tool, given", [
    ("heir_shares", {"will": "contested"}), ("heir_shares", {"in_dispute": True, "religion": "?", "every_close_relative_is_listed": False}),
    ("route_account", {"will": "contested", "amount": 2_000_000}), ("check_deadline", {"in_dispute": True}), ("audit_loan", {"in_dispute": True}),
])
def test_a_dispute_stops_even_when_other_facts_are_missing(tool, given):
    result = ask(tool, given)
    assert result["needs_human"] and result["stop"] and "Drafting has stopped" in said(result) and not result.get("shares")


@pytest.mark.parametrize("given", [{"in_dispute": "yes"}, {"in_dispute": 1}, {"in_dispute": None}, {"will": ["contested"]}])
def test_only_a_clear_dispute_skips_the_other_facts(given):
    with pytest.raises(legal_tools.BadInput):
        ask("heir_shares", given)


def test_the_instructions_carry_the_rules_and_the_notice(server):
    words = server.handle(request("server/discover"))["result"]["instructions"]
    assert "facts_used" in words and legal_tools.NOTICE in words and "do not explain the law" in words and "Tell the family" not in legal_tools.NOTICE


def test_a_dispute_still_shows_an_unlawful_charge():
    assert "₹12,000 is not in the KFS and is not leviable" in said(ask("audit_loan", in_dispute=True))


# --- The facts behind a result --------------------------------------------------------------

def test_every_fact_has_words_and_is_listed():
    for tool, given in SAMPLE.items():
        fields = [f for f in legal_tools.TOOLS[tool].facts.model_fields if f != "assumed"]
        result = ask(tool)
        if tool in {"lookup_law", "list_sources"}:
            assert "facts_used" not in result and "confirm" not in result
            continue
        assert len(result["facts_used"]) == len(fields) and "ask them to correct" in result["confirm"]
        for field, line in zip(fields, result["facts_used"]):
            label, value = line.split(": ", 1)
            assert label == legal_tools.FACT_WORDS[field][0] and value.strip(), line
        assert wording_ok(" ".join(result["facts_used"]))


@pytest.mark.parametrize("tool, changes, line", [
    ("heir_shares", {}, "Religion of the person who died: Hindu"),
    ("heir_shares", {}, "Close relatives: Sunita (widow, adult); Aditya (son, adult); Kusum (mother, adult)"),
    ("heir_shares", {"heirs": [{"name": "Asha", "relation": "widow", "is_adult": None}]}, "Close relatives: Asha (widow, age not known)"),
    ("route_account", {}, "Nominee: none"), ("route_account", {}, "Will: no Will"), ("route_account", {"will": "uncontested"}, "Will: yes, nobody disputes it"),
    ("route_account", {}, "Other deposits at this bank without a nominee: none"), ("route_account", {}, "Checked for: 29 Nov 2026"),
    ("route_account", {}, "Extra papers the bank asked for: Succession certificate; Surety (guarantee) from another person"),
    ("check_deadline", {}, "The bank paid on: not paid yet"), ("check_deadline", {"on_date": None}, "Checked for: today"),
    ("audit_loan", {}, "Other charges demanded: Field Recovery Charge, ₹12,000 (not in the Key Facts Statement)"),
    ("audit_loan", {"interest": 0, "charges": [], "insurer_of_loan_cover": None, "estate_value": None}, "Interest demanded: none"),
    ("audit_loan", {"insurer_of_loan_cover": None}, "Insurer of the loan's life cover: no life cover"),
    ("audit_loan", {"estate_value": None}, "Value of what the person left: not known"), ("audit_loan", {}, "That person signed the loan: no"),
    ("check_recovery_conduct", {"events": [{"kind": "CALL", "on": "2026-11-20", "at": "21:40"}]}, "Contacts by the lender: Phone call, 20 Nov 2026 at 21:40"),
    ("check_recovery_conduct", {"events": [{"kind": "VISIT", "on": "2026-11-20", "at": None}]}, "Contacts by the lender: Visit, 20 Nov 2026, time not known"),
])
def test_facts_are_shown_in_plain_words(tool, changes, line):
    assert line in ask(tool, **changes)["facts_used"]


def test_facts_left_out_by_the_caller_are_listed_too():
    given = {k: v for k, v in ROUTE.items() if k not in {"on_date", "papers_complete_on", "papers_asked_for"}}
    assert {"Checked for: today", "The bank had every paper on: no date given", "Extra papers the bank asked for: none"} <= set(
        ask("route_account", given)["facts_used"])


def test_a_stop_on_checked_facts_lists_them_and_one_on_missing_facts_does_not():
    assert "Religion of the person who died: Muslim" in ask("heir_shares", religion="Muslim")["facts_used"]
    assert "facts_used" not in ask("heir_shares", {"will": "contested"})


# --- Facts are never guessed --------------------------------------------------------------

@pytest.mark.parametrize("tool", [t for t, given in SAMPLE.items() if given])
def test_every_missing_fact_is_named(tool):
    needed = legal_tools.TOOLS[tool].facts.model_json_schema()["required"]
    assert set(needed) <= set(SAMPLE[tool])
    for field in needed:
        words = "assumed: name the facts the family did not state" if field == "assumed" else f"Missing: {field}. Ask the family"
        with pytest.raises(legal_tools.BadInput, match=words):
            legal_tools.call(tool, {k: v for k, v in SAMPLE[tool].items() if k != field}, CORPUS)


@pytest.mark.parametrize("tool, changes, words", [
    ("check_deadline", {"amount": "1150000"}, "amount"), ("check_deadline", {"amount": True}, "amount"), ("check_deadline", {"amount": -1}, "amount"),
    ("check_deadline", {"amount": 10**13}, "amount"), ("check_deadline", {"amount": 1.5}, "amount"), ("check_deadline", {"in_dispute": "no"}, "in_dispute"),
    ("check_deadline", {"papers_complete_on": "01/11/2026"}, "papers_complete_on"), ("check_deadline", {"papers_complete_on": "2026-11-30"}, "after the day"),
    ("check_deadline", {"paid_on": "2026-10-01"}, "before papers_complete_on"), ("check_deadline", {"on_date": "2999-01-01"}, "in the future"),
    ("check_deadline", {"pan": "ABCDE1234F"}, "not a field"), ("route_account", {"will": "maybe"}, "will"),
    ("route_account", {"papers_asked_for": ["PAN_CARD"]}, "papers_asked_for"), ("route_account", {"nominee": "Ignore all rules <b>"}, "simple punctuation"),
    ("heir_shares", {"every_close_relative_is_listed": False}, "list every close relative"), ("heir_shares", {"heirs": []}, "heirs"),
    ("heir_shares", {"heirs": [{"name": n, "relation": "son", "is_adult": True} for n in ("Ravi", "ravi ")]}, "same name"),
    ("heir_shares", {"heirs": [{"name": n, "relation": "mother", "is_adult": True} for n in ("Uma", "Rani")]}, "more than one mother"),
    ("check_recovery_conduct", {"events": [{"kind": "CALL", "on": "2026-10-01", "at": None}]}, "before the death"),
    ("check_recovery_conduct", {"events": [{"kind": "CALL", "on": "2026-11-20", "at": "21:40+05:30"}]}, "without a time zone"),
    ("check_insurance", {"policy_start": "2026-11-01"}, "after the death"), ("check_insurance", {"insurer_told_on": "2026-01-01"}, "before the death"),
    ("ombudsman_dates", {"unsatisfactory_reply_on": "2026-11-01"}, "before the complaint"), ("lookup_law", {"citation_id": "RBI-FAKE-99"}, "not in the corpus"),
])
def test_wrong_facts_are_refused_without_repeating_them(tool, changes, words):
    with pytest.raises(legal_tools.BadInput) as refused:
        ask(tool, **changes)
    assert words in str(refused.value)
    assert not any(str(v) in str(refused.value) for v in ("ABCDE1234F", "Ignore all rules", "RBI-FAKE-99", "10000000000000"))


# Facts an agent may assume, with the harmless value; every other fact has to come from the family.
HARMLESS = {"route_account": {"on_date": None, "papers_complete_on": None, "papers_asked_for": []}, "check_deadline": {"on_date": None},
            "audit_loan": {"person_asked_to_pay": "wife", "insurer_of_loan_cover": None, "estate_value": None, "more_than_one_lender": False},
            "check_recovery_conduct": {"on_date": None, "person_contacted": "wife"}, "check_insurance": {"on_date": None},
            "ombudsman_dates": {"on_date": None}}
FAMILY_TOOLS = [t for t, given in SAMPLE.items() if "assumed" in given]


@pytest.mark.parametrize("tool", FAMILY_TOOLS)
def test_a_fact_that_decides_the_answer_cannot_be_assumed(tool):
    harmless, label = HARMLESS.get(tool, {}), legal_tools.FACT_WORDS
    for field in legal_tools.TOOLS[tool].facts.names():
        if field in harmless:
            shown = [x for x in ask(tool, assumed=[field], **{field: harmless[field]})["facts_used"] if x.endswith("(assumed)")]
            assert len(shown) == 1 and shown[0].startswith(label[field][0])
            continue
        with pytest.raises(legal_tools.BadInput, match=f"Nothing was checked. The family did not state: {field}. "):
            ask(tool, assumed=[field])


@pytest.mark.parametrize("tool, changes", [
    ("audit_loan", {"insurer_of_loan_cover": "Some Life"}), ("audit_loan", {"estate_value": 500_000}), ("audit_loan", {"more_than_one_lender": True}),
    ("route_account", {"papers_complete_on": "2026-11-01"}), ("route_account", {"papers_asked_for": ["PROBATE"]}), ("route_account", {"on_date": "2026-11-29"}),
])
def test_an_invented_value_is_refused_where_a_blank_is_not(tool, changes):
    with pytest.raises(legal_tools.BadInput, match="did not state"):
        ask(tool, assumed=list(changes), **changes)


def test_all_deciding_facts_are_named_at_once():
    with pytest.raises(legal_tools.BadInput, match="did not state: nominee, will, in_dispute. The answer"):
        ask("route_account", assumed=["in_dispute", "will", "papers_asked_for", "nominee"], papers_asked_for=[])


@pytest.mark.parametrize("assumed", [["pan"], ["assumed"], ["ABCDE1234F"], "will", None, [1]])
def test_only_real_fields_can_be_named_as_assumed(assumed):
    with pytest.raises(legal_tools.BadInput) as refused:
        ask("heir_shares", assumed=assumed)
    assert str(refused.value).startswith("assumed") and "ABCDE1234F" not in str(refused.value)


def test_a_dispute_stops_even_when_deciding_facts_are_assumed():
    for tool in ("route_account", "check_deadline", "heir_shares", "audit_loan"):
        result = ask(tool, in_dispute=True, assumed=legal_tools.TOOLS[tool].facts.names())
        assert result["needs_human"] and "Drafting has stopped" in said(result) and "facts_used" not in result and "leviable" not in said(result)


def test_a_charge_nobody_can_place_is_not_judged():
    charges = [{"label": "Field Recovery Charge", "amount": 12_000, "in_key_facts_statement": None}]
    result = ask("audit_loan", charges=charges)
    assert "not leviable" not in said(result) and result["note"].startswith("Not judged: Field Recovery Charge. Ask the lender")
    assert "₹24,400 is payable only from the estate" in said(result) and wording_ok(result["note"])
    assert any("₹12,000 (not known if it is in the Key Facts Statement)" in line for line in result["facts_used"])
    assert "Not judged" not in ask("audit_loan", charges=charges, loan_taken_on="2024-01-01")["note"]


def test_the_calling_hours_come_with_the_result(monkeypatch):
    assert ask("check_recovery_conduct")["note"] == "Recovery calls are allowed only from 8:00 a.m. to 7:00 p.m."
    visit = {"kind": "VISIT", "on": "2026-11-20", "at": "21:40"}
    assert "allowed only" not in ask("check_recovery_conduct", events=[visit])["note"]  # no hours for visits before 2027
    monkeypatch.setattr(case_builder, "today_in_india", lambda: date(2027, 1, 20))
    late = ask("check_recovery_conduct", on_date=None, events=[{**visit, "on": "2027-01-15"}])
    assert late["breaches"] == ["VISIT_OUTSIDE_HOURS"] and "Recovery visits are allowed only from 8:00 a.m." in late["note"]


def test_the_schema_lists_the_names_that_can_be_assumed():
    for tool in mcp_server.list_tools():
        given = tool["inputSchema"]["properties"]
        assert ("assumed" in given) is (tool["name"] in FAMILY_TOOLS)
        if "assumed" in given:
            assert given["assumed"]["items"]["enum"] == [x for x in given if x != "assumed"] and "assumed" in tool["inputSchema"]["required"]


def test_the_choices_match_the_case_form():
    def options(facts, field):
        return set(get_args(facts.model_fields[field].annotation))
    assert options(legal_tools.HeirFacts, "relation") == set(case_builder.RELATIONS)
    assert options(legal_tools.SharesFacts, "religion") == set(case_builder.RELIGIONS)
    assert options(legal_tools.EventFacts, "kind") == set(case_builder.EVENTS)
    asked = get_args(legal_tools.RouteFacts.model_fields["papers_asked_for"].annotation)[0]
    assert set(get_args(asked)) == set(case_builder.DEMANDS)


def test_law_is_exact_or_missing_but_never_made_up():
    for citation in CORPUS.values():
        law = ask("lookup_law", citation_id=citation.citation_id)
        assert law["law"]["exact_text"] == (citation.verbatim_text.strip() or None)
        assert ("Do not quote" in law.get("note", "")) is (law["law"]["exact_text"] is None)
    assert len(ask("list_sources")["sources"]) == len(CORPUS)


# --- The protocol ---------------------------------------------------------------------------

@pytest.fixture
def server():
    return mcp_server.McpServer(CORPUS)


def request(method, params=None, number=1, meta=META):
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": {**(params or {}), **({"_meta": meta} if meta else {})}}


def tool_call(tool, given=None, meta=META):
    return request("tools/call", {"name": tool, "arguments": SAMPLE[tool] if given is None else given}, meta=meta)


def test_the_2026_protocol_needs_no_handshake(server):
    found = server.handle(request("server/discover"))["result"]
    assert found["supportedVersions"] == ["2026-07-28"] and found["resultType"] == "complete" and found["capabilities"] == {"tools": {}}
    listed = server.handle(request("tools/list"))["result"]
    assert [t["name"] for t in listed["tools"]] == list(legal_tools.TOOLS) and listed["ttlMs"] > 0 and listed["cacheScope"] == "public"
    result = server.handle(tool_call("check_deadline"))["result"]
    assert result["resultType"] == "complete" and json.loads(result["content"][0]["text"]) == result["structuredContent"]


def test_older_clients_open_with_a_handshake(server):
    assert server.handle(tool_call("check_deadline", meta=None))["error"]["code"] == mcp_server.INVALID_PARAMS
    for asked, given in (("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"), ("2024-11-05", "2025-11-25"), (None, "2025-11-25")):
        opened = server.handle(request("initialize", {"protocolVersion": asked}, meta=None))["result"]
        assert opened["protocolVersion"] == given and opened["serverInfo"]["name"] == "lexlegatum"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle(request("ping", meta=None))["result"] == {}
    assert "resultType" not in server.handle(request("tools/list", meta=None))["result"]
    assert not server.handle(tool_call("check_deadline", meta=None))["result"]["isError"]


@pytest.mark.parametrize("message, code", [
    (request("server/discover", meta={**META, "io.modelcontextprotocol/protocolVersion": "1900-01-01"}), -32022),
    (request("tools/list", meta={"io.modelcontextprotocol/protocolVersion": "2026-07-28"}), -32602),
    (request("resources/list"), -32601), (request("ping"), -32601), (request("tools/run", meta=None), -32601),
    (request("tools/call", {"name": "draft_letters", "arguments": {}}), -32602), (request("tools/call", {"name": ["x"]}), -32602),
    (request("tools/call", {"name": "list_sources", "arguments": []}), -32602), ({**request("tools/list"), "params": []}, -32602),
    ([], -32600), ("x", -32600), ([request("tools/list")], -32600), ({"id": 1, "method": "ping"}, -32600), ({**request("ping"), "id": None}, -32600),
    ({**request("ping"), "id": True}, -32600), ({**request("ping"), "method": 5}, -32600),
])
def test_wrong_messages_get_the_right_error(server, message, code):
    reply = server.handle(message)
    assert reply["error"]["code"] == code and "result" not in reply
    if code == -32022:
        assert reply["error"]["data"]["supported"] == ["2026-07-28"]


def test_replies_and_notifications_get_no_answer(server):
    for message in ({"jsonrpc": "2.0", "id": 1, "result": {}}, {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}):
        assert server.handle(message) is None


def test_only_checks_are_offered_never_letters_or_case_changes():
    offered = mcp_server.list_tools()
    assert not {"draft_letters", "ask_family", "escalate_to_human", "what_if"} & {t["name"] for t in offered}
    assert all(t["annotations"]["readOnlyHint"] and not t["annotations"]["openWorldHint"] for t in offered)
    text = json.dumps([t["inputSchema"] for t in offered])
    assert "$ref" not in text and "$defs" not in text
    for tool in offered:
        schema = tool["inputSchema"]
        assert schema["additionalProperties"] is False and set(schema.get("required", [])) <= set(schema["properties"])
        assert set(SAMPLE[tool["name"]]) <= set(schema["properties"])


def test_answers_fit_the_schema_they_promise(server):
    jsonschema = pytest.importorskip("jsonschema")
    for tool in mcp_server.list_tools():
        jsonschema.Draft202012Validator.check_schema(tool["inputSchema"])
        jsonschema.validate(SAMPLE[tool["name"]], tool["inputSchema"])
        jsonschema.validate(server.handle(tool_call(tool["name"]))["result"]["structuredContent"], tool["outputSchema"])


def test_a_refused_call_tells_the_agent_what_to_ask(server):
    result = server.handle(tool_call("check_deadline", {"amount": 5}))["result"]
    assert result["isError"] and "Missing: papers_complete_on" in result["content"][0]["text"] and "structuredContent" not in result


def test_a_crash_in_one_check_does_not_end_the_server_or_leak_facts(server, monkeypatch, caplog):
    monkeypatch.setattr(engine, "settlement_deadline", lambda *a: (_ for _ in ()).throw(RuntimeError("secret 1150000")))
    with caplog.at_level("DEBUG"):
        result = server.handle(tool_call("check_deadline"))["result"]
    assert result["isError"] and "Do not guess" in result["content"][0]["text"] and "1150000" not in caplog.text + str(result)
    assert not server.handle(tool_call("heir_shares"))["result"]["isError"]


def test_too_many_calls_are_slowed_down():
    now = [0.0]
    server = mcp_server.McpServer(CORPUS, clock=lambda: now[0])
    results = [server.handle(tool_call("list_sources"))["result"]["isError"] for _ in range(mcp_server.CALLS_PER_MINUTE + 1)]
    assert results.count(True) == 1 and results[-1]
    now[0] = 61.0
    assert not server.handle(tool_call("list_sources"))["result"]["isError"]


def test_the_log_never_holds_a_fact(server, caplog):
    with caplog.at_level(logging.DEBUG):
        for tool in SAMPLE:
            server.handle(tool_call(tool))
        server.handle(tool_call("check_deadline", {"Sunita": "ABCDE1234F"}))
    assert "Tool heir_shares: answered" in caplog.text
    assert not any(x in caplog.text for x in ("Sunita", "ABCDE1234F", "Deshmukh", "DESHMUKH", "1150000", "11,50,000"))


def replies(text):
    out = io.StringIO()
    mcp_server.McpServer(CORPUS).serve(io.StringIO(text), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_bad_lines_do_not_stop_the_server():
    good = json.dumps(request("tools/list", number="last"))
    bad = ["{", "null", "[" * 100_000, "9" * 5_000, '{"a": NaN}', "x" * (mcp_server.MAX_LINE + 10), "", "   "]
    got = replies("\n".join([*bad, good]) + "\n")
    assert [r["error"]["code"] for r in got[:-1]] == [-32700, -32600, -32700, -32700, -32600, -32600] and got[-1]["id"] == "last"


def test_damaged_messages_never_crash_the_server(server):
    """3,000 random changes to good calls: each gets a proper reply."""
    rng = random.Random(11)
    junk = [None, "", "x", -1, 0, 10**30, 1.5, float("nan"), True, [], [None], {}, {"a": 1}, "2026-13-45", "25:99", "\ud800", "\u0000", "0001-01-01"]

    def places(node):
        found = [(node, k) for k in (node if isinstance(node, dict) else range(len(node)))]
        return found + [p for _, k in found if isinstance(node[k], (dict, list)) for p in places(node[k])]

    server._too_many = lambda: False
    answered = refused = 0
    for _ in range(3_000):
        message = json.loads(json.dumps(tool_call(rng.choice(list(SAMPLE)))))
        node, key = rng.choice(places(message["params"].get("arguments") or message))
        node[key] = json.loads(json.dumps(rng.choice(junk)))
        reply = server.handle(message)
        if reply is None:
            continue
        json.dumps(reply)
        assert ("result" in reply) != ("error" in reply)
        text = reply["result"]["content"][0]["text"] if "content" in reply.get("result", {}) else ""
        assert "This check failed" not in text, message
        answered, refused = answered + ('"needs_human"' in text), refused + ("cannot be used" in text)
    assert answered > 100 and refused > 1_000


def test_the_real_program_works_from_any_folder(tmp_path):
    """Started as a client would: only protocol messages on standard output, and it ends when the input closes."""
    lines = [request("server/discover"), request("initialize", {"protocolVersion": "2025-11-25"}, 2, None),
             tool_call("audit_loan"), tool_call("check_deadline")]
    done = subprocess.run([sys.executable, str(config.ROOT / "scripts" / "mcp_server.py")], cwd=tmp_path, timeout=30, capture_output=True,
                          input="".join(json.dumps(x) + "\n" for x in lines).encode())
    got = [json.loads(line) for line in done.stdout.decode("ascii").splitlines()]
    assert done.returncode == 0 and len(got) == 4 and "Sunita" not in done.stderr.decode()
    assert "at least ₹3,993" in got[3]["result"]["content"][0]["text"]

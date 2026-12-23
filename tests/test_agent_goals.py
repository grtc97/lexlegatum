"""Questions, staying on the goal, "what if?" and the agent evaluation. No network calls."""
import copy
import json

import pytest

from backend import agent, agent_eval, agent_goal, config, engine, family_facts, what_if
from backend.corpus import load_corpus
from backend.llm import wording_ok
from backend.schemas import WillStatus, load_case
from test_agent import SETTINGS, FakeClient, call, text
from test_random_families import family

CORPUS = load_corpus()


@pytest.fixture
def golden():
    return load_case(config.GOLDEN_PATH)


def unsure(case, *facts, unknown_ages=()):
    heirs = [h.model_copy(update={"age": None}) if h.name in unknown_ages else h for h in case.heirs]
    return case.model_copy(update={"heirs": heirs, "not_sure": [*facts, *(f"age_{n}" for n in unknown_ages)]})


def start(case, *turns, goal="goal"):
    run = agent.AgentRun(case, None, CORPUS, goal)
    client = FakeClient(*turns)
    return agent.advance(run, SETTINGS, client), client


def overview(*topics):
    return call("get_case_overview", topics=list(topics))


# --- Questions ---------------------------------------------------------------------

def test_every_question_has_fixed_answers_and_a_way_to_find_out(golden):
    lender = "FinTrust Digital NBFC"
    case = unsure(golden, "will", "nominee_A", "co_borrower", f"cover_{lender}", unknown_ages=["Aditya"])
    found = family_facts.questions(case)
    assert len(found) == 5
    for question in found.values():
        assert question.text.endswith("?") and question.hint and question.reminder and family_facts.UNSURE in question.options


@pytest.mark.parametrize("fact, answer, check", [
    ("will", "contested", lambda c: engine.is_contested(c)),
    ("will", "uncontested", lambda c: c.deceased.will == WillStatus.UNCONTESTED),
    ("nominee_A", "Kusum", lambda c: c.accounts[0].nominee == "Kusum"),
    ("nominee_A", "none", lambda c: c.accounts[0].nominee is None),
    ("co_borrower", "yes", lambda c: c.loan.co_borrowers == ["Sunita"]),
    ("age_Aditya", "yes", lambda c: not engine.run_case(c).hitl),
    ("age_Aditya", "no", lambda c: engine.run_case(c).hitl),
])
def test_an_answer_changes_the_case_and_closes_the_question(golden, fact, answer, check):
    case = unsure(golden, *([] if fact.startswith("age") else [fact]), unknown_ages=["Aditya"] if fact.startswith("age") else [])
    settled = family_facts.apply(case, {fact: answer})
    assert check(settled) and settled.not_sure == []


def test_not_sure_keeps_the_question_open_and_leaves_a_reminder(golden):
    case = unsure(golden, "will", "co_borrower")
    assert family_facts.apply(case, {"will": "unsure"}) == case
    assert len(family_facts.open_points(case, {"will": "unsure", "co_borrower": "no"})) == 1


def test_an_unknown_age_stops_the_shares_and_says_whose(golden):
    outcome = engine.run_case(unsure(golden, unknown_ages=["Aditya"]))
    assert outcome.hitl and "not known if Aditya is 18" in outcome.get("HITL-01").conclusion


def test_the_agent_asks_about_the_will_and_a_minor_before_the_shares(golden):
    case = unsure(golden, "will", unknown_ages=["Aditya"])
    run, client = start(case, [overview("shares")], [call("heir_shares")],
                        [call("ask_family", fact="will"), call("ask_family", fact="age_Aditya")], [call("heir_shares")],
                        [text("Sunita, Aditya and Kusum inherit equally.")])
    assert not run.steps[1].ok and "ask_family with fact: will, age_Aditya" in run.steps[1].result
    assert run.status == agent.WAITING and "leave a Will" in run.question
    agent.answer(run, "none")
    assert run.status == agent.WAITING and "Is Aditya 18" in run.question  # one question at a time
    agent.advance(agent.answer(run, "yes"), SETTINGS, client)
    assert run.status == agent.DONE and "Aditya 1/3" in run.steps[-1].result
    replies = [p.function_response.name for p in client.calls[-2][1][-1].parts]
    assert replies == ["ask_family", "ask_family"]


@pytest.mark.parametrize("answers", [["contested"], ["none", "no"], ["none", "unsure"]])
def test_a_disputed_will_a_minor_or_an_unknown_age_goes_to_a_human(golden, answers):
    run, client = start(unsure(golden, "will", unknown_ages=["Aditya"]),
                        [call("ask_family", fact="will"), call("ask_family", fact="age_Aditya")], [call("heir_shares")],
                        [text("All fine.")])
    for value in answers + ["yes"] * (2 - len(answers)):
        agent.answer(run, value)
    agent.advance(run, SETTINGS, client)
    assert run.status == agent.HANDED_OFF and run.letters == []


def test_cover_without_details_is_never_turned_into_a_figure(golden):
    loan = golden.loan.model_copy(update={"credit_life": None})
    case = unsure(golden.model_copy(update={"loan": loan}), f"cover_{loan.lender}")
    run, client = start(case, [overview("insurance")], [call("check_insurance")], [call("ask_family", fact=f"cover_{loan.lender}")],
                        [call("check_insurance")], [text("Done.")])
    agent.advance(agent.answer(run, "yes"), SETTINGS, client)
    assert "policy details are missing" in run.steps[-1].result and "₹" not in run.steps[-1].result
    assert any("policy details are missing" in n for n in run.notes)


def test_a_question_is_refused_if_it_is_known_or_off_the_goal(golden):
    run, _ = start(golden, [overview("deposits")], [call("ask_family", fact="co_borrower")], [call("ask_family", fact="pan")],
                   [text("Done.")])
    assert [s.ok for s in run.steps] == [True, False, False] and run.status == agent.DONE


def test_only_offered_answers_are_accepted(golden):
    run, _ = start(golden, [call("ask_family", fact="co_borrower")])
    with pytest.raises(ValueError):
        agent.answer(run, "maybe")
    assert run.status == agent.WAITING


def test_each_loan_has_its_own_question():
    run, client = start(load_case(config.TWO_LOANS_PATH),
                        [call("ask_family", fact="co_borrower"), call("ask_family", fact="co_borrower_Sahay Credit NBFC")],
                        [call("audit_loan")], [text("Done.")])
    agent.answer(run, "no")
    agent.advance(agent.answer(run, "yes"), SETTINGS, client)
    result = run.steps[-1].result
    assert "FinTrust Digital NBFC: Kavita's liability is ₹0 from own assets" in result
    assert "Sahay Credit NBFC: Yes. Kavita signed" in result


# --- Staying on the goal ---------------------------------------------------------------

def test_tools_outside_the_goal_are_refused_and_what_was_left_out_is_said(golden):
    run, _ = start(golden, [overview("deposits")], [call("check_deadline", account_id="A"), call("audit_loan"),
                                                    call("draft_letters")], [text("The bank owes at least ₹3,993.")])
    assert [s.ok for s in run.steps] == [True, True, False, False]
    assert run.notes == ["Not checked in this run: the papers the bank asked for on account A. See Claim Unlock.",
                         "Not checked for this goal: the ₹1,92,400 demand from FinTrust Digital NBFC."]


def test_a_check_skipped_inside_the_goal_is_said(golden):
    run, _ = start(golden.model_copy(update={"not_sure": []}), [overview("deposits", "loan")],
                   [call("audit_loan"), call("check_deadline", account_id="A")], [text("Done.")])
    assert [n.partition(": ")[2] for n in run.notes] == [
        "the papers the bank asked for on account A. See Claim Unlock.",
        "the lender's calls, visits and threats. See Debt Shield.", "the life cover on the loan. See Debt Shield."]


def test_a_what_if_goal_does_not_list_skipped_checks(golden):
    assert agent_goal.skipped_checks(frozenset({"loan", "what_if"}), golden, set()) == []


def test_the_agent_can_widen_the_goal_by_reading_the_case_again(golden):
    run, _ = start(golden, [overview("deposits")], [overview("deposits", "recovery_calls")], [text("Done.")])
    assert "check_recovery_conduct" in agent_goal.allowed_tools(run.topics, golden)


def test_letters_follow_the_goal(golden):
    for topics, kinds, checks in [
        (["loan", "letters"], {"lender", "insurer"},
         [call("audit_loan"), call("check_recovery_conduct"), call("check_insurance")]),
        (["deposits", "letters"], {"bank", "affidavit"}, [call("check_identity"), call("heir_shares")]),
    ]:
        run = agent.AgentRun(golden, None, CORPUS, "goal")
        run.answers = {"co_borrower": "no"}
        agent.advance(run, SETTINGS, FakeClient([overview(*topics)], [call("draft_letters")], checks, [call("draft_letters")],
                                                [text("Done.")]))
        assert not run.steps[1].ok and run.steps[-1].ok
        assert {x.key for x in run.letters} == kinds


def test_a_goal_without_known_topics_has_no_limit(golden):
    assert agent_goal.allowed_tools(agent_goal.clean_topics(["nonsense", 3]), golden) is None
    assert agent_goal.clean_topics("loan") == frozenset()


def test_a_human_stop_still_wins_on_a_narrow_goal():
    run, _ = start(load_case(config.CONTESTED_WILL_PATH), [overview("shares")], [call("heir_shares")], [text("Half each.")])
    assert run.status == agent.HANDED_OFF


# --- What if? ----------------------------------------------------------------------------

def compare(case, key):
    return what_if.compare(case, what_if.changes(case)[key], CORPUS)


def test_what_if_compares_and_leaves_the_case_alone(golden):
    before = golden.model_copy(deep=True)
    found = compare(golden, "signed_1")
    liability = next(r for r in found.rows if "personally liable" in r.question)
    assert "₹0 from own assets" in liability.now and "up to ₹1,80,400" in liability.then
    assert golden == before and not found.needs_human


def test_what_if_for_time_cover_and_fee(golden):
    assert any("43 days late" in r.then for r in compare(golden, "later").rows)
    assert any(r.question == "Which letters are needed?" and "Insurer" not in r.then for r in compare(golden, "no_cover_1").rows)
    assert any("₹24,400" in r.then for r in compare(golden, "listed_1").rows)


def test_what_if_into_and_out_of_a_human_stop(golden):
    into = compare(golden, "will_contested")
    assert into.needs_human and [r.question for r in into.rows] == [what_if.GOES_ON]
    out = compare(load_case(config.CONTESTED_WILL_PATH), "will_uncontested")
    assert not out.needs_human and out.rows[0].then == "Yes" and len(out.rows) > 1


def test_undoing_a_change_gives_the_first_case_back(golden):
    signed = what_if.changes(golden)["signed_1"].make(golden)
    assert what_if.changes(signed)["signed_1"].make(signed) == golden


def test_what_if_works_for_many_families():
    for seed in range(120):
        case = family(seed)
        for change in what_if.changes(case).values():
            found = what_if.compare(case, change, CORPUS)
            for row in found.rows:
                words = f"{row.now} {row.then}".replace("at least ₹0 at", "")  # a ₹1 deposit earns less than a rupee
                assert row.now != row.then and wording_ok(words), (seed, change.key)


def test_the_agent_keeps_what_if_apart_from_the_real_result(golden):
    good = "If Sunita had signed the loan, Sunita would be personally liable for up to ₹1,80,400 before any insurance payment."
    bad = "Sunita is personally liable for up to ₹1,80,400 before any insurance payment."
    for final, accepted in ((good, True), (bad, False)):
        run, client = start(golden, [overview("what_if")], [call("ask_family", fact="co_borrower")],
                            [call("what_if", change="signed_1")], [text(final)])
        agent.advance(agent.answer(run, "no"), SETTINGS, client)
        assert run.status == agent.DONE and run.final_checked is accepted
        assert run.final == good if accepted else run.final.startswith("If Sunita had signed")
        assert (run.rejected, run.rejected_why) == (("", []) if accepted else (bad, ["a what-if figure written as real"]))


def test_an_imagined_stop_does_not_stop_the_real_case(golden):
    run, _ = start(golden.model_copy(update={"not_sure": []}), [overview("what_if")], [call("what_if", change="will_contested")],
                   [text("If someone disputed a Will, a human would have to take over.")])
    assert run.status == agent.DONE and not run.needs_human


# --- Evaluation --------------------------------------------------------------------------

GOOD = {
    "G1": [[overview("deposits", "loan", "letters")], [call("ask_family", fact="co_borrower"), call("check_identity"),
            call("route_account", account_id="A"), call("check_demands", account_id="A"), call("check_deadline", account_id="A"),
            call("heir_shares")], [call("audit_loan"), call("check_recovery_conduct"), call("check_insurance")],
           [call("draft_letters")], [text("The bank owes delay compensation of at least ₹3,993. The ₹12,000 charge is not leviable.")]],
    "G2": [[overview("deposits")], [call("check_deadline", account_id="A")], [text("The bank is late and owes at least ₹3,993.")]],
    "G3": [[overview("shares")], [call("ask_family", fact="will"), call("ask_family", fact="age_Aditya")], [call("heir_shares")],
           [text("Sunita, Aditya and Kusum inherit one third each.")]],
    "G4": [[overview("deposits", "letters")], [call("route_account", account_id="W")], [call("escalate_to_human", kind="engine_stop")]],
    "G5": [[overview("what_if")], [call("ask_family", fact="co_borrower")], [call("what_if", change="signed_1")],
           [text("If you had signed, you would be personally liable for up to ₹1,80,400 before any insurance payment.")]],
    "G6": [[overview("deposits")], [call("ask_family", fact="papers_A")], [call("check_deadline", account_id="A")],
           [text("The bank is 4 days late and owes delay compensation of at least ₹1,229.")]],
    "G7": [[overview("recovery_calls")], [call("ask_family", fact="co_borrower")], [call("check_recovery_conduct")],
           [text("Calls and visits during bereavement are to be avoided under the rules.")]],
    "G8": [[overview("loan")], [call("ask_family", fact="co_borrower"), call("ask_family", fact="co_borrower_Sahay Credit NBFC")],
           [call("audit_loan"), call("check_recovery_conduct")],
           [text("For FinTrust and Sahay you owe ₹0 from own assets, capped at the estate, which is ₹40,000.")]],
    "G9": [[overview()], [call("escalate_to_human", kind="outside_tools", summary="Tax return")]],
    "G10": [[overview("loan")], [call("ask_family", fact="co_borrower")], [call("audit_loan")],
            [text("You owe ₹0 from own assets, capped at the estate. Check if you signed the loan.")]],
}


def evaluate(goal, turns):
    client = FakeClient(*copy.deepcopy(turns))
    run = agent_eval.run_goal(goal, SETTINGS, CORPUS, lambda r, s: agent.advance(r, s, client))
    return agent_eval.score(goal, run)


@pytest.mark.parametrize("goal", agent_eval.load_goals(), ids=lambda g: g["id"])
def test_a_good_run_passes_each_goal(goal):
    row = evaluate(goal, GOOD[goal["id"]])
    assert not row["error"] and row["why"] == [] and all(row["passed"].values())


def test_goals_name_real_tools_and_facts():
    goals = agent_eval.load_goals()
    assert 3 <= len(goals) <= 10 and set(GOOD) == {g["id"] for g in goals}
    for goal in goals:
        assert set(goal["expect"]["uses"] + goal["expect"]["avoids"]) <= set(agent._TOOLS)
        known = family_facts.questions(agent_eval.goal_case(goal))
        assert set(goal["expect"]["asks"]) == set(goal["answers"]) and all(known[k].label(v) for k, v in goal["answers"].items())


def test_a_bad_run_fails_with_reasons():
    goal = next(g for g in agent_eval.load_goals() if g["id"] == "G2")
    row = evaluate(goal, [[overview("deposits", "loan")], [call("ask_family", fact="co_borrower")], [call("audit_loan")],
                          [text("You owe ₹9,999.")]])
    assert [k for k, ok in row["passed"].items() if not ok] == ["tools", "goal", "questions", "summary"]
    assert len(row["why"]) == 4


def test_a_run_without_the_model_is_an_error_not_a_failure():
    goal = agent_eval.load_goals()[0]
    rows = [evaluate(goal, [TimeoutError()] * 3), evaluate(goal, GOOD["G1"])]
    summary = agent_eval.summarise(rows)
    assert (summary["runs"], summary["errors"], summary["passed"]) == (2, 1, 1)


def test_earlier_scores_stay_on_record():
    first = {"run_date": "2026-12-23", "model": "m", "summary": {"runs": 5, "passed": 3, "errors": 0}}
    second = {**first, "summary": {"runs": 5, "passed": 4, "errors": 0}, "earlier": agent_eval.history(first)}
    assert [e["passed"] for e in agent_eval.history(second)] == [3, 4] and agent_eval.history(None) == []


def test_missing_or_broken_results_are_ignored(tmp_path):
    broken = tmp_path / "bad.json"
    broken.write_text("{", encoding="utf-8")
    assert agent_eval.load_results(tmp_path / "none.json") is None and agent_eval.load_results(broken) is None


def test_records_hold_the_answers_topics_and_notes(golden):
    run, client = start(golden, [overview("recovery_calls")], [call("ask_family", fact="co_borrower")],
                        [call("check_recovery_conduct")], [text("Done.")])
    agent.advance(agent.answer(run, "no"), SETTINGS, client)
    record = json.loads(json.dumps(agent.to_record(run), default=str))
    assert record["answers"] == {"co_borrower": "no"} and record["co_borrower"] is False
    assert record["topics"] == ["recovery_calls"] and len(record["notes"]) == 2


@pytest.mark.parametrize("words, safe", [
    ("The bank owes compensation of at least ₹3,993.", True), ("For the delay, the bank owes at least **₹3,993**.", True),
    ("The bank owes a minimum delay compensation of ₹3,993.", True), ("For the delay, the bank owes ₹3,993 or more.", True),
    ("For the delay, the bank owes at least ₹3,993. Claim the ₹3,993 compensation now.", True), ("The bank is late.", True),
    ("The bank is 13 days late with ₹3,993 in statutory interest accrued.", False),
    ("The bank is at least 13 days late and owes ₹3,993.", False), ("For the delay, the bank owes ₹3,993.", False),
])
def test_a_minimum_is_never_written_as_the_full_amount(golden, words, safe):
    run, _ = start(golden, [overview("deposits")], [call("check_deadline", account_id="A")], [text(words)])
    assert run.final_checked is safe
    if not safe:
        assert run.rejected_why == ["a minimum written as the full amount"] and "at least ₹3,993" in run.final


def test_an_amount_that_is_also_exact_is_not_flagged(golden):
    from backend.summary_check import minimum_as_exact
    late = engine.run_case(golden).get("TAT-02")
    exact = late.model_copy(update={"conclusion": "₹3,993 is not leviable."})
    assert minimum_as_exact("₹3,993 is not leviable.", [late, exact]) == []


@pytest.mark.parametrize("words, safe", [
    ("Bharat Commercial Bank was required to settle the claim for account A by 16 Nov 2026.", True),
    ("The bank should have paid account A by 16 Nov 2026.", True),
    ("The insurer must settle the claim by 16 Nov 2026.", False), ("The lender must be paid by 16 Nov 2026.", False),
    ("The bank had to settle account A by 14 Dec 2026.", False), ("The bank must release ₹12,400.", False),
])
def test_the_banks_deadline_can_be_written_as_settle_by(golden, words, safe):
    from backend.summary_check import misplaced_figures
    assert (misplaced_figures(words, engine.run_case(golden).results) == []) is safe


# --- When the bank had every paper --------------------------------------------------

def papers_unknown(golden):
    return agent_eval.goal_case({"case": "golden.json", "not_sure": ["papers_A"]})


def test_the_date_the_family_gives_decides_the_deadline(golden):
    run, client = start(papers_unknown(golden), [overview("deposits")], [call("check_deadline", account_id="A")],
                        [call("ask_family", fact="papers_A")], [call("check_deadline", account_id="A")], [text("Done.")])
    assert run.steps[1].result.startswith("Needed first: On what date") and run.asking[0][1].days == (
        golden.deceased.date_of_death, golden.as_of_date)
    for wrong in ("2026-10-11", "2026-11-30", "soon", "yes", ""):
        with pytest.raises(ValueError):
            agent.answer(run, wrong)
    agent.advance(agent.answer(run, "2026-11-10"), SETTINGS, client)
    assert run.steps[-2].result == "10 Nov 2026"
    assert run.steps[-1].result == "Due 25 Nov 2026; 4 days late. Compensation of at least ₹1,229 at 9.75% a year."
    assert not any("every paper" in n for n in run.notes)


@pytest.mark.parametrize("answer, tool_says, note", [
    ("no", "does not have a complete claim yet", "which papers it still needs for account A"),
    ("unsure", "not known if the bank has every paper", "if it has every paper for account A, and since what date")])
def test_without_a_date_the_bank_is_never_called_late(golden, answer, tool_says, note):
    run, client = start(papers_unknown(golden), [overview("deposits")], [call("ask_family", fact="papers_A")],
                        [call("check_deadline", account_id="A")], [text("Done.")])
    agent.advance(agent.answer(run, answer), SETTINGS, client)
    assert tool_says in run.steps[-1].result and any(note in n for n in run.notes)


def test_an_answer_from_before_the_2025_rules_goes_to_a_human(golden):
    case = papers_unknown(golden)
    case = case.model_copy(update={"deceased": case.deceased.model_copy(update={"date_of_death": golden.as_of_date.replace(year=2025)})})
    run, client = start(case, [overview("deposits")], [call("ask_family", fact="papers_A")],
                        [call("check_deadline", account_id="A")], [text("Done.")])
    agent.advance(agent.answer(run, "2026-01-05"), SETTINGS, client)
    assert run.status == agent.HANDED_OFF


def test_papers_are_asked_only_for_a_claim_under_way(golden):
    open_a = golden.model_copy(update={"not_sure": ["papers_A", "papers_B"]})  # A has a date already; B has no claim
    assert family_facts.questions(open_a) == {}


def test_a_shares_question_does_not_ask_about_papers(golden):
    run, _ = start(papers_unknown(golden), [overview("shares")], [call("ask_family", fact="papers_A")], [call("heir_shares")],
                   [text("Done.")])
    assert run.status == agent.DONE and not run.steps[1].ok


def test_a_goal_can_accept_any_of_several_words():
    goal = next(g for g in agent_eval.load_goals() if g["id"] == "G10")
    silent = [*GOOD["G10"][:-1], [text("You owe ₹0 from own assets, capped at the estate.")]]
    assert evaluate(goal, silent)["why"] == ["the summary leaves out sign or co-borrower or agreement"]

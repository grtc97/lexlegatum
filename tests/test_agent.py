"""Case Agent: tool loop, pause for the family, guardrails and recorded runs. No network calls."""
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from google.genai import types

from backend import agent, config, ds
from backend.corpus import load_corpus
from backend.schemas import WillStatus, load_case

RATE = Decimal("5.75")
SETTINGS = config.Settings(gemini_api_key="x", live_ai_enabled=True, gemini_model="m1", gemini_fallback_model="m2")


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(id=f"id-{name}", name=name, args={"reason": "r", **args}))


def text(value):
    return types.Part(text=value)


class FakeClient:
    """Replays scripted model turns; each turn is a list of parts or an exception."""

    def __init__(self, *turns):
        self.turns, self.calls, self.models = list(turns), [], self

    def generate_content(self, model, contents, config):
        self.calls.append((model, list(contents)))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return SimpleNamespace(candidates=[SimpleNamespace(content=types.Content(role="model", parts=turn))])


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture
def run(corpus):
    return agent.AgentRun(load_case(config.GOLDEN_PATH), RATE, corpus)


@pytest.fixture
def contested(corpus):
    return agent.AgentRun(load_case(config.CONTESTED_WILL_PATH), RATE, corpus)


def tools(run):
    return [s.tool for s in run.steps]


def test_model_chooses_the_tools_and_sees_each_result(run):
    client = FakeClient([call("get_case_overview")], [call("check_deadline", account_id="A")],
                        [text("The bank owes compensation of at least ₹3,993.")])
    agent.advance(run, SETTINGS, client)
    assert run.status == agent.DONE and run.final_checked
    assert tools(run) == ["get_case_overview", "check_deadline"]
    last = client.calls[-1][1][-1].parts[0].function_response.response
    assert "₹3,993" in json.dumps(last, ensure_ascii=False)


def test_agent_pauses_for_the_family_and_the_answer_changes_the_result(corpus):
    for signed, expected in (("no", "₹0 from own assets"), ("yes", "personally liable")):
        run = agent.AgentRun(load_case(config.GOLDEN_PATH), RATE, corpus)
        client = FakeClient([call("ask_family", fact="co_borrower")],
                            [call("audit_loan")], [text("Done.")])
        agent.advance(run, SETTINGS, client)
        assert run.status == agent.WAITING and "Did Sunita sign" in run.question
        agent.advance(agent.answer(run, signed), SETTINGS, client)
        assert run.status == agent.DONE and expected in run.steps[-1].result


def test_other_calls_in_the_asking_turn_are_answered_too(run):
    client = FakeClient([call("heir_shares"), call("ask_family", fact="co_borrower")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    agent.advance(agent.answer(run, "no"), SETTINGS, client)
    replies = [p.function_response.name for p in client.calls[-1][1][-1].parts]
    assert replies == ["heir_shares", "ask_family"]


@pytest.mark.parametrize("tool", ["audit_loan", "check_recovery_conduct"])
def test_loan_tools_need_the_family_fact_first(run, tool):
    agent.advance(run, SETTINGS, FakeClient([call(tool)], [text("Done.")]))
    assert not run.steps[0].ok and "ask_family" in run.steps[0].result


def test_co_borrower_changes_the_breaches(run):
    run.answers = {"co_borrower": "yes"}
    agent.advance(run, SETTINGS, FakeClient([call("check_recovery_conduct")], [text("Done.")]))
    assert "3 recovery-conduct breaches" in run.steps[0].result


def test_agent_reports_contact_during_bereavement(run):
    from datetime import date, time

    event = run.case.loan.recovery_events[0].model_copy(update={"on": date(2027, 1, 10), "at": time(12, 0)})
    loan = run.case.loan.model_copy(update={"recovery_events": [event]})
    deceased = run.case.deceased.model_copy(update={"date_of_death": date(2027, 1, 5)})
    run.case, run.answers = run.case.model_copy(update={"loan": loan, "deceased": deceased}), {"co_borrower": "no"}
    agent.advance(run, SETTINGS, FakeClient([call("check_recovery_conduct")], [text("Done.")]))
    assert run.steps[0].ok and "time of bereavement" in run.steps[0].result
    assert run.steps[0].citation_ids == ["RBI-REC27"]


def test_letters_need_their_checks_then_work(run):
    run.answers = {"co_borrower": "no"}
    client = FakeClient([call("draft_letters")], [call("check_identity"), call("heir_shares"), call("audit_loan")],
                        [call("draft_letters")], [call("check_recovery_conduct"), call("check_insurance")], [call("draft_letters")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert not run.steps[0].ok and "check_identity" in run.steps[0].result
    assert run.steps[4].result == "Run these checks first: check_insurance, check_recovery_conduct"
    assert run.steps[-1].ok and len(run.letters) == 4


def test_contested_case_stops_everything(contested):
    client = FakeClient([call("route_account", account_id="W"), call("heir_shares")],
                        [call("draft_letters")], [call("escalate_to_human", kind="engine_stop", summary="s")])
    agent.advance(contested, SETTINGS, client)
    assert contested.status == agent.HANDED_OFF
    assert tools(contested) == ["route_account", "draft_letters", "escalate_to_human"]
    assert not contested.steps[1].ok and contested.letters == []
    assert "Pune District Legal Services Authority" in contested.final


def test_model_cannot_ignore_the_stop(contested):
    client = FakeClient([call("route_account", account_id="W")], [text("All fine, letters are ready.")])
    agent.advance(contested, SETTINGS, client)
    assert contested.status == agent.HANDED_OFF and "letters are ready" not in contested.final


def test_impersonation_stops_the_agent(run):
    account = run.case.accounts[0].model_copy(update={"pan_on_record": "ZZZPZ9999Z"})
    run.case = run.case.model_copy(update={"accounts": [account]})
    agent.advance(run, SETTINGS, FakeClient([call("check_identity")], [text("Done.")]))
    assert ds.IMPERSONATION in run.steps[0].result and run.status == agent.HANDED_OFF


def test_unclear_name_stops_the_agent(run):
    account = run.case.accounts[0].model_copy(update={"name_on_record": "SURESH K. DESHMUKH"})
    run.case = run.case.model_copy(update={"accounts": [account]})
    agent.advance(run, SETTINGS, FakeClient([call("check_identity")], [text("Done.")]))
    assert run.status == agent.HANDED_OFF and run.letters == []


def test_escalation_needs_a_reason(run):
    client = FakeClient([call("escalate_to_human", kind="engine_stop", summary="s")], [text("Done.")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert not run.steps[0].ok and run.status == agent.DONE


def test_out_of_scope_goal_is_handed_over(run):
    agent.advance(run, SETTINGS, FakeClient([call("escalate_to_human", kind="outside_tools", summary="s")]))
    assert run.status == agent.HANDED_OFF


@pytest.mark.parametrize("bad", [
    "The bank owes ₹9,999.", "The fee is void.", "The calls during bereavement violated the rules.", "See RBI-FAKE99.",
    "The family must prove there was no fraud.",
])
def test_unsafe_final_text_is_replaced(run, bad):
    agent.advance(run, SETTINGS, FakeClient([call("check_deadline", account_id="A")], [text(bad)]))
    assert run.status == agent.DONE and not run.final_checked
    assert "₹3,993" in run.final and bad not in run.final


def test_ordinary_words_do_not_trip_the_final_check(run):
    summary = "Please avoid calls. This will improve the claim once approved."
    agent.advance(run, SETTINGS, FakeClient([call("get_case_overview")], [text(summary)]))
    assert run.final_checked and run.final == summary


def test_unknown_tool_account_and_citation_are_refused(run):
    client = FakeClient([call("delete_everything"), call("route_account", account_id="Z"),
                         call("lookup_law", citation_id="RBI-FAKE99")], [text("Done.")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert [s.ok for s in run.steps] == [False, False, False] and run.status == agent.DONE


def test_agent_must_use_tools_before_answering(run):
    client = FakeClient([text("You owe nothing.")], [call("get_case_overview")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert run.status == agent.DONE and tools(run) == ["get_case_overview"]


def test_step_limit_ends_the_run(run):
    agent.advance(run, SETTINGS, FakeClient(*[[call("get_case_overview")] for _ in range(agent.MAX_TURNS + 1)]))
    assert run.status == agent.DONE and run.turns == agent.MAX_TURNS and not run.final_checked


def test_model_failure_tries_the_fallback_then_fails_cleanly(run, corpus):
    ok = FakeClient(TimeoutError(), TimeoutError(), [call("get_case_overview")], [text("Done.")])
    agent.advance(run, SETTINGS, ok)
    assert [m for m, _ in ok.calls][:3] == ["m1", "m1", "m2"] and run.status == agent.DONE
    dead = agent.AgentRun(load_case(config.GOLDEN_PATH), RATE, corpus)
    agent.advance(dead, SETTINGS, FakeClient(*[TimeoutError()] * 3))
    assert dead.status == agent.FAILED


def test_missing_model_goes_straight_to_the_fallback(run):
    gone = RuntimeError("gone")
    gone.code = 404
    client = FakeClient(gone, [call("get_case_overview")], gone, [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert [m for m, _ in client.calls] == ["m1", "m2", "m1", "m2"] and run.status == agent.DONE


def test_uncontested_will_completes_and_drafts_without_shares(run):
    deceased = run.case.deceased.model_copy(update={"will": WillStatus.UNCONTESTED})
    run.case, run.answers = run.case.model_copy(update={"deceased": deceased}), {"co_borrower": "no"}
    client = FakeClient([call("check_identity"), call("route_account", account_id="A"), call("audit_loan"),
                         call("check_recovery_conduct"), call("check_insurance")],
                        [call("draft_letters")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert run.status == agent.DONE and "heir_shares" not in tools(run)
    assert run.steps[-1].ok and run.letters


def test_shares_tool_does_not_stop_an_uncontested_will(run):
    deceased = run.case.deceased.model_copy(update={"will": WillStatus.UNCONTESTED})
    run.case = run.case.model_copy(update={"deceased": deceased})
    agent.advance(run, SETTINGS, FakeClient([call("heir_shares")], [text("Done.")]))
    assert run.status == agent.DONE and run.steps[0].ok and "governed by the uncontested Will" in run.steps[0].result


def test_on_step_numbers_repeated_steps_correctly(run):
    seen = []
    client = FakeClient([call("check_identity")], [call("check_identity"), call("check_identity")], [text("Done.")])
    agent.advance(run, SETTINGS, client, on_step=lambda number, step: seen.append((number, step.tool)))
    assert [n for n, _ in seen] == [1, 2, 3]


def test_no_key_fails_cleanly(run):
    assert agent.advance(run, config.Settings()).status == agent.FAILED


def test_agent_never_sees_rule_ids(run):
    run.answers = {"co_borrower": "no"}
    client = FakeClient([call("audit_loan"), call("check_insurance")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert "LOAN-0" not in " ".join(run.observations) and "INS-01" not in " ".join(run.observations)


def test_recorded_runs_cover_the_demo():
    runs = agent.load_recorded()
    assert {(r["case_id"], r["co_borrower"]) for r in runs} == {
        ("golden-deshmukh", False), ("golden-deshmukh", True), ("edge-contested-will", None),
        ("bereavement-2027", False), ("bereavement-2027", True)}
    assert all(r["final_checked"] for r in runs)
    assert next(r for r in runs if r["case_id"] == "edge-contested-will")["status"] == agent.HANDED_OFF


@pytest.mark.parametrize("case_id", ["golden-deshmukh", "bereavement-2027"])
def test_recorded_branches_match_until_the_answer(case_id):
    golden = {r["co_borrower"]: r for r in agent.load_recorded() if r["case_id"] == case_id}
    before = {}
    for signed, record in golden.items():
        index = next(i for i, s in enumerate(record["steps"]) if s["tool"] == "family_answer")
        before[signed] = record["steps"][:index]
    assert golden[False]["question"] == golden[True]["question"]
    assert before[False] == before[True]


def test_broken_recording_is_ignored(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    assert agent.load_recorded(bad) == [] and agent.load_recorded(tmp_path / "none.json") == []


def test_steps_read_as_plain_text(run):
    run.answers = {"co_borrower": "no"}
    client = FakeClient([call("get_case_overview"), call("check_identity"), call("heir_shares"), call("audit_loan")],
                        [call("check_recovery_conduct"), call("check_insurance")], [call("check_readiness"), call("draft_letters")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    recorded = [s["result"] for r in agent.load_recorded() for s in r["steps"]]
    for shown in [s.result for s in run.steps] + recorded:
        assert not any(mark in shown for mark in "[]{}"), shown


def test_agent_covers_every_loan_and_names_the_lender():
    run = agent.AgentRun(load_case(config.TWO_LOANS_PATH), RATE, load_corpus(), "goal")
    run.answers = {"co_borrower": "no"}
    findings = [f["conclusion"] for f in agent._audit_loan(run, {})["findings"]]
    assert any(f.startswith("FinTrust Digital NBFC: ") for f in findings)
    assert any(f.startswith("Sahay Credit NBFC: ") for f in findings)
    assert "Sahay Credit NBFC" in agent._overview(run, {})["loan"]


def test_handoff_in_a_dispute_still_mentions_the_calls():
    case = load_case(config.GOLDEN_PATH).model_copy(update={"dispute_among_heirs": True})
    run = agent.AgentRun(case, RATE, load_corpus(), "goal")
    run.needs_human = "Heirs are in dispute."
    agent._hand_off(run, {"kind": "engine_stop"})
    assert run.status == agent.HANDED_OFF and "recovery calls do not have to wait" in run.final and run.letters == []


def test_a_run_records_calls_tokens_time_and_failures(run):
    client = FakeClient(TimeoutError(), [call("get_case_overview")], [text("Done.")])
    replay = client.generate_content

    def with_usage(**kwargs):
        reply = replay(**kwargs)
        reply.usage_metadata = SimpleNamespace(prompt_token_count=1000, candidates_token_count=100)
        return reply

    client.generate_content = with_usage
    agent.advance(run, agent.Settings(gemini_api_key="x", live_ai_enabled=True, gemini_model="gemini-3.8-flash", gemini_fallback_model="m2"), client)
    saved = agent.to_record(run)["usage"]
    assert (saved["model_calls"], saved["failed_calls"], saved["input_tokens"], saved["output_tokens"]) == (2, 1, 2000, 200)
    assert saved["cost_usd"] > 0 and run.usage.seconds > 0

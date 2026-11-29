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
SETTINGS = config.Settings(gemini_api_key="x", gemini_model="m1", gemini_fallback_model="m2")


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
    for signed, expected in ((False, "₹0 from own assets"), (True, "personally liable")):
        run = agent.AgentRun(load_case(config.GOLDEN_PATH), RATE, corpus)
        client = FakeClient([call("ask_family", fact="co_borrower", question="Did she sign?")],
                            [call("audit_loan")], [text("Done.")])
        agent.advance(run, SETTINGS, client)
        assert run.status == agent.WAITING and run.question == "Did she sign?"
        agent.advance(agent.answer(run, signed), SETTINGS, client)
        assert run.status == agent.DONE and expected in run.steps[-1].result


def test_other_calls_in_the_asking_turn_are_answered_too(run):
    client = FakeClient([call("heir_shares"), call("ask_family", fact="co_borrower", question="q")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    agent.advance(agent.answer(run, False), SETTINGS, client)
    replies = [p.function_response.name for p in client.calls[-1][1][-1].parts]
    assert replies == ["heir_shares", "ask_family"]


@pytest.mark.parametrize("tool", ["audit_loan", "check_recovery_conduct"])
def test_loan_tools_need_the_family_fact_first(run, tool):
    agent.advance(run, SETTINGS, FakeClient([call(tool)], [text("Done.")]))
    assert not run.steps[0].ok and "ask_family" in run.steps[0].result


def test_co_borrower_changes_the_breaches(run):
    run.co_borrower = True
    agent.advance(run, SETTINGS, FakeClient([call("check_recovery_conduct")], [text("Done.")]))
    assert "3 recovery-conduct breaches" in run.steps[0].result


def test_letters_need_their_checks_then_work(run):
    run.co_borrower = False
    client = FakeClient([call("draft_letters")], [call("check_identity"), call("heir_shares"), call("audit_loan")],
                        [call("draft_letters")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert not run.steps[0].ok and "check_identity" in run.steps[0].result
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


def test_escalation_needs_a_reason(run):
    client = FakeClient([call("escalate_to_human", kind="engine_stop", summary="s")], [text("Done.")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert not run.steps[0].ok and run.status == agent.DONE


def test_out_of_scope_goal_is_handed_over(run):
    agent.advance(run, SETTINGS, FakeClient([call("escalate_to_human", kind="outside_tools", summary="s")]))
    assert run.status == agent.HANDED_OFF


@pytest.mark.parametrize("bad", [
    "The bank owes ₹9,999.", "The fee is void.", "See RBI-FAKE99.", "The family must prove there was no fraud.",
])
def test_unsafe_final_text_is_replaced(run, bad):
    agent.advance(run, SETTINGS, FakeClient([call("check_deadline", account_id="A")], [text(bad)]))
    assert run.status == agent.DONE and not run.final_checked
    assert "₹3,993" in run.final and bad not in run.final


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
    run.case, run.co_borrower = run.case.model_copy(update={"deceased": deceased}), False
    client = FakeClient([call("check_identity"), call("route_account", account_id="A"), call("audit_loan")],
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
    run.co_borrower = False
    client = FakeClient([call("audit_loan"), call("check_insurance")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    assert "LOAN-0" not in " ".join(run.observations) and "INS-01" not in " ".join(run.observations)


def test_recorded_runs_cover_the_demo():
    runs = agent.load_recorded()
    assert {(r["case_id"], r["co_borrower"]) for r in runs} == {
        ("golden-deshmukh", False), ("golden-deshmukh", True), ("edge-contested-will", None)}
    assert all(r["final_checked"] for r in runs)
    assert next(r for r in runs if r["case_id"] == "edge-contested-will")["status"] == agent.HANDED_OFF


def test_recorded_branches_match_until_the_answer():
    golden = {r["co_borrower"]: r for r in agent.load_recorded() if r["case_id"] == "golden-deshmukh"}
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
    run.co_borrower = False
    client = FakeClient([call("get_case_overview"), call("check_identity"), call("heir_shares"), call("audit_loan")],
                        [call("check_readiness"), call("draft_letters")], [text("Done.")])
    agent.advance(run, SETTINGS, client)
    recorded = [s["result"] for r in agent.load_recorded() for s in r["steps"]]
    for shown in [s.result for s in run.steps] + recorded:
        assert not any(mark in shown for mark in "[]{}"), shown

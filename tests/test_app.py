"""Smoke tests: the app draws and its key interactions change the result."""
import json
import pytest
from streamlit.testing.v1 import AppTest

from backend import config


@pytest.fixture
def app(live_ai):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_golden_numbers_on_screen(app):
    assert metric(app, "Demanded by the lender") == "₹1,92,400"
    assert metric(app, "Sunita's liability") == "₹0 from own assets"
    assert metric(app, "Bank owes for delay") == "At least ₹3,993"
    assert metric(app, "Claimable deposits") == "₹14,50,000"
    assert metric(app, "Name score") == "90"


def test_co_borrower_toggle_changes_liability(app):
    app.toggle(key="co_borrower").set_value(True).run()
    assert not app.exception
    assert metric(app, "Sunita's liability") == "Up to ₹1,80,400"
    app.toggle(key="co_borrower").set_value(False).run()
    assert metric(app, "Sunita's liability") == "₹0 from own assets"


def test_contested_will_stops_and_returns(app):
    app.button(key="contested_btn").click().run()
    assert not app.exception
    assert any("needs a human" in e.value for e in app.error)
    assert not app.tabs
    app.button(key="contested_btn").click().run()
    assert len(app.tabs) == 7


def shown(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.success, *at.warning, *at.error])


def test_contested_button_works_from_pi_view(app):
    app.radio(key="view").set_value("Institution (Pi)").run()
    app.button(key="contested_btn").click().run()
    assert not app.exception
    assert app.radio(key="view").value == "Family"
    assert any("needs a human" in e.value for e in app.error)


def test_insurer_rules_render(app):
    text = shown(app)
    assert "When must the insurer settle?" in text and "14 Dec 2026" in text
    assert "How is an insurer grievance escalated?" in text and "Bima Bharosa" in text


def test_plain_summary_is_shown_and_labelled(app):
    text = shown(app)
    assert "our summary" in text
    assert "**RBI-KFS:** Charges not in the KFS" in text


def test_co_borrower_caption_matches_kpi(app):
    assert "As co-borrower" not in shown(app)
    app.toggle(key="co_borrower").set_value(True).run()
    assert "up to ₹1,80,400 until Suraksha Life settles the ₹1,68,000 credit-life claim." in shown(app)


def test_case_without_loan_or_accounts_draws(tmp_path, monkeypatch):
    import json

    data = json.loads(config.GOLDEN_PATH.read_text(encoding="utf-8"))
    data.update(loan=None, accounts=[])
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(config, "GOLDEN_PATH", partial)
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("No loan demand" in i.value for i in at.info)


def test_pi_table_has_no_raw_none(app):
    app.radio(key="view").set_value("Institution (Pi)").run()
    table = app.dataframe[0].value
    locker = table[table["Type"] == "locker"].iloc[0]
    assert locker["Amount"] == "—"
    assert "None" not in table.astype(str).to_string()
    assert "29 Dec 2026" in set(table["Ombudsman from"])


def test_pi_view(app):
    app.radio(key="view").set_value("Institution (Pi)").run()
    assert not app.exception
    assert metric(app, "Compensation exposure") == "₹1,51,704"


def test_saved_explanation_and_letters_show_without_live_calls(app, monkeypatch):
    from backend import llm

    def no_network(*args, **kwargs):
        raise AssertionError("live call made")

    monkeypatch.setattr(llm, "generate", no_network)
    app.toggle(key="demo_mode").set_value(True).run()
    assert not app.exception
    assert "हिन्दी" in shown(app) and "Saved Gemini explanation" in shown(app)
    letters = " ".join(t.value for t in app.text)
    assert "Objection & Grievance by Legal Heir" in letters and "GCPP-992104" in letters
    app.toggle(key="co_borrower").set_value(True).run()
    assert "₹0" not in " ".join(t.value for t in app.text)


def test_recorded_agent_replays_pauses_and_updates_the_app(app):
    app.toggle(key="demo_mode").set_value(True).run()
    app.button(key="agent_play").click().run()
    assert not app.exception
    assert any("The agent asks" in i.value for i in app.info)
    before = [m.value for m in app.markdown if m.value.startswith("**1. ")]
    app.button(key="agent_yes").click().run()
    assert [m.value for m in app.markdown if m.value.startswith("**1. ")] == before
    assert not app.exception
    assert metric(app, "Sunita's liability") == "Up to ₹1,80,400"
    assert any("₹1,80,400" in s.value for s in app.success)
    app.button(key="agent_reset").click().run()
    assert app.button(key="agent_play")


def test_recorded_agent_hands_over_contested_will(app):
    app.toggle(key="demo_mode").set_value(True).run()
    app.button(key="contested_btn").click().run()
    app.button(key="agent_play").click().run()
    assert not app.exception
    assert any("handed over to a human" in w.value for w in app.warning)


def test_live_agent_runs_in_the_app(app, monkeypatch):
    from backend import agent

    def fake(run, settings, client=None, on_step=None):
        if not run.answers:
            agent._handle_calls(run, [agent.types.FunctionCall(id="1", name="ask_family", args={"fact": "co_borrower"})])
        else:
            run.status, run.final, run.final_checked = agent.DONE, "Finished.", True
        return run

    monkeypatch.setattr(agent, "advance", fake)
    app.toggle(key="demo_mode").set_value(False).run()
    app.button(key="agent_start").click().run()
    assert any("Did Sunita sign the FinTrust Digital NBFC loan" in i.value for i in app.info)
    app.button(key="agent_no").click().run()
    assert not app.exception
    assert any(s.value == "Finished." for s in app.success)


def test_lexeval_tab_without_live_calls(app, monkeypatch):
    from backend import llm

    def no_network(*args, **kwargs):
        raise AssertionError("live call made")

    monkeypatch.setattr(llm, "generate", no_network)
    app.run()
    assert not app.exception
    assert [t.label for t in app.tabs] == [
        "Case Agent", "Debt Shield", "Claim Unlock", "Family Money", "Action Pack", "Family Tools",
        "LexEval-20 Proof"]
    assert metric(app, "Questions") == "20"
    assert "/20 correct" in metric(app, "LexLegatum")
    assert "AI-graded, not yet human-checked" in shown(app)


def test_lexeval_tab_without_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LEXEVAL_RESULTS_PATH", tmp_path / "none.json")
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("not yet generated" in i.value for i in at.info)


def test_bereavement_case_opens_shows_the_rule_and_returns(app):
    app.toggle(key="co_borrower").set_value(True).run()
    app.button(key="bereavement_btn").click().run()
    assert not app.exception
    text = shown(app)
    assert "set in January 2027" in text and "Should recovery staff contact the family during bereavement?" in text
    assert "Contacted during the family's bereavement: 09 Jan 2027 and 12 Jan 2027" in text
    assert metric(app, "Meena's liability") == "₹0 from own assets"  # the switch does not carry over
    assert metric(app, "Bank must settle in") == "14 days"
    assert "My family is in bereavement" in " ".join(t.value for t in app.text)
    app.button(key="bereavement_btn").click().run()
    assert metric(app, "Sunita's liability") == "₹0 from own assets"


def test_recorded_agent_plays_for_the_bereavement_case(app):
    app.toggle(key="demo_mode").set_value(True).run()
    app.button(key="bereavement_btn").click().run()
    app.button(key="agent_play").click().run()
    assert any("The agent asks" in i.value for i in app.info)
    app.button(key="agent_yes").click().run()
    assert not app.exception and metric(app, "Meena's liability") == "Up to ₹90,500"


def test_loan_table_hides_the_insurer_row_without_cover(app):
    app.button(key="bereavement_btn").click().run()
    table = next(t.value for t in app.table if "Total demanded" in t.value.index)
    assert "Outstanding principal" not in table.index and table.loc["Remaining dues", "Amount"] == "Up to ₹90,500"


def test_sample_buttons_switch_directly_between_cases(app):
    app.button(key="contested_btn").click().run()
    app.button(key="bereavement_btn").click().run()
    assert not app.exception and len(app.tabs) == 7
    app.button(key="contested_btn").click().run()
    assert any("needs a human" in e.value for e in app.error)


def test_two_loans_case_shows_each_lender_and_the_money(app):
    app.button(key="two_loans_btn").click().run()
    assert not app.exception and metric(app, "Demanded by 2 lenders") == "₹93,000"
    money = next(t.value for t in app.table if "Deposits listed" in t.value.index)
    assert money.loc["Left for the heirs", "Amount"] == "Nothing, if all dues are paid"
    app.toggle(key="co_borrower_Sahay Credit NBFC").set_value(True).run()
    assert metric(app, "Kavita's liability") == "Up to ₹41,000"
    app.button(key="two_loans_btn").click().run()
    assert metric(app, "Sunita's liability") == "₹0 from own assets"


def test_reply_and_contact_checks(app):
    app.text_area(key="reply_text").set_value("The fee is correct. You are personally liable.").run()
    app.button(key="reply_check").click().run()
    text = shown(app)
    assert not app.exception and "It talks about your personal liability" in text
    assert "What if the reply is not satisfactory?" in text
    app.radio(key="contact_otp").set_value("Yes").run()
    app.button(key="contact_check").click().run()
    assert any("Stop. Do not pay" in e.value for e in app.error)


def test_a_dispute_with_illegal_calls_shows_both(tmp_path, monkeypatch):
    case = json.loads(config.GOLDEN_PATH.read_text(encoding="utf-8"))
    case |= {"case_id": "disputed", "dispute_among_heirs": True}
    path = tmp_path / "disputed.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    monkeypatch.setattr(config, "GOLDEN_PATH", path)
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception and any("needs a human" in e.value for e in at.error)
    assert "What does not have to wait" in [s.value for s in at.subheader] and not at.tabs


def test_report_links_carry_no_case_facts(app):
    links = [m.value for m in app.markdown if "Report a mistake" in m.value]
    assert links and not any(name in link for link in links for name in ("Deshmukh", "Sunita", "FinTrust", "Rajesh"))


def test_agent_run_shows_its_time_and_cost(app, monkeypatch):
    from backend import agent
    usage = {"model_calls": 9, "seconds": 21.4, "input_tokens": 40_000, "output_tokens": 2_000, "cost_usd": 0.0375}
    runs = [{**r, "usage": usage} for r in agent.load_recorded()]
    monkeypatch.setattr(agent, "load_recorded", lambda: runs)
    app.toggle(key="demo_mode").set_value(True).run()
    app.button(key="agent_play").click().run()
    app.button(key="agent_no").click().run()
    assert "9 model calls · 21 seconds · 42,000 tokens · about $0.0375" in shown(app)


def test_what_if_shows_the_difference_without_changing_the_case(app):
    app.selectbox(key="what_if_golden-deshmukh").select("signed_1").run()
    table = next(t.value for t in app.table if "With this change" in t.value.columns)
    assert not app.exception and "up to ₹1,80,400" in table["With this change"].iloc[0]
    assert metric(app, "Sunita's liability") == "₹0 from own assets"
    app.toggle(key="co_borrower").set_value(True).run()  # the same choice now means the opposite
    assert not app.exception and metric(app, "Sunita's liability") == "Up to ₹1,80,400"


def test_what_if_works_on_a_stopped_case(app):
    app.button(key="contested_btn").click().run()
    app.selectbox(key="what_if_edge-contested-will").select("will_uncontested").run()
    assert not app.exception and any("With this change" in t.value.columns for t in app.table)


def test_agent_scorecard_shows_only_when_there_are_results(tmp_path, monkeypatch):
    from backend import agent_eval
    row = {"id": "G2", "tests": "Staying on a narrow goal", "goal": "Is the bank late?", "steps": 3, "error": False,
           "passed": dict.fromkeys(agent_eval.CHECKS, True), "why": []}
    path = tmp_path / "results.json"
    monkeypatch.setattr(config, "AGENT_EVAL_RESULTS_PATH", path)
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert "Case Agent test" not in [s.value for s in at.subheader]
    path.write_text(json.dumps({"model": "m", "run_date": "2026-12-23", "results": [row],
                                "summary": {"runs": 1, "errors": 0, "passed": 1}}), encoding="utf-8")
    at.run()
    assert not at.exception and "Case Agent test" in [s.value for s in at.subheader]
    assert "1 of 1 runs passed every check" in shown(at)

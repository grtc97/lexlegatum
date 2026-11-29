"""Smoke tests: the app draws and its key interactions change the result."""
import pytest
from streamlit.testing.v1 import AppTest

from backend import config


@pytest.fixture
def app():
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
    assert len(app.tabs) == 5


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
        if run.co_borrower is None:
            run.status, run.question = agent.WAITING, "Did Sunita sign?"
            run.pending_call = agent.types.FunctionCall(id="1", name="ask_family", args={})
        else:
            run.status, run.final, run.final_checked = agent.DONE, "Finished.", True
        return run

    monkeypatch.setattr(agent, "advance", fake)
    app.toggle(key="demo_mode").set_value(False).run()
    app.button(key="agent_start").click().run()
    assert any("Did Sunita sign?" in i.value for i in app.info)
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
        "Case Agent", "Debt Shield", "Claim Unlock", "Action Pack", "LexEval-20 Proof"]
    assert metric(app, "Questions") == "20"
    assert "/20 correct" in metric(app, "LexLegatum")
    assert "AI-graded, not yet human-checked" in shown(app)


def test_lexeval_tab_without_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LEXEVAL_RESULTS_PATH", tmp_path / "none.json")
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("not yet generated" in i.value for i in at.info)

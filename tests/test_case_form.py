"""The guided form on screen: filling it in, going back, saving, privacy and deleting."""
import json
from datetime import timedelta

import pytest
from streamlit.testing.v1 import AppTest

from backend import case_builder, config, saved_case

TODAY = case_builder.today_in_india()


@pytest.fixture
def app(live_ai):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    return at.button(key="own_start").click().run()


def put(at, kind, key, value):
    getattr(at, kind)(key=f"form_{key}").set_value(value)


def step(at, *fields):
    """Fill one step's fields and go on. Fields that appear after a choice come in a later group."""
    for group in fields:
        for kind, key, value in group:
            put(at, kind, key, value)
        at.run()
        assert not at.exception
    return at.button(key="case_next").click().run()


PERSON = [("text_input", "name", "Mohan Verma"), ("date_input", "dob", TODAY - timedelta(days=20_000)),
          ("date_input", "died", TODAY - timedelta(days=60)), ("selectbox", "religion", "Hindu"),
          ("radio", "gender", "male"), ("radio", "will", "none")]
FAMILY = [("text_input", "heir1_name", "Asha"), ("selectbox", "heir1_relation", "widow"), ("number_input", "heir1_age", 50),
          ("radio", "dispute", "no"), ("checkbox", "all_listed", True)]
ACCOUNT = [("text_input", "account2_bank", "Example Bank"), ("selectbox", "account2_type", "commercial"),
           ("number_input", "account2_amount", 500_000), ("radio", "account2_records_match", "yes"),
           ("radio", "account2_has_nominee", "no"), ("selectbox", "account2_stage", "complete"),
           ("radio", "account2_complained", "no")]
CLAIM = [("date_input", "account2_complete_on", TODAY - timedelta(days=40)), ("radio", "account2_our_delay", "no")]


def fill(at):
    """The whole form, with one account and no loan."""
    at = step(at, PERSON)
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    at.button(key="add_accounts").click().run()
    at = step(at, ACCOUNT, CLAIM)
    return step(at)


def shown(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.success, *at.warning, *at.error, *at.info, *at.text])


def test_an_empty_step_says_what_is_missing(app):
    app.button(key="case_next").click().run()
    assert "Enter the full name of the person who died." in app.error[0].value
    assert app.subheader[0].value.startswith("Step 1 of 5")


def test_the_form_gives_the_familys_own_results(app):
    at = fill(app)
    assert at.subheader[0].value == "Step 5 of 5: Check your answers"
    at.button(key="case_done").click().run()
    assert not at.exception and at.tabs
    text = shown(at)
    assert "Your family's case" in text and "Asha 1" in text and "25 days late" in text
    assert "Deshmukh" not in " ".join(str(e.value) for e in [*at.main.markdown, *at.main.text])


def test_answers_are_kept_when_going_back(app):
    at = step(app, PERSON)
    at.button(key="case_back").click().run()
    assert at.text_input(key="form_name").value == "Mohan Verma" and at.radio(key="form_will").value == "none"


def test_a_removed_relative_is_left_out(app):
    at = step(app, PERSON)
    at.button(key="add_heirs").click().run()
    put(at, "text_input", "heir2_name", "Wrong Person")
    at.run()
    at.button(key="remove_heirs_2").click().run()
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    assert at.subheader[0].value.startswith("Step 3")


def test_ai_stays_off_until_the_family_agrees(app, monkeypatch):
    from backend import agent, llm

    def no_network(*args, **kwargs):
        raise AssertionError("live call made")

    monkeypatch.setattr(llm, "generate", no_network)
    monkeypatch.setattr(agent, "advance", no_network)
    at = fill(app)
    at.button(key="case_done").click().run()
    keys = [b.key for b in at.button]
    assert "agent_start" not in keys and "explain_live" not in keys and not any(str(k).startswith("polish_") for k in keys)
    assert "AI is off for your case" in shown(at)
    at.checkbox(key="ai_consent").check().run()
    assert {"agent_start", "explain_live"} <= {b.key for b in at.button}
    assert "husband" not in at.text_input(key="agent_goal").value


def test_the_case_can_be_changed_reopened_and_deleted(app):
    at = fill(app)
    at.button(key="case_done").click().run()
    at.button(key="own_back").click().run()
    assert "Deshmukh" in shown(at)
    at.button(key="own_open").click().run()
    assert "Your family's case" in shown(at)
    at.button(key="own_edit").click().run()
    assert at.subheader[0].value.startswith("Step 5")
    at.button(key="own_delete").click().run()
    assert not at.exception and "Deshmukh" in shown(at)
    assert not any(k in at.session_state for k in ("own_case", "case_answers", "own_reminders", "form_name", "form_heir1_name"))
    at.button(key="own_start").click().run()
    assert not at.text_input(key="form_name").value


def test_a_signed_loan_sets_the_switch(app):
    at = step(app, PERSON)
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    at = step(at)
    at.button(key="add_loans").click().run()
    loan = [("text_input", "loan2_lender", "Example Credit"), ("date_input", "loan2_taken_on", TODAY - timedelta(days=400)),
            ("number_input", "loan2_amount", 90_000), ("selectbox", "loan2_person", "Asha"), ("radio", "loan2_signed", "yes"),
            ("date_input", "loan2_notice_on", TODAY - timedelta(days=5)), ("number_input", "loan2_total", 70_000),
            ("radio", "loan2_has_parts", "no"), ("radio", "loan2_cover", "no"), ("radio", "loan2_complained", "no")]
    at = step(at, loan)
    at.button(key="case_done").click().run()
    assert not at.exception and at.toggle(key="co_borrower").value is True
    assert next(m.value for m in at.metric if m.label == "Asha's liability") == "Up to ₹70,000"


def test_answers_to_the_agent_are_saved_in_the_form(app, monkeypatch):
    from backend import agent

    def fake(run, settings, client=None, on_step=None):
        if not run.answers:
            calls = [agent.types.FunctionCall(id=f, name="ask_family", args={"fact": f}) for f in ("will", "nominee_A")]
            agent._handle_calls(run, calls)
        else:
            run.status, run.final, run.final_checked = agent.DONE, "Finished.", True
        return run

    monkeypatch.setattr(agent, "advance", fake)
    at = step(app, [("radio", "will", "unsure") if f[1] == "will" else f for f in PERSON])
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    at.button(key="add_accounts").click().run()
    at = step(at, [("radio", "account2_has_nominee", "unsure") if f[1] == "account2_has_nominee" else f for f in ACCOUNT], CLAIM)
    at = step(at)
    at.button(key="case_done").click().run()
    assert "You were not sure about a Will" in shown(at)
    at.checkbox(key="ai_consent").check().run()
    at.button(key="agent_start").click().run()
    assert "leave a Will" in shown(at) and "How to find out" in shown(at)
    at.button(key="agent_none").click().run()
    assert "have a nominee" in shown(at)
    at.button(key="agent_Asha").click().run()
    assert not at.exception and "Finished." in shown(at)
    assert "You were not sure about a Will" not in shown(at) and "Nominee route. Asha can collect" in shown(at)
    at.button(key="own_edit").click().run()
    for _ in range(4):
        at.button(key="case_back").click().run()
    assert at.radio(key="form_will").value == "none"


@pytest.fixture
def downloads(monkeypatch):
    """Every file the download button was given; the last one is on screen."""
    files, dump = [], saved_case.dump

    def keep(*args):
        files.append(dump(*args))
        return files[-1]

    monkeypatch.setattr(saved_case, "dump", keep)
    return files


def reopen(content):
    """Open a file in a new visit."""
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    at.button(key="own_start").click().run()
    return open_file(at, content)


def open_file(at, content):
    at.file_uploader[0].set_value(("case.json", content, "application/json")).run()
    at.button(key="case_open").click().run()
    assert not at.exception
    return at


def test_a_half_filled_case_continues_in_a_new_visit(app, downloads):
    at = step(app, PERSON)
    put(at, "text_input", "heir1_name", "Asha")
    at.run()
    at = reopen(downloads[-1])
    assert at.subheader[0].value.startswith("Step 2") and "is open" in at.success[0].value
    assert at.text_input(key="form_heir1_name").value == "Asha"
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    assert at.subheader[0].value.startswith("Step 3")
    at.button(key="case_back").click().run()
    at.button(key="case_back").click().run()
    assert at.text_input(key="form_name").value == "Mohan Verma" and at.date_input(key="form_died").value == PERSON[2][2]


def test_finished_results_can_be_saved_and_opened_again(app, downloads):
    at = fill(app)
    at.button(key="case_done").click().run()
    before = at.session_state["own_case"]
    at = reopen(downloads[-1])
    assert at.subheader[0].value.startswith("Step 5")
    at.button(key="case_done").click().run()
    assert at.session_state["own_case"] == before and "25 days late" in shown(at)


def test_a_wrong_file_keeps_the_present_answers(app):
    put(app, "text_input", "name", "Mohan Verma")
    at = open_file(app.run(), b"not a case")
    assert "cannot be read" in at.error[0].value and at.text_input(key="form_name").value == "Mohan Verma"


def test_opening_a_case_replaces_the_earlier_one_completely(app, downloads):
    at = fill(app)
    at.button(key="case_done").click().run()
    at.checkbox(key="ai_consent").check().run()
    at.button(key="own_edit").click().run()
    for _ in range(4):
        at.button(key="case_back").click().run()
    at = open_file(at, saved_case.dump({"name": "Other Person", "heirs": [{}]}, 0, TODAY))
    assert at.text_input(key="form_name").value == "Other Person" and at.date_input(key="form_died").value is None
    assert "own_case" not in at.session_state and "ai_consent" not in at.session_state
    assert "case_file_0" not in at.session_state


def test_unusable_answers_are_said(app):
    data = json.loads(saved_case.dump({"name": "Mohan", "heirs": [{}]}, 0, TODAY))
    data["answers"]["religion"] = "Something else"
    at = open_file(app, json.dumps(data).encode())
    assert any("1 answer(s) could not be used" in w.value for w in at.warning)


def test_the_sample_case_has_no_save_button():
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert "case_save" not in [b.key for b in at.download_button]


@pytest.mark.parametrize("reply, stage, late", [("date", "complete", True), ("no", "incomplete", False)])
def test_the_date_given_to_the_agent_reaches_the_form_and_the_results(app, monkeypatch, reply, stage, late):
    from backend import agent

    def fake(run, settings, client=None, on_step=None):
        if not run.answers:
            agent._handle_calls(run, [agent.types.FunctionCall(id="1", name="ask_family", args={"fact": "papers_A"})])
        else:
            run.status, run.final, run.final_checked = agent.DONE, "Finished.", True
        return run

    monkeypatch.setattr(agent, "advance", fake)
    at = step(app, PERSON)
    at = step(at, FAMILY, [("selectbox", "applicant", "Asha")])
    at.button(key="add_accounts").click().run()
    at = step(at, [("selectbox", "account2_stage", "unsure") if f[1] == "account2_stage" else f for f in ACCOUNT], CLAIM[1:])
    at = step(at)
    at.button(key="case_done").click().run()
    assert "every paper for account A" in shown(at) and "days late" not in shown(at)
    at.checkbox(key="ai_consent").check().run()
    at.button(key="agent_start").click().run()
    if reply == "date":
        assert at.button(key="agent_use_date").disabled
        at.date_input(key="agent_day_papers_A").set_value(TODAY - timedelta(days=40)).run()
        at.button(key="agent_use_date").click().run()
    else:
        at.button(key="agent_no").click().run()
    assert not at.exception and "Finished." in shown(at) and ("25 days late" in shown(at)) is late
    assert at.session_state["case_answers"]["account2_stage"] == stage

"""LexLegatum - Streamlit entry point."""
import logging
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from backend import (
    agent, agent_eval, case_builder, config, drafts, ds, engine, family_facts, family_tools, limits, llm, sheets, what_if,
)
from backend import eval as lexeval
from backend.corpus import Citation, CorpusError, load_corpus
from backend.dated_values import DatedValueError
from backend.schemas import CaseFile, CaseLoadError, CaseOutcome, Loan, load_case
from frontend import case_form, components as ui
from frontend.styles import inject_css

logger = logging.getLogger(__name__)

FAMILY_VIEW = "Family"
PI_VIEW = "Institution (Pi)"
CONTESTED, BEREAVEMENT, TWO_LOANS = "contested", "bereavement", "two_loans"
OWN, FORM = "own", "form"
LIVE_RUNS, LIVE_CALLS = "live_runs_used", "live_calls_used"  # per browser session; a refresh starts them again
SAMPLE_LABELS = {CONTESTED: "Contested Will case", BEREAVEMENT: "Calls in bereavement (2027)",
                 TWO_LOANS: "Two loans, small estate"}
LOAN_RULES = ["LOAN-01", "LOAN-02", "LOAN-03", "LOAN-04", "INS-01", "INS-02", "INS-03", "LOAN-05", "LOAN-06"]
SHARED_LOAN_RULES = ["OMB-01", "OMB-02"]
CLAIM_RULES = ["DEP-02", "DEP-03", "DEP-04", "DEP-07", "DEP-06", "TAT-01", "TAT-02", "DEP-01", "HEIR-01"]


@st.cache_data
def cached_corpus() -> dict[str, Citation]:
    """Load the legal corpus once."""
    return load_corpus()


@st.cache_data
def cached_case(path: Path) -> CaseFile:
    """Load a case file once."""
    return load_case(path)


@st.cache_data
def cached_lexeval(path: Path, modified: float) -> dict | None:
    """Load the saved scorecard; `modified` refreshes the cache when the file changes."""
    return lexeval.load_lexeval_results(path)


@st.cache_data
def cached_pi(path: Path, as_of) -> tuple[pd.DataFrame, dict]:
    """Compute the institution view once."""
    return ds.summarize_pi_exposure(path, as_of)


def _open(sample: str | None) -> None:
    """Open a sample case, the family's own case, the form, or the main sample (None), in the Family view."""
    st.session_state["sample"] = sample
    st.session_state["view"] = FAMILY_VIEW
    for key in ["co_borrower", *(k for k in st.session_state if str(k).startswith("co_borrower_"))]:
        st.session_state[key] = False
    if sample == OWN:
        own: CaseFile = st.session_state["own_case"]
        for loan in own.loans:
            st.session_state[_signed_key(own, loan)] = loan.demand.demanded_from in loan.co_borrowers
    _reset_agent()


def _toggle_sample(sample: str) -> None:
    """Open a sample, or go back to the main one if it is already open (runs before the rerun)."""
    _open(None if st.session_state.get("sample") == sample else sample)


def _forget_own_case() -> None:
    """Forget the family's case, the form and every text made from them."""
    case_form.clear()
    for key in ("own_case", "own_reminders", "ai_consent", "explanations", "polished", "reply_text",
                f"what_if_{case_builder.OWN_CASE_ID}"):
        st.session_state.pop(key, None)
    _reset_agent()


def _delete_own_case() -> None:
    """Delete the family's case and go back to the sample."""
    _forget_own_case()
    _open(None)


def _own_case_buttons() -> None:
    """Sidebar controls for the family's own case."""
    sample, exists = st.session_state.get("sample"), "own_case" in st.session_state
    if sample == OWN:
        st.button("Change my answers", key="own_edit", on_click=_open, args=(FORM,))
    elif exists:
        st.button("Open my case", key="own_open", on_click=_open, args=(OWN,), type="primary")
    elif sample != FORM:
        started = case_form.STORE in st.session_state
        st.button("Continue my case" if started else "Enter my own case", key="own_start", on_click=_open, args=(FORM,),
                  type="primary")
        if not started:
            st.caption("Saved a case before? You can open it there too.")
    if exists or case_form.STORE in st.session_state:
        st.button("Delete my case", key="own_delete", on_click=_delete_own_case)
    if sample in (OWN, FORM):
        st.button("Back to the sample case", key="own_back", on_click=_open, args=(None,))


def sidebar(settings: config.Settings) -> str:
    """Controls; returns the chosen view."""
    with st.sidebar:
        st.markdown("### LexLegatum")
        view = st.radio("View", [FAMILY_VIEW, PI_VIEW], key="view")
        if settings.live_ai:
            st.toggle("Demo mode", value=settings.demo_mode, key="demo_mode",
                      help="Uses saved results and makes no live AI calls.")
        else:
            st.caption(str(limits.LiveAIOff()))
        st.divider()
        st.markdown("**Your family**")
        _own_case_buttons()
        st.divider()
        st.markdown("**Sample cases**")
        for sample, label in SAMPLE_LABELS.items():
            opened = st.session_state.get("sample") == sample
            st.button("Back to the Deshmukh case" if opened else label, key=f"{sample}_btn",
                      on_click=_toggle_sample, args=(sample,))
        st.caption("All people and institutions in the samples are fictional.")
    return view


def _demo(settings: config.Settings) -> bool:
    """True if this page may not call AI. The server's setting always wins over the visitor's switch."""
    return not settings.live_ai or st.session_state.get("demo_mode", settings.demo_mode)


def _calls_left(settings: config.Settings) -> bool:
    """True if this session may make another live request; otherwise says so."""
    if st.session_state.get(LIVE_CALLS, 0) < settings.live_calls_per_session:
        return True
    st.caption(f"This visit's limit of {settings.live_calls_per_session} live AI requests is reached.")
    return False


def _live_call(work: Callable[[], Any]) -> Any | None:
    """Run one live request, counted for this session. None, with the reason on screen, if the budget is used up."""
    st.session_state[LIVE_CALLS] = st.session_state.get(LIVE_CALLS, 0) + 1
    try:
        return work()
    except limits.LiveAIBlocked as exc:
        st.session_state[LIVE_CALLS] -= 1
        st.info(str(exc))
        return None


def _ai_allowed() -> bool:
    """AI may read sample cases; it reads a family's own case only after they agree."""
    return st.session_state.get("sample") != OWN or bool(st.session_state.get("ai_consent"))


def _own_case_header(settings: config.Settings) -> None:
    """Trial notice, the AI choice (if live AI is on) and open points, above the results of the family's own case."""
    st.warning(case_form.TRIAL_NOTICE)
    if settings.live_ai:
        st.checkbox("Let AI (Google Gemini) read this case", key="ai_consent",
                    help="Needed only for the Case Agent, the plain-words text and letter polishing.")
        st.caption("If you agree, the names, relations, ages, religion, bank and lender names, amounts, dates "
                   "and your answers to the agent are sent to Google. "
                   "The date of birth is never sent, and this app never asks for the PAN. The results and letters need no AI.")
    notes = st.session_state.get("own_reminders")
    if notes:
        st.warning("Settle these points before you send a letter:\n\n" + "\n".join(f"- {n}" for n in notes))
    case_form.save_panel(case_builder.today_in_india())


def case_form_view() -> None:
    """The guided form; opens the results when it is finished."""
    built = case_form.render(case_builder.today_in_india(), _forget_own_case)
    if built:
        st.session_state["own_case"], st.session_state["own_reminders"] = built.case, built.reminders
        _open_next(OWN)


def _open_next(sample: str) -> None:
    """Open a case after this run: the sidebar's widgets are already drawn, so their state cannot be set now."""
    st.session_state["open_next"] = sample
    st.rerun()


def _signed_key(case: CaseFile, loan: Loan) -> str:
    """Widget key of the co-borrower switch: one per loan."""
    return family_facts.signed_fact(case, loan)


def debt_shield(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Tab 2: every loan, one after another."""
    if not case.loans:
        st.info("No loan demand on this case.")
        return
    several = len(case.loans) > 1
    for loan in case.loans:
        if several:
            st.header(loan.lender, divider="gray")
        st.toggle(f"{loan.demand.demanded_from} is a co-borrower on the loan", key=_signed_key(case, loan))
        st.subheader("Where the demand goes")
        ui.loan_breakdown(loan, outcome)
        st.subheader("Recovery conduct")
        ui.breach_list(outcome, loan.lender)
        st.subheader("Why")
        ui.irac_cards(outcome, LOAN_RULES, corpus, loan.lender)
    if several:
        st.header("Complaint dates", divider="gray")
    ui.irac_cards(outcome, SHARED_LOAN_RULES, corpus)


def claim_unlock(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Tab 3: the bank deposits."""
    if outcome.identity:
        st.subheader("Is this the same person?")
        ui.identity_panel(outcome.identity[0])
    ui.readiness(outcome)
    st.subheader("Who gets what")
    ui.shares_table(outcome)
    st.subheader("Why")
    ui.irac_cards(outcome, CLAIM_RULES, corpus)


def explanation_panel(case: CaseFile, outcome: CaseOutcome, settings: config.Settings,
                      corpus: dict[str, Citation]) -> None:
    """Plain-language explanation: saved instantly, or live on request."""
    facts_id = llm.facts_key(llm.build_facts(case, outcome))
    cache = st.session_state.setdefault("explanations", {})
    demo = _demo(settings) or not _ai_allowed()
    with st.expander("In plain words (English and हिन्दी)"):
        if not demo and _calls_left(settings) and st.button("Explain live with Gemini", key="explain_live"):
            with st.spinner("Asking Gemini..."):
                answer = _live_call(lambda: llm.explain(case, outcome, settings, corpus, live=True))
            if answer:
                cache[facts_id] = answer
        chosen = None if demo else cache.get(facts_id)
        ui.explanation(chosen or llm.explain(case, outcome, settings, corpus, live=False))


def action_pack(case: CaseFile, outcome: CaseOutcome, settings: config.Settings,
                corpus: dict[str, Citation]) -> None:
    """Tab 4: letters to send."""
    st.caption("Drafts by the legal heir, not an advocate's notice. Fill in the bracketed details before sending.")
    cache = st.session_state.setdefault("polished", {})
    demo = _demo(settings) or not _ai_allowed()
    may_ask = not demo and _calls_left(settings)
    for letter in drafts.build_letters(case, outcome, corpus):
        cache_key = (letter.key, tuple(letter.paragraphs))
        with st.expander(letter.label, expanded=letter.key == "lender"):
            can_polish = may_ask and set(letter.paragraphs) - letter.locked
            if can_polish and st.button("Polish wording with Gemini", key=f"polish_{letter.key}"):
                with st.spinner("Polishing..."):
                    polished = _live_call(lambda: llm.polish_paragraphs(letter.paragraphs, settings, corpus, letter.locked))
                if polished:
                    cache[cache_key] = polished
                if not polished or polished == letter.paragraphs:
                    st.info("The original wording is kept.")
            if not demo and cache_key in cache:
                letter = drafts.with_paragraphs(letter, cache[cache_key])
            st.text(drafts.letter_text(letter))
            st.download_button("Download (.docx)", drafts.to_docx(letter), file_name=f"{letter.key}_letter.docx",
                               key=f"download_{letter.key}")


def money_tab(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Family balance sheet and the printable summary."""
    st.subheader("The family's money")
    ui.family_money(case, outcome)
    st.download_button("Download the family summary (.docx)", sheets.summary_docx(case, outcome, corpus),
                       file_name="family_summary.docx", key="download_summary")
    st.caption(sheets.INFO_NOTE)


def _reply_checker(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Paste a reply; see which points it mentions and what comes next."""
    st.caption("This looks for words. It does not judge whether the answer is right, and the text is not saved or sent to AI.")
    choices = family_tools.institutions(case, outcome)
    if not choices:
        st.info("There is no open point with a bank or lender on this case.")
        return
    kind, name = st.selectbox("Who replied?", choices, format_func=lambda c: f"{c[1]} ({c[0].lower()})", key="reply_from")
    replied_on = st.date_input("Date of the reply", case.as_of_date, key="reply_date", format="DD/MM/YYYY")
    text = st.text_area("Paste the reply", key="reply_text", height=160)
    if not st.button("Check the reply", key="reply_check"):
        return
    if not text.strip():
        st.info("Paste the reply first.")
        return
    ui.reply_result(*family_tools.check_reply(text, family_tools.points_raised(case, outcome, kind, name)))
    after = family_tools.next_step_after_reply(outcome, name, replied_on)
    if after:
        ui.irac_card(after, corpus)
    else:
        st.info("There is no complaint date for this institution, or the reply is dated before it. Check both dates.")


def _contact_checker(case: CaseFile) -> None:
    """Is this recovery call or visit genuine?"""
    visit = st.radio("What happened?", ["Call", "Visit"], key="contact_kind", horizontal=True) == "Visit"
    on = st.date_input("Date", case.as_of_date, key="contact_date", format="DD/MM/YYYY")
    at = st.time_input("Time", None, key="contact_time")
    options = [family_tools.YES, family_tools.NO, family_tools.NOT_SURE]
    answers = {c.key: st.radio(c.question, options, index=2, key=f"contact_{c.key}", horizontal=True)
               for c in family_tools.contact_checks(visit) + family_tools.RED_FLAGS}
    if st.button("Check this contact", key="contact_check"):
        ui.contact_result(family_tools.check_contact(visit, on, at, answers))


def tools_tab(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Helpers for the family."""
    with st.expander("Check a reply from the bank or lender", expanded=True):
        _reply_checker(case, outcome, corpus)
    with st.expander("Is this recovery call or visit genuine?"):
        _contact_checker(case)
        ui.law_text([corpus["RBI-REC27"]])
    st.subheader("Plan ahead: make it easier for your own family")
    ui.plan_list(family_tools.PLAN_AHEAD, corpus)
    st.download_button("Download the checklist (.docx)", sheets.plan_docx(family_tools.PLAN_AHEAD),
                       file_name="plan_ahead_checklist.docx", key="download_plan")


def _answer_agent(fact: str, answer: str) -> None:
    """Family's answer to the agent; also updates the switch, the form and the case, so the whole app agrees."""
    st.session_state["agent_answer"] = answer
    if answer == family_facts.UNSURE:
        return
    if family_facts.kind(fact) == family_facts.SIGNED:
        st.session_state[fact] = answer == family_facts.YES  # the switch in Debt Shield has the same key
    if st.session_state.get("sample") == OWN:
        case_form.save_answer(fact, answer, st.session_state["own_case"])
        built = case_builder.build(case_form.answers(), case_builder.today_in_india())
        if built.case:
            st.session_state["own_case"], st.session_state["own_reminders"] = built.case, built.reminders


def _reset_agent() -> None:
    """Start over."""
    for key in ("agent_run", "agent_answer", "agent_replay"):
        st.session_state.pop(key, None)


def _question(fact: str, text: str, options: dict[str, str], hint: str = "", days: tuple[date, date] | None = None) -> None:
    """The agent's question, with answer buttons, and a date box if it asks for a date."""
    st.info(f"The agent asks: {text}")
    if hint:
        st.caption(f"How to find out: {hint}")
    if days:
        given = st.date_input("Date", value=None, min_value=days[0], max_value=days[1], format="DD/MM/YYYY", key=f"agent_day_{fact}")
        st.button("Use this date", key="agent_use_date", type="primary", disabled=given is None, on_click=_answer_agent,
                  args=(fact, given.isoformat() if given else ""))
    with st.container(horizontal=True):
        for answer, label in options.items():
            st.button(label, key=f"agent_{answer}", on_click=_answer_agent, args=(fact, answer))


def recorded_agent(case: CaseFile) -> None:
    """Demo mode: replay a recorded run, including the pause for the family's answer."""
    runs = [r for r in agent.load_recorded() if r["case_id"] == case.case_id]
    if not runs:
        st.info("No recorded agent run for this case. The Debt Shield and Action Pack tabs show the results.")
        return
    st.caption(f"Recorded run ({runs[0]['model']}). Goal: {runs[0]['goal']}")
    if not st.session_state.get("agent_replay"):
        if st.button("Play recorded run", key="agent_play", type="primary"):
            st.session_state["agent_replay"] = True
            st.rerun()
        return
    signed = {family_facts.YES: True, family_facts.NO: False}.get(st.session_state.get("agent_answer"))
    chosen = next((r for r in runs if r["co_borrower"] == signed), runs[0])
    fam_idx = next((i for i, s in enumerate(chosen["steps"]) if s["tool"] == "family_answer"), None)
    if fam_idx is not None and signed is None:
        ui.agent_trace(chosen["steps"][:fam_idx])
        _question(family_facts.SIGNED, chosen["question"], {family_facts.NO: "No", family_facts.YES: "Yes"})
    else:
        ui.agent_trace(chosen["steps"])
        ui.agent_outcome(chosen["status"], chosen["final"], chosen["final_checked"], chosen.get("notes"))
        ui.agent_usage(chosen.get("usage"))
    st.button("Start over", key="agent_reset", on_click=_reset_agent)


def _offer_recorded(case: CaseFile, reason: str) -> None:
    """Live AI cannot go on: say why and offer the recorded run."""
    st.info(reason)
    recorded_agent(case)


def live_agent(case: CaseFile, settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """Run the agent, showing each step as it happens."""
    run: agent.AgentRun | None = st.session_state.get("agent_run")
    if run is not None and run.case.case_id != case.case_id:
        _reset_agent()
        run = None
    if run is None:
        if st.session_state.get(LIVE_RUNS, 0) >= settings.live_agent_runs_per_session:
            _offer_recorded(case, f"This visit's limit of {settings.live_agent_runs_per_session} live agent runs is reached.")
            return
        goal = st.text_input("What should the agent do?", agent.GENERAL_GOAL if case.case_id == case_builder.OWN_CASE_ID
                             else agent.DEFAULT_GOAL, key="agent_goal")
        if not st.button("Run the agent", key="agent_start", type="primary") or not goal.strip():
            return
        st.session_state.pop("agent_answer", None)
        st.session_state[LIVE_RUNS] = st.session_state.get(LIVE_RUNS, 0) + 1
        run = st.session_state["agent_run"] = agent.AgentRun(case, None, corpus, goal.strip())
    st.caption(f"Goal: {run.goal}")
    ui.agent_trace([vars(s) for s in run.steps])
    if run.status == agent.WAITING and "agent_answer" in st.session_state:
        agent.answer(run, st.session_state.pop("agent_answer"))
        ui.agent_step(len(run.steps), vars(run.steps[-1]))
    if run.status == agent.RUNNING:
        with st.spinner("The agent is working..."):
            agent.advance(run, settings, on_step=lambda number, step: ui.agent_step(number, vars(step)))
        if run.status == agent.LIMITED and not run.usage.model_calls + run.usage.failed_calls:
            st.session_state[LIVE_RUNS] -= 1  # it never started
    if run.status == agent.WAITING:
        asked = run.asking[0][1]
        _question(asked.fact, asked.text, asked.options, asked.hint, asked.days)
    elif run.status == agent.LIMITED:
        if run.letters:
            st.caption("Letters are in the Action Pack tab.")
        _offer_recorded(case, run.blocked)
        if st.session_state.get("agent_replay"):  # the recorded run has its own "Start over"
            return
    elif run.status == agent.FAILED:
        st.error("The agent could not reach the model. Switch on Demo mode for the recorded run.")
    else:
        ui.agent_outcome(run.status, run.final, run.final_checked, run.notes)
        ui.agent_usage(run.usage.as_dict())
        if run.letters:
            st.caption("Letters are in the Action Pack tab.")
    st.button("Start over", key="agent_reset", on_click=_reset_agent)


def agent_panel(case: CaseFile, settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """Case Agent: it decides what to do next; the rules decide the law."""
    st.caption("The agent decides what to do next. The rules engine decides the law.")
    if not settings.live_ai:
        recorded_agent(case)
    elif not _ai_allowed():
        st.info("AI is off for your case. The results do not need it. To use the agent, agree at the top.")
    elif _demo(settings):
        recorded_agent(case)
    else:
        live_agent(case, settings, corpus)


def what_if_panel(case: CaseFile, corpus: dict[str, Citation]) -> None:
    """Change one fact and compare. Rules engine only, so it also works when AI is off."""
    st.subheader("What if?")
    st.caption("Change one fact and see which results would be different. Your case stays as it is. No AI is used.")
    options, key = what_if.changes(case), f"what_if_{case.case_id}"
    if st.session_state.get(key) not in options:  # the list depends on the case, such as who signed
        st.session_state.pop(key, None)
    chosen = st.selectbox("What if", list(options), index=None, key=key, placeholder="Choose a change",
                          format_func=lambda k: f"What if {options[k].label}?")
    if chosen:
        ui.what_if_result(what_if.compare(case, options[chosen], corpus))


def family_view(settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """The family's case, or the human hand-off."""
    paths = {CONTESTED: config.CONTESTED_WILL_PATH, BEREAVEMENT: config.BEREAVEMENT_PATH,
             TWO_LOANS: config.TWO_LOANS_PATH}
    opened = st.session_state.get("sample")
    if opened == FORM:
        case_form_view()
        return
    case = st.session_state["own_case"] if opened == OWN else cached_case(paths.get(opened, config.GOLDEN_PATH))
    base = case
    for loan in base.loans:
        signed = st.session_state.get(_signed_key(base, loan), False)
        case = case.with_co_borrower(loan.demand.demanded_from, signed, loan.lender)
    outcome = engine.run_case(case)
    st.caption(f"{case.title} · {case.disclaimer} · as of {case.as_of_date:%d %b %Y}")
    if opened == OWN:
        _own_case_header(settings)
    if outcome.hitl:
        ui.handoff(case, outcome, corpus)
        st.subheader("Case Agent")
        agent_panel(base, settings, corpus)
        what_if_panel(case, corpus)
        return
    ui.show_steps(3)
    ui.kpi_strip(case, outcome)
    explanation_panel(case, outcome, settings, corpus)
    case_agent, debt, claim, money, pack, tools, proof = st.tabs(
        ["Case Agent", "Debt Shield", "Claim Unlock", "Family Money", "Action Pack", "Family Tools", "LexEval-20 Proof"])
    with debt:
        debt_shield(case, outcome, corpus)
    with claim:
        claim_unlock(case, outcome, corpus)
    with money:
        money_tab(case, outcome, corpus)
    with tools:
        tools_tab(case, outcome, corpus)
    with pack:
        action_pack(case, outcome, settings, corpus)
    with proof:
        path = config.LEXEVAL_RESULTS_PATH
        ui.lexeval_view(cached_lexeval(path, path.stat().st_mtime) if path.exists() else None)
        agent_results = agent_eval.load_results()
        if agent_results:
            ui.agent_eval_view(agent_results)
    with case_agent:
        agent_panel(base, settings, corpus)
        ui.key_results(outcome)
        what_if_panel(case, corpus)


def main() -> None:
    """Draw the page; show a clear message instead of a crash."""
    st.set_page_config(page_title="LexLegatum", page_icon="⚖️", layout="wide")
    settings = config.get_settings()
    config.setup_logging(settings.log_level)
    inject_css()
    st.title("LexLegatum")
    st.caption("The AI explains the law; it never invents it.")
    if "open_next" in st.session_state:
        _open(st.session_state.pop("open_next"))
    view = sidebar(settings)
    try:
        corpus = cached_corpus()
        if view == PI_VIEW:
            as_of = cached_case(config.GOLDEN_PATH).as_of_date
            ui.pi_view(*cached_pi(config.PI_CLAIMS_PATH, as_of))
        else:
            family_view(settings, corpus)
    except (CorpusError, CaseLoadError, ds.PiDataError, DatedValueError) as exc:
        logger.exception("Could not draw the page")
        st.error(str(exc))


main()

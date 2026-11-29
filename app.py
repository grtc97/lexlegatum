"""LexLegatum - Streamlit entry point."""
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from backend import agent, config, drafts, ds, engine, llm
from backend import eval as lexeval
from backend.corpus import Citation, CorpusError, load_corpus
from backend.schemas import CaseFile, CaseLoadError, CaseOutcome, load_case
from frontend import components as ui
from frontend.styles import inject_css

logger = logging.getLogger(__name__)

FAMILY_VIEW = "Family"
PI_VIEW = "Institution (Pi)"
DEBT_RULES = ["LOAN-01", "LOAN-02", "LOAN-03", "LOAN-04", "INS-01", "INS-02", "INS-03", "LOAN-05", "OMB-01", "OMB-02"]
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
def cached_pi(path: Path, as_of, bank_rate) -> tuple[pd.DataFrame, dict]:
    """Compute the institution view once."""
    return ds.summarize_pi_exposure(path, as_of, bank_rate)


def _toggle_contested() -> None:
    """Flip the Contested Will case and return to the Family view (runs before the rerun)."""
    st.session_state["contested"] = not st.session_state.get("contested", False)
    st.session_state["view"] = FAMILY_VIEW
    _reset_agent()


def sidebar(settings: config.Settings) -> str:
    """Controls; returns the chosen view."""
    with st.sidebar:
        st.markdown("### LexLegatum")
        view = st.radio("View", [FAMILY_VIEW, PI_VIEW], key="view")
        st.toggle("Demo mode", value=settings.demo_mode, key="demo_mode",
                  help="Uses saved results and makes no live AI calls.")
        st.divider()
        contested = st.session_state.get("contested", False)
        st.button("Back to the Deshmukh case" if contested else "Contested Will case", key="contested_btn",
                  on_click=_toggle_contested)
        st.caption("All people and institutions are fictional samples.")
    return view


def debt_shield(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Tab 2: the loan."""
    if case.loan is None:
        st.info("No loan demand on this case.")
        return
    person = case.loan.demand.demanded_from
    st.toggle(f"{person} is a co-borrower on the loan", key="co_borrower")
    st.subheader("Where the demand goes")
    ui.loan_breakdown(case, outcome)
    st.subheader("Recovery conduct")
    ui.breach_list(outcome)
    st.subheader("Why")
    ui.irac_cards(outcome, DEBT_RULES, corpus)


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
    demo = st.session_state.get("demo_mode", False)
    with st.expander("In plain words (English and हिन्दी)"):
        if not demo and st.button("Explain live with Gemini", key="explain_live"):
            with st.spinner("Asking Gemini..."):
                cache[facts_id] = llm.explain(case, outcome, settings, corpus, live=True)
        chosen = None if demo else cache.get(facts_id)
        ui.explanation(chosen or llm.explain(case, outcome, settings, corpus, live=False))


def action_pack(case: CaseFile, outcome: CaseOutcome, settings: config.Settings,
                corpus: dict[str, Citation]) -> None:
    """Tab 4: letters to send."""
    st.caption("Drafts by the legal heir, not an advocate's notice. Fill in the bracketed details before sending.")
    cache = st.session_state.setdefault("polished", {})
    demo = st.session_state.get("demo_mode", False)
    for letter in drafts.build_letters(case, outcome, corpus):
        cache_key = (letter.key, tuple(letter.paragraphs))
        with st.expander(letter.label, expanded=letter.key == "lender"):
            if not demo and st.button("Polish wording with Gemini", key=f"polish_{letter.key}"):
                with st.spinner("Polishing..."):
                    cache[cache_key] = llm.polish_paragraphs(letter.paragraphs, settings, corpus)
                if cache[cache_key] == letter.paragraphs:
                    st.info("The original wording is kept.")
            if not demo and cache_key in cache:
                letter = drafts.with_paragraphs(letter, cache[cache_key])
            st.text(drafts.letter_text(letter))
            st.download_button("Download (.docx)", drafts.to_docx(letter), file_name=f"{letter.key}_letter.docx",
                               key=f"download_{letter.key}")


def _answer_agent(signed: bool) -> None:
    """Family's answer to the agent; also sets the co-borrower toggle so the whole app agrees."""
    st.session_state["agent_answer"] = signed
    st.session_state["co_borrower"] = signed


def _reset_agent() -> None:
    """Start over."""
    for key in ("agent_run", "agent_answer", "agent_replay"):
        st.session_state.pop(key, None)


def _question(question: str) -> None:
    """The agent's question, with answer buttons."""
    st.info(f"The agent asks: {question}")
    no, yes, _ = st.columns([1, 1, 3])
    no.button("No", key="agent_no", on_click=_answer_agent, args=(False,))
    yes.button("Yes", key="agent_yes", on_click=_answer_agent, args=(True,))


def recorded_agent(case: CaseFile) -> None:
    """Demo mode: replay a recorded run, including the pause for the family's answer."""
    runs = [r for r in agent.load_recorded() if r["case_id"] == case.case_id]
    if not runs:
        st.info("No recorded run for this case.")
        return
    st.caption(f"Recorded run ({runs[0]['model']}). Goal: {runs[0]['goal']}")
    if not st.session_state.get("agent_replay"):
        if st.button("Play recorded run", key="agent_play", type="primary"):
            st.session_state["agent_replay"] = True
            st.rerun()
        return
    signed = st.session_state.get("agent_answer")
    chosen = next((r for r in runs if r["co_borrower"] == signed), runs[0])
    fam_idx = next((i for i, s in enumerate(chosen["steps"]) if s["tool"] == "family_answer"), None)
    if fam_idx is not None and signed is None:
        ui.agent_trace(chosen["steps"][:fam_idx])
        _question(chosen["question"])
    else:
        ui.agent_trace(chosen["steps"])
        ui.agent_outcome(chosen["status"], chosen["final"], chosen["final_checked"])
    st.button("Start over", key="agent_reset", on_click=_reset_agent)


def live_agent(case: CaseFile, settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """Run the agent, showing each step as it happens."""
    run: agent.AgentRun | None = st.session_state.get("agent_run")
    if run is not None and run.case.case_id != case.case_id:
        _reset_agent()
        run = None
    if run is None:
        goal = st.text_input("What should the agent do?", agent.DEFAULT_GOAL, key="agent_goal")
        if not st.button("Run the agent", key="agent_start", type="primary") or not goal.strip():
            return
        st.session_state.pop("agent_answer", None)
        run = st.session_state["agent_run"] = agent.AgentRun(case, settings.bank_rate, corpus, goal.strip())
    st.caption(f"Goal: {run.goal}")
    ui.agent_trace([vars(s) for s in run.steps])
    if run.status == agent.WAITING and "agent_answer" in st.session_state:
        agent.answer(run, st.session_state.pop("agent_answer"))
        ui.agent_step(len(run.steps), vars(run.steps[-1]))
    if run.status == agent.RUNNING:
        with st.spinner("The agent is working..."):
            agent.advance(run, settings, on_step=lambda number, step: ui.agent_step(number, vars(step)))
    if run.status == agent.WAITING:
        _question(run.question)
    elif run.status == agent.FAILED:
        st.error("The agent could not reach the model. Switch on Demo mode for the recorded run.")
    else:
        ui.agent_outcome(run.status, run.final, run.final_checked)
        if run.letters:
            st.caption("Letters are in the Action Pack tab.")
    st.button("Start over", key="agent_reset", on_click=_reset_agent)


def agent_panel(case: CaseFile, settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """Case Agent: it decides what to do next; the rules decide the law."""
    st.caption("The agent decides what to do next. The rules engine decides the law.")
    if st.session_state.get("demo_mode", False):
        recorded_agent(case)
    else:
        live_agent(case, settings, corpus)


def family_view(settings: config.Settings, corpus: dict[str, Citation]) -> None:
    """The family's case, or the human hand-off."""
    contested = st.session_state.get("contested", False)
    case = cached_case(config.CONTESTED_WILL_PATH if contested else config.GOLDEN_PATH)
    base = case
    if case.loan:
        case = case.with_co_borrower(case.loan.demand.demanded_from, st.session_state.get("co_borrower", False))
    outcome = engine.run_case(case, settings.bank_rate)
    st.caption(f"{case.title} · {case.disclaimer} · as of {case.as_of_date:%d %b %Y}")
    if outcome.hitl:
        ui.handoff(case, outcome, corpus)
        st.subheader("Case Agent")
        agent_panel(base, settings, corpus)
        return
    ui.show_steps(3)
    ui.kpi_strip(case, outcome)
    explanation_panel(case, outcome, settings, corpus)
    case_agent, debt, claim, pack, proof = st.tabs(
        ["Case Agent", "Debt Shield", "Claim Unlock", "Action Pack", "LexEval-20 Proof"])
    with debt:
        debt_shield(case, outcome, corpus)
    with claim:
        claim_unlock(case, outcome, corpus)
    with pack:
        action_pack(case, outcome, settings, corpus)
    with proof:
        path = config.LEXEVAL_RESULTS_PATH
        ui.lexeval_view(cached_lexeval(path, path.stat().st_mtime) if path.exists() else None)
    with case_agent:
        agent_panel(base, settings, corpus)


def main() -> None:
    """Draw the page; show a clear message instead of a crash."""
    st.set_page_config(page_title="LexLegatum", page_icon="⚖️", layout="wide")
    settings = config.get_settings()
    config.setup_logging(settings.log_level)
    inject_css()
    st.title("LexLegatum")
    st.caption("The AI explains the law; it never invents it.")
    view = sidebar(settings)
    try:
        corpus = cached_corpus()
        if view == PI_VIEW:
            as_of = cached_case(config.GOLDEN_PATH).as_of_date
            ui.pi_view(*cached_pi(config.PI_CLAIMS_PATH, as_of, settings.bank_rate))
        else:
            family_view(settings, corpus)
    except (CorpusError, CaseLoadError, ds.PiDataError) as exc:
        logger.exception("Could not draw the page")
        st.error(str(exc))


main()

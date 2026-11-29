"""Reusable Streamlit pieces. All legal text comes from the corpus; nothing is generated here."""
import logging
from datetime import date
from decimal import Decimal
from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from backend.corpus import Citation, get_rules
from backend.engine import rupees
from backend.llm import Explanation
from backend.schemas import CaseFile, CaseOutcome, IdentityResult, RuleResult

logger = logging.getLogger(__name__)

STEPS = ["Tell", "Understand", "Decide", "Act", "Enforce"]
_BREACH_LABELS = {
    "CALL_OUTSIDE_HOURS": "Call outside 8 a.m. to 7 p.m.",
    "WORKPLACE_THREAT": "Threat to visit home or workplace",
    "PERSONAL_LIABILITY_CLAIM": "False claim of personal liability",
    "PAN_THREAT": "Threat to report the family PAN",
}
_MONEY_KEYS = {"amount", "limit", "aggregate_amount", "total", "principal"}


def show_steps(active: int) -> None:
    """Five-step journey strip."""
    spans = "".join(f'<span class="{"on" if i <= active else ""}">{s}</span>' for i, s in enumerate(STEPS))
    st.markdown(f'<div class="steps">{spans}</div>', unsafe_allow_html=True)


def format_fact(key: str, value: Any) -> str:
    """Show a fact in plain text."""
    if key in _MONEY_KEYS and isinstance(value, int):
        return rupees(value)
    if isinstance(value, date):
        return f"{value:%d %b %Y}"
    if isinstance(value, dict):
        return ", ".join(f"{k} ({v})" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(str(v) for v in value) or "none"
    if isinstance(value, Decimal):
        return f"{value}%"
    return "none" if value is None or value == "" else str(value)


def kpi_strip(case: CaseFile, outcome: CaseOutcome) -> None:
    """Headline numbers above the tabs."""
    liability = outcome.get("LOAN-01") or outcome.get("LOAN-02")
    delay = outcome.get("TAT-02")
    cols = st.columns(4)
    if case.loan:
        cols[0].metric("Demanded by the lender", rupees(case.loan.demand.total))
    if liability and liability.outputs["zero_flag"]:
        cols[1].metric(f"{case.loan.demand.demanded_from}'s liability", "₹0 from own assets",
                       "capped at the estate", delta_color="off", delta_arrow="off")
    elif liability:
        cols[1].metric(f"{case.loan.demand.demanded_from}'s liability",
                       f"Up to {rupees(liability.outputs['own_assets_liability'])}",
                       "as co-borrower, before insurance", delta_color="off", delta_arrow="off")
    if delay:
        cols[2].metric("Bank owes for delay", f"At least {rupees(delay.outputs['compensation'])}")
    cols[3].metric("Claimable deposits", rupees(sum(a.amount for a in case.accounts)))


def law_text(citations: list[Citation]) -> None:
    """Verbatim rule text with its source; pending entries say so."""
    for entry in citations:
        heading = f"{entry.citation_id} · {entry.instrument}" + (f" · {entry.para}" if entry.para else "")
        note = "" if entry.verified else "Awaiting human verification."
        link = f' <a href="{escape(entry.source_url, quote=True)}" target="_blank">Source</a>' if entry.source_url else ""
        st.markdown(
            f'<div class="lawhead">{escape(heading)}</div><div class="law">{escape(entry.display_text())}</div>'
            f'<div class="lawnote">{note}{link}</div>',
            unsafe_allow_html=True,
        )


def irac_card(result: RuleResult, corpus: dict[str, Citation]) -> None:
    """Issue, Rule (verbatim), Application, Conclusion."""
    rules = get_rules(result.citation_ids, corpus)
    with st.container(border=True):
        st.markdown('<p class="irac">ISSUE</p>', unsafe_allow_html=True)
        st.markdown(f"**{result.issue}**")
        st.markdown('<p class="irac">RULE</p>', unsafe_allow_html=True)
        summaries = [entry for entry in rules if entry.plain_summary]
        if summaries:
            st.caption("In short (our summary; open below for the legal text)")
        for entry in summaries:
            st.markdown(f"- **{entry.citation_id}:** {entry.plain_summary}")
        with st.expander(", ".join(result.citation_ids) or "No citation"):
            law_text(rules)
        st.markdown('<p class="irac">APPLICATION</p>', unsafe_allow_html=True)
        for key, value in result.facts_used.items():
            st.markdown(f"- {key.replace('_', ' ').capitalize()}: {format_fact(key, value)}")
        st.markdown('<p class="irac">CONCLUSION</p>', unsafe_allow_html=True)
        show = st.warning if result.hitl else st.success
        show(result.conclusion)
        if result.action_required:
            st.caption(f"Next step: {result.action_required}")


def irac_cards(outcome: CaseOutcome, rule_ids: list[str], corpus: dict[str, Citation]) -> None:
    """Show a card for every result whose rule is listed, in the given order."""
    for rule_id in rule_ids:
        for result in outcome.results:
            if result.rule_id == rule_id:
                irac_card(result, corpus)


def loan_breakdown(case: CaseFile, outcome: CaseOutcome) -> None:
    """Where every rupee of the lender's demand goes."""
    total = case.loan.demand.total
    fee = outcome.get("LOAN-03")
    cover = outcome.get("LOAN-04")
    not_leviable = fee.outputs["not_leviable"] if fee else 0
    insured = cover.outputs["credit_life_claim"] if cover else 0
    rest = total - not_leviable - insured
    personal = outcome.get("LOAN-02") is not None
    rows = [
        ("Charge not in the KFS", rupees(not_leviable), "Not leviable"),
        ("Outstanding principal", rupees(insured), "Claim from the credit-life insurer"),
        ("Remaining dues", f"Up to {rupees(rest)}",
         "Payable by the co-borrower under the contract" if personal else "Payable only from the estate"),
        ("Total demanded", rupees(total), ""),
    ]
    st.table(pd.DataFrame(rows, columns=["Part of the demand", "Amount", "Result"]).set_index("Part of the demand"))
    if personal:
        exposure = f"As co-borrower, personal exposure is up to {rupees(total - not_leviable)}"
        insurer = case.loan.credit_life.insurer if case.loan.credit_life else "the insurer"
        until = f" until {insurer} settles the {rupees(insured)} credit-life claim" if insured else ""
        st.caption(f"{exposure}{until}.")


_SOURCE_NOTES = {
    "gemini": "Written live by Gemini from the rules engine's results; checked for numbers and citations.",
    "saved": "Saved Gemini explanation for exactly these facts; checked for numbers and citations.",
    "template": "Plain text from the rules engine (no AI).",
}


def explanation(item: Explanation) -> None:
    """Plain-language explanation in Hindi and English."""
    english, hindi = st.columns(2)
    english.markdown(f"**English**\n\n{item.english}")
    if item.hindi:
        hindi.markdown(f"**हिन्दी**\n\n{item.hindi}")
    st.caption(_SOURCE_NOTES.get(item.source, ""))


def breach_list(outcome: CaseOutcome) -> None:
    """Recovery-conduct breaches found."""
    conduct = outcome.get("LOAN-05")
    if conduct:
        for breach in conduct.outputs["breaches"]:
            st.markdown(f"- ⚠️ {_BREACH_LABELS.get(breach, breach.replace('_', ' ').capitalize())}")


def identity_panel(identity: IdentityResult) -> None:
    """Name-matching evidence."""
    st.markdown(f"**{identity.verdict}**")
    cols = st.columns(3)
    cols[0].metric("Name score", f"{identity.name_score:.0f}")
    cols[1].metric("Plain rapidfuzz score", f"{identity.raw_token_sort:.0f}")
    cols[2].metric("PAN and date of birth", "Match" if identity.pan_match and identity.dob_match else "Mismatch")


def readiness(outcome: CaseOutcome) -> None:
    """Readiness before and after the Action Pack."""
    if outcome.readiness_before is None or outcome.readiness_after is None:
        return
    st.progress(outcome.readiness_before / 100, text=f"Claim readiness now: {outcome.readiness_before}")
    st.progress(outcome.readiness_after / 100, text=f"After the Action Pack: {outcome.readiness_after}")


def shares_table(outcome: CaseOutcome) -> None:
    """Each heir's share of every account."""
    heirs = outcome.get("HEIR-01")
    if heirs is None:
        return
    data = {"Share": heirs.outputs["shares"]}
    for result in outcome.results:
        if "per_heir" in result.outputs:
            parts = result.outputs["per_heir"]
            data[f"Account {result.facts_used['account_id']}"] = {n: rupees(v) for n, v in parts.items()}
    st.table(pd.DataFrame(data))


def handoff(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    """Human hand-off: show the stop and no drafting options."""
    st.error("This case needs a human. LexLegatum has stopped drafting.")
    st.markdown(f"**{case.title}** · {rupees(sum(a.amount for a in case.accounts))} in deposits")
    irac_cards(outcome, ["DEP-05", "HEIR-02", "HITL-01"], corpus)


def pi_view(df: pd.DataFrame, summary: dict) -> None:
    """Institution view: exposure by claim."""
    st.subheader("Institution view (Pi)")
    st.caption("Illustrative data. Not real claims.")
    cols = st.columns(3)
    cols[0].metric("Claims", summary["total_claims"])
    cols[1].metric("Past deadline", summary["breached_claims"])
    cols[2].metric("Compensation exposure", rupees(summary["total_exposure_inr"]))
    view = df[["claim_id", "bank_name", "claim_type", "amount_inr", "days_overdue", "compensation_inr",
               "ombudsman_eligible_on"]]
    view = view.assign(
        amount_inr=view["amount_inr"].map(lambda v: rupees(v) if v else "—"),
        compensation_inr=view["compensation_inr"].map(rupees),
        ombudsman_eligible_on=view["ombudsman_eligible_on"].map(lambda d: "—" if pd.isna(d) else f"{d:%d %b %Y}"),
    )
    st.dataframe(view.rename(columns={
        "claim_id": "Claim", "bank_name": "Bank", "claim_type": "Type", "amount_inr": "Amount",
        "days_overdue": "Days overdue",
        "compensation_inr": "Exposure", "ombudsman_eligible_on": "Ombudsman from"}), width="stretch", hide_index=True)


_TOOL_LABELS = {
    "get_case_overview": "Read the case", "check_identity": "Checked identity", "route_account": "Chose the route",
    "check_demands": "Checked the bank's demands", "check_deadline": "Checked the deadline",
    "heir_shares": "Worked out shares", "audit_loan": "Audited the loan",
    "check_recovery_conduct": "Checked recovery conduct", "check_insurance": "Checked insurance",
    "ombudsman_dates": "Found Ombudsman dates", "check_readiness": "Scored readiness", "lookup_law": "Looked up the law",
    "draft_letters": "Prepared letters", "ask_family": "Asked the family", "family_answer": "Family answered",
    "escalate_to_human": "Handed over to a human",
}


def agent_step(number: int, step: dict) -> None:
    """One step of the agent: what, why, result."""
    target = f" ({step['args']['account_id']})" if step["args"].get("account_id") else ""
    mark = "" if step["ok"] else " · refused, agent must adapt"
    st.markdown(f"**{number}. {_TOOL_LABELS.get(step['tool'], step['tool'])}{target}**{mark}")
    if step["reason"]:
        st.caption(f"Why: {step['reason']}")
    st.text(step["result"])
    if step["citation_ids"]:
        st.caption(f"Law: {', '.join(step['citation_ids'])}")


def agent_trace(steps: list[dict]) -> None:
    """Every step taken so far."""
    for number, step in enumerate(steps, start=1):
        agent_step(number, step)


def agent_outcome(status: str, final: str, checked: bool) -> None:
    """How the run ended."""
    if status == "handed_off":
        st.warning(f"The agent stopped and handed over to a human. {final}")
    elif status == "done":
        st.success(final)
        st.caption("Agent's summary, checked against the tool results." if checked
                   else "Summary from the rules engine; the agent's own text was not used.")


def _lexeval_caption(data: dict) -> str:
    """How the numbers were made, stated plainly."""
    checked = "Grades checked by a human." if data.get("human_checked") else "AI-graded, not yet human-checked."
    return (f"{data['model']}, {data['run_date']}. {checked} Plain Gemini answers closed-book in "
            f"{data.get('plain_answer_limit', '2-4 sentences')}; LexLegatum "
            "reads the question with the same model, then uses its rules and corpus. The questions are our own."
            f"{_first_run(data.get('first_run'))}")


def _first_run(first: dict | None) -> str:
    """Scores of the earlier run, kept on record."""
    if not first:
        return ""
    return (f" This is a second run; the first gave plain {first['plain_llm']['correct']}/20 and LexLegatum "
            f"{first['lexlegatum']['correct']}/20, before one answer label and three question texts were fixed.")


def lexeval_view(data: dict | None) -> None:
    """Saved scorecard: plain LLM compared with LexLegatum. No live calls."""
    if data is None:
        st.info("LexEval-20 results not yet generated.")
        return
    plain, lex, rows = data["summary"]["plain_llm"], data["summary"]["lexlegatum"], data["results"]
    total = len(rows)
    cols = st.columns(4)
    cols[0].metric("Questions", total)
    cols[1].metric("Plain Gemini Flash", f"{plain['correct']}/{total} correct")
    cols[2].metric("LexLegatum", f"{lex['correct']}/{total} correct")
    cols[3].metric("Valid citations", f"{lex['valid_citations_pct']:.0f}%")
    st.caption(_lexeval_caption(data))
    if plain["error"] or lex["error"]:
        st.warning(f"Failed calls, not counted as wrong: plain {plain['error']}, LexLegatum {lex['error']}.")
    table = pd.DataFrame([{
        "ID": r["id"], "Category": r["category"], "Plain LLM": r["plain_llm_grade"],
        "LexLegatum": r["lexlegatum_grade"], "Why plain LLMs miss": r["why_llms_miss"]} for r in rows])
    st.dataframe(table, width="stretch", hide_index=True)
    with st.expander("Inspect one question"):
        chosen = st.selectbox("Question", [r["id"] for r in rows], key="lexeval_question")
        row = next(r for r in rows if r["id"] == chosen)
        st.markdown(f"**{row['question']}**")
        left, right = st.columns(2)
        left.markdown(f"**Plain LLM: {row['plain_llm_grade']}**")
        left.text(row["plain_llm_answer"] or "No answer")
        left.caption(row["plain_llm_reason"])
        right.markdown(f"**LexLegatum: {row['lexlegatum_grade']}**")
        right.text(row["lexlegatum_answer"] or "No answer")
        right.caption(f"{row['lexlegatum_rule_id']} · {', '.join(row['lexlegatum_citations'])}")
        right.caption(row["lexlegatum_reason"])

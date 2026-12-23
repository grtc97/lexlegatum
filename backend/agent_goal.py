"""Keeps the Case Agent on the family's goal: which parts of the case it covers, and which tools and facts belong to them.

The agent names the parts when it reads the case. From then on, code refuses tools outside them, and says at the end what
was not looked at.
"""
import logging

from backend import family_facts as facts
from backend.engine import estate_value, rupees
from backend.schemas import CaseFile

logger = logging.getLogger(__name__)

DEPOSITS, SHARES, LOAN, CALLS, INSURANCE, DATES, WHAT_IF, LETTERS = (
    "deposits", "shares", "loan", "recovery_calls", "insurance", "complaint_dates", "what_if", "letters")
TOPICS = {
    DEPOSITS: "claiming bank accounts, what the bank may ask for, or a late bank",
    SHARES: "only who inherits and how much",
    LOAN: "a loan demand or what the family owes (includes its insurance and recovery calls)",
    CALLS: "only how the lender's staff call, visit or threaten",
    INSURANCE: "only the life cover on a loan",
    DATES: "only when the family can go to the RBI Ombudsman",
    WHAT_IF: "how the result would change if a fact were different",
    LETTERS: "the family wants to act: settle, claim, object, complain or send something. Leave it out for a plain question",
}
_TOOLS = {
    DEPOSITS: {"check_identity", "route_account", "check_demands", "check_deadline", "heir_shares", "check_readiness",
               "ombudsman_dates"},
    SHARES: {"heir_shares"},
    LOAN: {"audit_loan", "check_recovery_conduct", "check_insurance", "ombudsman_dates"},
    CALLS: {"check_recovery_conduct", "ombudsman_dates"},
    INSURANCE: {"check_insurance"},
    DATES: {"ombudsman_dates"},
    WHAT_IF: {"what_if"},
    LETTERS: {"draft_letters"},
}
_ALWAYS = {"get_case_overview", "lookup_law", "ask_family", "escalate_to_human"}
_LETTERS = {  # which letters belong to which part; the first word of a letter's key
    DEPOSITS: {"bank", "affidavit"}, SHARES: {"bank", "affidavit"}, LOAN: {"lender", "insurer"}, CALLS: {"lender"},
    INSURANCE: {"insurer"}, DATES: {"bank", "lender"},
}
_EVERY_LETTER = {"bank", "affidavit", "lender", "insurer"}
_FACTS = {  # what a tool must know first
    "route_account": {facts.WILL, facts.NOMINEE}, "check_demands": {facts.WILL, facts.NOMINEE},
    "heir_shares": {facts.WILL, facts.AGE}, "check_deadline": {facts.PAPERS},
    "check_readiness": {facts.WILL, facts.AGE, facts.NOMINEE, facts.PAPERS},
    "audit_loan": {facts.SIGNED}, "check_recovery_conduct": {facts.SIGNED}, "check_insurance": {facts.COVER},
    "what_if": {facts.WILL, facts.AGE, facts.NOMINEE, facts.SIGNED},
}


def clean_topics(given: object) -> frozenset[str]:
    """The parts the agent named, without unknown ones. Empty means no limit."""
    return frozenset(t for t in given if t in TOPICS) if isinstance(given, (list, tuple)) else frozenset()


def letter_kinds(topics: frozenset[str]) -> set[str]:
    """Which letters belong to the goal; every kind if the goal names no part that has letters."""
    return set().union(*(_LETTERS.get(t, set()) for t in topics)) or _EVERY_LETTER


def checks_before_letters(topics: frozenset[str], case: CaseFile) -> set[str]:
    """Tools that must succeed before letters are drafted."""
    kinds, needed = letter_kinds(topics), set()
    if kinds & {"bank", "affidavit"} and case.accounts:
        needed |= {"check_identity"} | ({"heir_shares"} if case.deceased.will == "none" else set())
    if "lender" in kinds and case.loans:
        needed |= {"audit_loan", "check_recovery_conduct"}
    if "insurer" in kinds and case.loans:
        needed.add("check_insurance")
    return needed


def allowed_tools(topics: frozenset[str], case: CaseFile) -> set[str] | None:
    """Tools that serve the goal, or None for no limit."""
    if not topics:
        return None
    allowed = _ALWAYS.union(*(_TOOLS[t] for t in topics))
    return allowed | checks_before_letters(topics, case) if LETTERS in topics else allowed


def facts_before(tool: str, topics: frozenset[str]) -> set[str]:
    """Kinds of fact a tool needs first."""
    if tool != "draft_letters":
        return _FACTS.get(tool, set())
    kinds = letter_kinds(topics)
    return ({facts.WILL, facts.AGE} | ({facts.NOMINEE, facts.PAPERS} if "bank" in kinds else set())
            | ({facts.SIGNED} if "lender" in kinds else set()) | ({facts.COVER} if "insurer" in kinds else set()))


def relevant_facts(topics: frozenset[str], case: CaseFile) -> set[str]:
    """Kinds of fact this goal can need."""
    tools = allowed_tools(topics, case) or {*_FACTS, "draft_letters"}
    return set().union(*(facts_before(tool, topics) for tool in tools))


def skipped_checks(topics: frozenset[str], case: CaseFile, done: set[tuple[str, str]]) -> list[str]:
    """Checks inside the goal that the case has facts for but the agent did not run. `done` holds (tool, account id)."""
    if WHAT_IF in topics:  # the comparison already covers every check
        return []
    notes, ran = [], {tool for tool, _ in done}
    if DEPOSITS in topics:
        for a in case.accounts:
            if a.claim and a.claim.documents_complete_on and ("check_deadline", a.account_id) not in done:
                notes.append(f"Not checked in this run: whether the bank is late on account {a.account_id}. See Claim Unlock.")
            if a.claim and a.claim.bank_demands and ("check_demands", a.account_id) not in done:
                notes.append(f"Not checked in this run: the papers the bank asked for on account {a.account_id}. See Claim Unlock.")
    if LOAN in topics:
        if "check_recovery_conduct" not in ran and any(x.recovery_events for x in case.loans):
            notes.append("Not checked in this run: the lender's calls, visits and threats. See Debt Shield.")
        if "check_insurance" not in ran and any(x.credit_life for x in case.loans):
            notes.append("Not checked in this run: the life cover on the loan. See Debt Shield.")
    return notes


def not_looked_at(topics: frozenset[str], case: CaseFile) -> list[str]:
    """Money matters on the case that this goal left out, so a narrow answer does not hide them."""
    if not topics or WHAT_IF in topics:
        return []
    notes = []
    if DEPOSITS not in topics and case.accounts:
        notes.append(f"Not checked for this goal: the claims on {rupees(estate_value(case))} in bank deposits.")
    if LOAN not in topics:
        notes += [f"Not checked for this goal: the {rupees(x.demand.total)} demand from {x.lender}." for x in case.loans]
    return notes

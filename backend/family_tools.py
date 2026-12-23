"""Small helpers for families: check a reply, check a recovery contact, and plan ahead. No AI is used."""
import logging
import re
from dataclasses import dataclass, field
from datetime import date, time

from backend import config, drafts, engine
from backend.schemas import CaseFile, CaseOutcome, RuleResult

logger = logging.getLogger(__name__)

# --- Reply checker -----------------------------------------------------------------

LENDER, BANK = "Lender", "Bank"


@dataclass(frozen=True)
class Point:
    """One thing the family's letter raised, and the words that would show the reply mentions it."""

    label: str
    pattern: str


@dataclass(frozen=True)
class PointResult:
    label: str
    sentences: list[str]

    @property
    def mentioned(self) -> bool:
        return bool(self.sentences)


_LENDER_POINTS = {
    "LOAN-01": Point("Who is liable, and that liability stops at the estate", r"liab|estate|heir|personal(?:ly)?"),
    "LOAN-03": Point("The charge that is not in the Key Facts Statement", r"charge|fee|key facts?|\bkfs\b"),
    "LOAN-04": Point("The credit-life insurance claim", r"insur|policy|cover"),
    "LOAN-05": Point("The recovery calls, visits or threats", r"\bcall|visit|agent|agency|harass|conduct"),
    "LOAN-06": Point("No contact during the bereavement", r"bereave|mourning|death in the family|\bcall|visit"),
}
_BANK_POINTS = {
    "DEP-06": Point("The extra documents the branch asked for", r"succession certificate|surety|document|probate"),
    "TAT-02": Point("The delay compensation", r"compensat|interest|bank rate"),
}
_BANK_ALWAYS = Point("The reason for the delay (RBI asks the bank to give it)", r"reason|delay|due to|because")
_WARNINGS = {
    "It talks about your personal liability": r"personally liable|your (?:personal )?liability|you are liable",
    "It mentions a succession certificate or surety": r"succession certificate|surety",
    "It mentions legal action": r"legal (?:action|proceeding)|court case|arbitration",
    "It sets a payment deadline": r"within \d+ (?:hours|days)|immediately pay|pay immediately",
}


def points_raised(case: CaseFile, outcome: CaseOutcome, institution: str, name: str) -> list[Point]:
    """What the family's letter to this bank or lender raised."""
    if institution == LENDER:
        found = {r.rule_id for r in outcome.results if r.facts_used.get("lender") == name}
        return [p for rule, p in _LENDER_POINTS.items() if rule in found]
    raised = [r for r in outcome.results if r.rule_id in _BANK_POINTS]
    found = {r.rule_id for a in case.accounts if a.bank_name == name for r in drafts.needs_letter(a, raised)}
    points = [p for rule, p in _BANK_POINTS.items() if rule in found]
    return [*points, _BANK_ALWAYS] if "TAT-02" in found else points


def institutions(case: CaseFile, outcome: CaseOutcome) -> list[tuple[str, str]]:
    """Lenders and banks the family has something to raise with."""
    found = [(LENDER, loan.lender) for loan in case.loans]
    found += [(BANK, name) for name in dict.fromkeys(a.bank_name for a in case.accounts)]
    return [(kind, name) for kind, name in found if points_raised(case, outcome, kind, name)]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def check_reply(text: str, points: list[Point]) -> tuple[list[PointResult], list[str]]:
    """Which points the reply mentions, with the sentences, and phrases that need care.

    It finds words; it does not judge whether the answer is right. The family reads each sentence and decides.
    """
    sentences = _sentences(text)
    results = [PointResult(p.label, [s for s in sentences if re.search(p.pattern, s, re.IGNORECASE)]) for p in points]
    warnings = [label for label, pattern in _WARNINGS.items() if re.search(pattern, text, re.IGNORECASE)]
    return results, warnings


def next_step_after_reply(outcome: CaseOutcome, name: str, replied_on: date) -> RuleResult | None:
    """Ombudsman dates when the family is not satisfied with the reply."""
    dates = outcome.ombudsman_for(name)
    if dates is None or replied_on < dates.facts_used["grievance_on"]:
        return None
    return engine.ombudsman_after_reply(dates.facts_used["grievance_on"], replied_on)


# --- Is this recovery contact genuine? -----------------------------------------------

@dataclass(frozen=True)
class Check:
    key: str
    question: str
    source: str  # paragraph of the RBI directions, or "" for our own safety advice


VISIT_CHECKS = [
    Check("id_card", "Did the agent show an identity card?", "para 100X"),
    Check("letter", "Did the agent carry an authorisation letter from the lender or agency?", "para 100X"),
    Check("notice", "Did the agent carry a copy of the lender's notice about the agency?", "para 100X"),
    Check("told_before", "Did the lender tell you the agency's details at least one day before the first visit?", "para 100L"),
]
COMMON_CHECKS = [Check("listed", "Is the agency on the list on the lender's own website?", "para 100K")]
RED_FLAGS = [
    Check("otp", "Did they ask for an OTP, PIN, password or remote access to your phone?", ""),
    Check("personal_account", "Did they ask you to pay into a person's account or UPI ID, not the lender's?", ""),
    Check("arrest", "Did they threaten arrest or the police over the loan?", ""),
]
YES, NO, NOT_SURE = "Yes", "No", "Not sure"


@dataclass(frozen=True)
class ContactVerdict:
    level: str  # stop, check or consistent
    message: str
    reasons: list[str] = field(default_factory=list)


def contact_checks(visit: bool) -> list[Check]:
    """Questions for a visit or a call."""
    return (VISIT_CHECKS if visit else []) + COMMON_CHECKS


def check_contact(visit: bool, on: date, at: time | None, answers: dict[str, str]) -> ContactVerdict:
    """Compare a recovery contact with RBI's rules (from 1 January 2027) and common fraud signs."""
    flags = [c.question for c in RED_FLAGS if answers.get(c.key) == YES]
    if flags:
        return ContactVerdict("stop", "Stop. Do not pay or share anything. Call the lender on the number in your loan papers.",
                              [f"Fraud sign: {q}" for q in flags])
    missing = [f"{c.question} ({c.source})" for c in contact_checks(visit) if answers.get(c.key) == NO]
    unsure = [f"{c.question} ({c.source})" for c in contact_checks(visit) if answers.get(c.key, NOT_SURE) == NOT_SURE]
    if at and engine.is_outside_call_hours(at):
        missing.append("Contact was outside 8 a.m. to 7 p.m.")
    note = "" if on >= config.NEW_RECOVERY_RULES_FROM else (
        " RBI's identity and notice rules start on 1 January 2027, so treat these as sensible checks for this date.")
    if missing:
        return ContactVerdict("check", "Do not pay yet. Confirm with the lender first." + note, missing + unsure)
    if unsure:
        return ContactVerdict("check", "Check these points before you pay or share anything." + note, unsure)
    return ContactVerdict("consistent", "This fits RBI's rules for recovery staff. It is not proof: still pay only through the "
                          "lender's own app, website or branch." + note)


# --- Plan ahead ----------------------------------------------------------------------

@dataclass(frozen=True)
class PlanItem:
    task: str
    why: str
    citation_ids: tuple[str, ...] = ()


PLAN_AHEAD = [
    PlanItem("Add or check the nominee on every bank account and deposit.",
             "The bank can pay a nominee without a succession certificate, indemnity or surety. The nominee holds the money for "
             "the heirs and does not become the owner.", ("RBI-DC25-NOM", "SC-TALWAR10")),
    PlanItem("Write one list of accounts, loans, policies and investments, and tell someone you trust where it is.",
             "Families often do not know what exists. This is our advice, not a legal rule."),
    PlanItem("Keep the Key Facts Statement of every loan.",
             "A charge that is not in it cannot be collected without explicit consent.", ("RBI-KFS",)),
    PlanItem("Tell your family who signed each loan.",
             "Someone who signed can be personally liable. An heir who did not sign is liable only up to the estate received.",
             ("CPC-50-2",)),
    PlanItem("Check if each loan has life cover, and note the policy number and insurer.",
             "The family can then claim it instead of being asked to pay. This is our advice, not a legal rule."),
    PlanItem("Use the same name and date of birth on your PAN and bank records.",
             "Different spellings can stop or slow a claim. This is our advice, not a legal rule."),
    PlanItem("Consider making a Will with a lawyer's help.",
             "If no one disputes it, a bank may act on a genuine Will without probate, at its discretion.", ("RBI-DC25-WILL",)),
]

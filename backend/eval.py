"""LexEval-20: answer legal questions the way the product does.

Gemini only reads the question into `QuestionFacts`; the rules engine decides; the answer is built
from engine results and the corpus. Expected answers are never used to write an answer.
"""
import json
import logging
import re
from dataclasses import replace
from datetime import date, time
from decimal import Decimal
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from backend import engine, llm
from backend.config import LEXEVAL_RESULTS_PATH, Settings
from backend.corpus import Citation, get_rules, unknown_citations
from backend.dated_values import legal_int, starts
from backend.schemas import Account, CaseFile, Charge, Claim, Deceased, Heir, Loan, LoanDemand, RecoveryEvent, RuleResult

logger = logging.getLogger(__name__)

Topic = Literal[
    "nominee_deposit", "deposit_no_nominee", "will", "dispute", "settlement_time", "delay_compensation", "locker",
    "heir_shares", "loan_liability", "loan_charge", "recovery_conduct", "ombudsman", "life_policy", "health_policy",
    "unsupported",
]
Grade = Literal["correct", "partial", "wrong"]


class HeirCount(BaseModel):
    relation: Literal["widow", "son", "daughter", "mother", "father", "brother", "sister", "other"]
    count: int = 1


class QuestionFacts(BaseModel):
    """Facts stated in a question. Anything not stated stays empty."""

    topic: Topic
    bank_type: Literal["commercial", "cooperative"] | None = None
    amount: int | None = Field(None, description="Rupees, digits only")
    within_threshold: bool | None = None
    demands: list[Literal["SUCCESSION_CERTIFICATE", "THIRD_PARTY_SURETY", "PROBATE", "INDEMNITY_BOND"]] = []
    heirs: list[HeirCount] = []
    religion: str | None = None
    deceased_gender: Literal["male", "female"] | None = None
    documents_complete_on: str | None = Field(None, description="YYYY-MM-DD")
    as_of: str | None = Field(None, description="YYYY-MM-DD, today's date in the question")
    bank_rate_percent: float | None = None
    days_late: int | None = None
    is_co_borrower_or_guarantor: bool | None = None
    charge_amount: int | None = None
    charge_in_kfs: bool | None = None
    charge_consented: bool | None = None
    contact_date: str | None = Field(None, description="YYYY-MM-DD")
    contact_time: str | None = Field(None, description="24-hour HH:MM")
    threats: list[Literal["WORKPLACE_THREAT", "PERSONAL_LIABILITY_CLAIM", "PAN_THREAT"]] = []
    complaint_to_institution_on: str | None = Field(None, description="YYYY-MM-DD, empty if not yet complained")
    policy_start: str | None = Field(None, description="YYYY-MM-DD")
    date_of_death: str | None = Field(None, description="YYYY-MM-DD")
    continuous_months: int | None = Field(None, description="Continuous health cover, in months")


class PlainAnswer(BaseModel):
    answer: str


class GradeResult(BaseModel):
    grade: Grade
    reason: str
    missed_points: list[str] = []


class LexEvalError(Exception):
    """Raised when a question cannot be read or answered."""


READ_PROMPT = """Read this Indian legal question and fill the form. Copy only facts stated in the question; leave the rest empty.
Do not answer it. Choose the one topic that matches what is being asked:
nominee_deposit (account has a nominee), deposit_no_nominee (which procedure or documents, no nominee), will, dispute,
settlement_time (how long a bank has), delay_compensation (interest for a late bank), locker, heir_shares (who inherits),
loan_liability (is a relative personally liable), loan_charge (a fee in a loan demand), recovery_conduct (agents' calls or
threats), ombudsman (complaining to the RBI Ombudsman), life_policy, health_policy, unsupported.
"""

PLAIN_LIMIT = "up to 150 words"
PLAIN_PROMPT = (f"Answer this question on Indian law in {PLAIN_LIMIT}. Be complete: give every condition, document, date "
                "and amount that matters. Name the legal source.\n")

GRADE_PROMPT = """Grade an answer to an Indian legal question. Be strict.
correct = every key point is present and nothing contradicts the expected answer.
partial = some key points are present and nothing important contradicts it.
wrong = no key point is present, or it contradicts the expected answer.
Extra correct detail is fine. Judge meaning, not wording. List the missed key points.
"""


# --- Reading the question ----------------------------------------------------

def pinned(settings: Settings) -> Settings:
    """Same settings with no fallback model, so every call uses the one named model."""
    return replace(settings, gemini_fallback_model=settings.gemini_model)


def read_question(question: str, settings: Settings) -> QuestionFacts:
    """Gemini fills the form from the question text alone."""
    return llm.generate(f"{READ_PROMPT}\nQUESTION:\n{question}", QuestionFacts, pinned(settings), lambda a: True)


def plain_answer(question: str, settings: Settings) -> str:
    """Closed-book baseline: the same model, no rules and no corpus."""
    answer = llm.generate(f"{PLAIN_PROMPT}\n{question}", PlainAnswer, pinned(settings), lambda a: bool(a.answer.strip()))
    return answer.answer


def grade_answer(question: dict, answer: str, settings: Settings) -> GradeResult:
    """Gemini grades one answer without being told which system wrote it."""
    prompt = (f"{GRADE_PROMPT}\nQUESTION: {question['question']}\nEXPECTED: {question['expected_answer']}\n"
              f"KEY POINTS: {json.dumps(question['key_points'], ensure_ascii=False)}\nANSWER: {answer}")
    return llm.generate(prompt, GradeResult, pinned(settings), lambda a: True)


# --- Typed facts to engine results --------------------------------------------

def _date(value: str | None, default: date | None = None) -> date | None:
    try:
        return date.fromisoformat(value) if value else default
    except ValueError:
        logger.warning("Unreadable date %r", value)
        return default


def _account(f: QuestionFacts, nominee: str | None = None, amount: int | None = None) -> Account:
    bank = f.bank_type or "commercial"
    done = _date(f.documents_complete_on)
    on = max(done or _date(f.as_of, date.today()), starts("settlement_days"))
    value = amount or f.amount or legal_int(f"simplified_limit_{'commercial' if bank == 'commercial' else 'cooperative'}", on)
    return Account(
        account_id="Q", bank_name="Bank", bank_type=bank, amount=value, nominee=nominee, name_on_record="X",
        pan_on_record="X", dob_on_record=date(1970, 1, 1),
        claim=Claim(documents_complete_on=done, bank_demands=list(f.demands)),
    )


def _case(f: QuestionFacts, accounts: list[Account], will: str = "none", dispute: bool = False) -> CaseFile:
    heirs = [Heir(name=h.relation.title() if h.count == 1 else f"{h.relation.title()} {chr(64 + i)}",
                  relation=h.relation, age=40)
             for h in f.heirs for i in range(1, h.count + 1)]
    return CaseFile(
        case_id="question", title="Question", disclaimer="", as_of_date=_date(f.as_of, date.today()),
        deceased=Deceased(name="X", dob=date(1970, 1, 1), pan="X", date_of_death=_date(f.date_of_death, date(2026, 1, 1)),
                          religion=f.religion or "Hindu", gender=f.deceased_gender or "male", will=will),
        heirs=heirs, dispute_among_heirs=dispute, accounts=accounts,
    )


def _lookup(rule_id: str, citation_id: str) -> list[RuleResult]:
    """No facts to apply: the rule itself is the answer (added from the corpus when the answer is written)."""
    return [RuleResult(rule_id=rule_id, issue="", citation_ids=[citation_id], conclusion="")]


def _deposit(f: QuestionFacts) -> list[RuleResult]:
    account = _account(f)
    route = engine.route_deposit(account, _case(f, [account]))
    flag = engine.flag_unlawful_demands(account, route)
    return [route, flag] if flag else [route]


def _nominee(f: QuestionFacts) -> list[RuleResult]:
    account = _account(f, nominee="The nominee")
    route = engine.route_deposit(account, _case(f, [account]))
    flag = engine.flag_unlawful_demands(account, route)
    return [route, flag] if flag else [route]


def _will(f: QuestionFacts) -> list[RuleResult]:
    account = _account(f)
    return [engine.route_deposit(account, _case(f, [account], will="uncontested"))]


def _dispute(f: QuestionFacts) -> list[RuleResult]:
    account = _account(f)
    return [engine.route_deposit(account, _case(f, [account], dispute=True))]


def _delay(f: QuestionFacts, bank_rate: Decimal | None) -> list[RuleResult]:
    if not _date(f.documents_complete_on):
        return _lookup("TAT-02", "RBI-DC25-COMP")
    rate = Decimal(str(f.bank_rate_percent)) if f.bank_rate_percent else bank_rate
    return [engine.settlement_deadline(_account(f), _date(f.as_of, date.today()), rate)]


def _locker(f: QuestionFacts) -> list[RuleResult]:
    return [engine.locker_penalty(f.days_late)] if f.days_late else _lookup("TAT-03", "RBI-DC25-LOCK")


def _loan(f: QuestionFacts) -> Loan:
    charge = Charge(code="Q", label="Charge", amount=f.charge_amount or 0, explicit_consent=bool(f.charge_consented))
    charges = [charge] if f.topic == "loan_charge" else []
    principal = f.amount or 0
    total = principal + sum(c.amount for c in charges)
    events = [RecoveryEvent(kind=k, on=_date(f.contact_date, date.today()), description=k) for k in f.threats]
    if f.contact_time:
        try:
            at = time.fromisoformat(f.contact_time)
            events.append(RecoveryEvent(kind="CALL", on=_date(f.contact_date, date.today()), at=at, description="Call"))
        except ValueError:
            logger.warning("Unreadable time %r", f.contact_time)
    return Loan(
        lender="Lender", sanctioned_on=date(2025, 1, 1), sanctioned_amount=1,
        kfs_charge_codes=["Q"] if f.charge_in_kfs else [], co_borrowers=["Heir"] if f.is_co_borrower_or_guarantor else [],
        demand=LoanDemand(notice_date=date(2026, 1, 1), demanded_from="Heir", total=total, principal=principal,
                          interest=0, charges=charges), recovery_events=events,
    )


def _life(f: QuestionFacts) -> list[RuleResult]:
    start, death = _date(f.policy_start), _date(f.date_of_death)
    return [engine.section45_check(start, death)] if start and death else _lookup("INS-01", "INS-45")


def _health(f: QuestionFacts) -> list[RuleResult]:
    return [engine.health_moratorium(f.continuous_months)] if f.continuous_months else _lookup("INS-04", "IRDAI-HLT24")


def engine_results(f: QuestionFacts, bank_rate: Decimal | None) -> list[RuleResult]:
    """Run the engine rules for the topic."""
    solvers: dict[str, Callable[[], list[RuleResult | None]]] = {
        "deposit_no_nominee": lambda: _deposit(f),
        "nominee_deposit": lambda: _nominee(f),
        "will": lambda: _will(f),
        "dispute": lambda: _dispute(f),
        "settlement_time": lambda: _lookup("TAT-01", "RBI-DC25-TAT"),
        "delay_compensation": lambda: _delay(f, bank_rate),
        "locker": lambda: _locker(f),
        "heir_shares": lambda: [engine.heir_shares(_case(f, []))],
        "loan_liability": lambda: [engine.heir_liability(_loan(f))],
        "loan_charge": lambda: [engine.flag_unlisted_charges(_loan(f))],
        "recovery_conduct": lambda: [engine.recovery_conduct(_loan(f))],
        "ombudsman": lambda: [engine.ombudsman_dates(
            _date(f.complaint_to_institution_on) or _date(f.as_of, date.today()))],
        "life_policy": lambda: _life(f),
        "health_policy": lambda: _health(f),
    }
    if f.topic not in solvers:
        raise LexEvalError("This question is outside the engine's scope.")
    results = [r for r in solvers[f.topic]() if r]
    if not results:
        raise LexEvalError("The engine found nothing to report on these facts.")
    return results


# --- Writing the answer --------------------------------------------------------

_LISTS = {"prescribed_documents": "Documents", "unlawful_demands": "Unlawful demands", "breaches": "Breaches"}


def _tidy(text: str) -> str:
    """Remove amounts the question did not give (they reach the engine as zero)."""
    text = text.replace(" for ₹0?", "?").replace(", up to ₹0", "")
    return re.sub(r"Up to ₹0 is payable only from the estate\.", "", text).strip()


def _answer_part(result: RuleResult, corpus: dict[str, Citation]) -> str:
    """One result in words: conclusion, lists, next step, and the summary (or text) of each cited rule."""
    lists = [f"{label}: {', '.join(v.replace('_', ' ').lower() for v in result.outputs[key])}."
             for key, label in _LISTS.items() if result.outputs.get(key)]
    rules = get_rules(result.citation_ids, corpus)
    if result.conclusion:
        law = [f"{r.citation_id}: {r.plain_summary}" for r in rules if r.plain_summary]
    else:
        law = [f"{r.citation_id}: {r.verbatim_text or r.plain_summary}" for r in rules]
    return " ".join(filter(None, [_tidy(result.conclusion), *lists, result.action_required, *law]))


def solve_lexeval_question(facts: QuestionFacts, bank_rate: Decimal | None, corpus: dict[str, Citation]) -> dict:
    """Answer from typed facts, with rule and citations. Raises LexEvalError if out of scope."""
    results = engine_results(facts, bank_rate)
    citations = list(dict.fromkeys(c for r in results for c in r.citation_ids))
    return {
        "answer": " ".join(_answer_part(r, corpus) for r in results),
        "rule_id": results[0].rule_id,
        "citation_ids": citations,
        "citations_valid": bool(citations) and unknown_citations(citations, corpus) == [],
    }


# --- Results ---------------------------------------------------------------------

def tally(rows: list[dict], prefix: str) -> dict:
    """Counts and score for one system. Failed calls are errors, never wrong answers."""
    grades = [r[f"{prefix}_grade"] for r in rows]
    counts = {g: grades.count(g) for g in ("correct", "partial", "wrong", "error")}
    graded = len(grades) - counts["error"]
    return {**counts, "score_pct": round(100 * counts["correct"] / graded, 1) if graded else 0.0}


def summarise(rows: list[dict]) -> dict:
    """Scorecard for both systems."""
    lex = tally(rows, "lexlegatum")
    answered = [r for r in rows if r["lexlegatum_grade"] != "error"]
    valid = sum(bool(r["lexlegatum_citations_valid"]) for r in answered)
    lex["valid_citations_pct"] = round(100 * valid / len(answered), 1) if answered else 0.0
    return {"plain_llm": tally(rows, "plain_llm"), "lexlegatum": lex}


def load_lexeval_results(path: Path = LEXEVAL_RESULTS_PATH) -> dict | None:
    """Saved results, or None if missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if data["results"] and data["summary"]["plain_llm"] and data["summary"]["lexlegatum"] else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("LexEval results unavailable: %s", type(exc).__name__)
        return None

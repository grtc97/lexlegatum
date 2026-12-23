"""What if one fact were different? The rules engine solves the case twice and the two results are compared. No AI."""
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal

from backend import drafts, engine, sheets
from backend.corpus import Citation
from backend.schemas import CaseFile, CaseOutcome, Loan, RuleResult, WillStatus

logger = logging.getLogger(__name__)

LATER_DAYS = 30
GOES_ON = "Can the case go on without a human?"
_ABSENT = {"HEIR-01": "Not worked out here: the Will decides", "DEP-06": "Not worked out for this route"}
_NOT_YET = "Not worked out, because the case is stopped"
_SAME_QUESTION = {"LOAN-02": "LOAN-01", "TAT-02": "TAT-01", "INS-02": "INS-01", "HEIR-02": "HEIR-01", "DATE-01": "DEP-01",
                  **{f"DEP-0{n}": "DEP-01" for n in (2, 3, 4, 5, 7)}}


@dataclass(frozen=True)
class Change:
    """One different fact. `label` completes the sentence "What if ...?"."""

    key: str
    label: str
    make: Callable[[CaseFile], CaseFile]


@dataclass(frozen=True)
class Row:
    """One question whose answer changes."""

    question: str
    now: str
    then: str


@dataclass(frozen=True)
class Comparison:
    """What the change does. `results` are the engine's results for the imagined case."""

    label: str
    rows: list[Row]
    needs_human: bool
    results: list[RuleResult] = field(default_factory=list)


# --- The changes -----------------------------------------------------------------

def _with_will(will: WillStatus) -> Callable[[CaseFile], CaseFile]:
    def make(case: CaseFile) -> CaseFile:
        # If the dispute was about the Will, it ends when nobody contests the Will.
        ends = case.deceased.will == WillStatus.CONTESTED
        update = {"dispute_among_heirs": False, "dispute_note": ""} if ends else {}
        return case.model_copy(update={"deceased": case.deceased.model_copy(update={"will": will}), **update})
    return make


def _with_loan(lender: str, **update: object) -> Callable[[CaseFile], CaseFile]:
    def make(case: CaseFile) -> CaseFile:
        loans = [x.model_copy(update=update) if x.lender == lender else x for x in case.loans]
        return case.model_copy(update={"loan": loans[0], "other_loans": loans[1:]})
    return make


def _with_nominee(account_id: str, nominee: str | None) -> Callable[[CaseFile], CaseFile]:
    return lambda case: case.model_copy(update={"accounts": [
        a.model_copy(update={"nominee": nominee}) if a.account_id == account_id else a for a in case.accounts]})


def _will_changes(case: CaseFile) -> list[Change]:
    labels = {WillStatus.NONE: "there were no Will", WillStatus.UNCONTESTED: "there were a Will that everyone accepted",
              WillStatus.CONTESTED: "there were a Will that someone disputed"}
    changes = [Change(f"will_{w}", label, _with_will(w)) for w, label in labels.items() if w != case.deceased.will]
    if case.deceased.will == WillStatus.CONTESTED:
        return changes  # the case stays stopped whether or not the heirs agree
    disagree = not case.dispute_among_heirs
    return changes + [Change("dispute", "the heirs disagreed about the money" if disagree else "the heirs agreed",
                             lambda c: c.model_copy(update={"dispute_among_heirs": disagree, "dispute_note": ""}))]


def _loan_changes(number: int, loan: Loan) -> list[Change]:
    person, signed = loan.demand.demanded_from, loan.demand.demanded_from in loan.co_borrowers + loan.guarantors
    others = {k: [n for n in getattr(loan, k) if n != person] for k in ("co_borrowers", "guarantors")}
    now_signed = _with_loan(loan.lender, **(others if signed else {"co_borrowers": [*loan.co_borrowers, person]}))
    changes = [Change(f"signed_{number}", f"{person} had {'not ' if signed else ''}signed the {loan.lender} loan", now_signed)]
    if engine.flag_unlisted_charges(loan):
        codes = [c.code for c in loan.demand.charges]
        changes.append(Change(f"listed_{number}", f"every {loan.lender} charge were in the Key Facts Statement",
                              _with_loan(loan.lender, kfs_charge_codes=[*loan.kfs_charge_codes, *codes])))
    if loan.credit_life:
        changes.append(Change(f"no_cover_{number}", f"the {loan.lender} loan had no life cover",
                              _with_loan(loan.lender, credit_life=None)))
    return changes


def _account_changes(case: CaseFile) -> list[Change]:
    changes = []
    person = case.applicant or (case.heirs[0].name if case.heirs else "")
    for account in case.accounts:
        if account.nominee:
            changes.append(Change(f"nominee_{account.account_id}", f"account {account.account_id} had no nominee",
                                  _with_nominee(account.account_id, None)))
        elif person:
            changes.append(Change(f"nominee_{account.account_id}", f"{person} were the nominee on account {account.account_id}",
                                  _with_nominee(account.account_id, person)))
    if any(a.claim and a.claim.documents_complete_on and not a.claim.settled_on for a in case.accounts):
        changes.append(Change("later", f"{LATER_DAYS} more days passed and nothing was paid or sent",
                              lambda c: c.model_copy(update={"as_of_date": c.as_of_date + timedelta(days=LATER_DAYS)})))
    return changes


def changes(case: CaseFile) -> dict[str, Change]:
    """Every fact that can be changed on this case, by key."""
    found = [c for n, loan in enumerate(case.loans, start=1) for c in _loan_changes(n, loan)]
    return {c.key: c for c in [*found, *_account_changes(case), *_will_changes(case)]}


# --- The comparison ----------------------------------------------------------------

def _by_question(outcome: CaseOutcome) -> dict[tuple, RuleResult]:
    """Results by the question they answer, so "not liable" and "liable" line up."""
    return {(_SAME_QUESTION.get(r.rule_id, r.rule_id), *(r.facts_used.get(k) for k in ("account_id", "lender", "institution"))): r
            for r in outcome.results}


def _named(result: RuleResult, several: bool) -> str:
    lender = result.facts_used.get("lender")
    return f"{lender}: {result.issue}" if several and lender else result.issue


def _money_left(case: CaseFile, outcome: CaseOutcome) -> str:
    sheet = sheets.balance_sheet(case, outcome)
    return next((amount for item, amount, _ in sheets.balance_rows(sheet) if item == "Left for the heirs"), "") if sheet else ""


def _letters(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> str:
    return "; ".join(x.label for x in drafts.build_letters(case, outcome, corpus)) or "None"


def _stopped(outcome: CaseOutcome) -> str:
    return "No. " + outcome.get("HITL-01").conclusion.partition("Drafting has stopped: ")[2]


def compare(case: CaseFile, change: Change, corpus: dict[str, Citation], bank_rate: Decimal | None = None) -> Comparison:
    """Solve the case as it is and with the change, and list every answer that differs."""
    other = change.make(case)
    now, then = engine.run_case(case, bank_rate), engine.run_case(other, bank_rate)
    several, old, new = len(case.loans) > 1, _by_question(now), _by_question(then)
    if then.hitl:  # a stopped case has no other results to compare
        rows = [] if now.hitl else [Row(GOES_ON, "Yes", _stopped(then))]
        return Comparison(change.label, rows, True, then.results)
    if now.hitl:
        rows = [Row(GOES_ON, _stopped(now), "Yes"), *(Row(_named(r, several), _NOT_YET, r.conclusion) for r in then.results)]
        return Comparison(change.label, rows, False, then.results)
    rows = [Row(_named(new.get(key) or old[key], several), *(
        found[key].conclusion if key in found else _ABSENT.get(key[0], "Does not arise") for found in (old, new)))
        for key in dict.fromkeys([*old, *new])]
    rows += [Row("What is left for the heirs?", _money_left(case, now), _money_left(other, then)),
             Row("Which letters are needed?", _letters(case, now, corpus), _letters(other, then, corpus))]
    return Comparison(change.label, [r for r in rows if r.now != r.then], False, then.results)

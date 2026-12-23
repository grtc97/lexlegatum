"""Facts the family may not know yet: what to ask, how to find out, and what the answer changes.

The questions and their answers are fixed here, so a question always matches the fact it settles. The agent only chooses
when to ask. A case names its open facts in `not_sure`: "will", "age_<heir>", "nominee_<account>", "co_borrower" (the first
loan), "co_borrower_<lender>" (the others), "cover_<lender>" and "papers_<account>".
"""
import logging
from dataclasses import dataclass
from datetime import date

from backend.engine import ALL_PAPERS
from backend.schemas import Account, CaseFile, Loan

logger = logging.getLogger(__name__)

YES, NO, UNSURE = "yes", "no", "unsure"
WILL, AGE, NOMINEE, SIGNED, COVER, PAPERS = "will", "age", "nominee", "co_borrower", "cover", "papers"
NO_NOMINEE = "none"


@dataclass(frozen=True)
class Question:
    """One question for the family. `reminder` is shown for as long as the fact is not known.

    With `days` (first, last) the family can also answer with a date in that range, written as YYYY-MM-DD.
    """

    fact: str
    text: str
    options: dict[str, str]
    hint: str
    reminder: str
    days: tuple[date, date] | None = None

    def label(self, answer: str) -> str:
        """The answer in words; ValueError if the question does not accept it."""
        if answer in self.options:
            return self.options[answer]
        given = date.fromisoformat(answer) if self.days else None
        if given is None or not self.days[0] <= given <= self.days[1]:
            raise ValueError("not an answer to this question")
        return f"{given:%d %b %Y}"


def kind(fact: str) -> str:
    """The kind of fact: one of WILL, AGE, NOMINEE, SIGNED, COVER or PAPERS."""
    return SIGNED if fact.startswith(SIGNED) else fact.partition("_")[0]


def signed_fact(case: CaseFile, loan: Loan) -> str:
    """Name of the "who signed" fact for one loan."""
    return SIGNED if loan.lender == case.loans[0].lender else f"{SIGNED}_{loan.lender}"


def _will_question(case: CaseFile) -> Question:
    return Question(
        WILL, f"Did {case.deceased.name} leave a Will?",
        {"none": "No Will", "uncontested": "Yes, and everyone accepts it", "contested": "Yes, and someone disputes it",
         UNSURE: "Not sure"},
        "Look among the person's papers. Ask the family, the bank and any lawyer who helped before.",
        "You were not sure about a Will. The results here assume there is none. Ask the family, the bank and any lawyer who "
        "helped before.")


def _age_question(name: str) -> Question:
    return Question(
        f"{AGE}_{name}", f"Is {name} 18 or older?", {YES: "Yes, 18 or older", NO: "No, under 18", UNSURE: "Not sure"},
        "A birth certificate, school record or Aadhaar card shows the date of birth.",
        f"Find out if {name} is 18 or older. A child's share needs a person to handle it, so the case stops until this is known.")


def _nominee_question(case: CaseFile, account_id: str, bank: str) -> Question:
    names = {h.name: f"Yes, {h.name}" for h in case.heirs}
    return Question(
        f"{NOMINEE}_{account_id}", f"Does account {account_id} at {bank} have a nominee?",
        {NO_NOMINEE: "No nominee", **names, UNSURE: "Not sure, or someone else"},
        "The passbook or fixed deposit receipt often says so. The branch can also tell you.",
        f"Ask the bank if account {account_id} ({bank}) has a nominee. With a nominee, the bank follows a simpler route.")


def _signed_question(case: CaseFile, loan: Loan) -> Question:
    person = loan.demand.demanded_from
    return Question(
        signed_fact(case, loan), f"Did {person} sign the {loan.lender} loan, as co-borrower or guarantor?",
        {NO: "No, did not sign", YES: "Yes, signed", UNSURE: "Not sure"},
        "The loan agreement names every co-borrower and guarantor. Ask the lender for a copy.",
        f"Check the {loan.lender} loan agreement. If {person} signed it, {person} can be personally liable, and the result and "
        "the letter change.")


def _cover_question(loan: Loan) -> Question:
    return Question(
        f"{COVER}_{loan.lender}", f"Does the {loan.lender} loan have life insurance (loan cover)?",
        {NO: "No cover", YES: "Yes, there is cover", UNSURE: "Not sure"},
        "Look for an insurance premium in the loan papers, or an email or SMS from an insurer.",
        f"Ask {loan.lender} in writing if the loan has life cover. If it does, claim it.")


def _papers_question(case: CaseFile, account: Account) -> Question:
    name = f"account {account.account_id}"
    return Question(
        f"{PAPERS}_{account.account_id}", f"On what date did {account.bank_name} have every paper it needs for {name}?",
        {NO: "It still needs papers", UNSURE: "Not sure"},
        "Look for a stamped receipt from the branch, or an email or SMS from the bank. The bank's time limit runs from the day "
        "it had the last paper.",
        f"Ask {account.bank_name} in writing if it has every paper for {name}, and since what date. Until then, nobody can say "
        "if the bank is late.", days=(case.deceased.date_of_death, case.as_of_date))


def _question(case: CaseFile, fact: str) -> Question | None:
    """The question for one fact, or None if the case has no such person, account or loan."""
    group, target = kind(fact), fact.partition("_")[2]
    if group == WILL:
        return _will_question(case)
    if group == AGE and any(h.name == target for h in case.heirs):
        return _age_question(target)
    if group == NOMINEE:
        return next((_nominee_question(case, a.account_id, a.bank_name) for a in case.accounts if a.account_id == target), None)
    if group == SIGNED:
        return next((_signed_question(case, x) for x in case.loans if signed_fact(case, x) == fact), None)
    if group == COVER:
        return next((_cover_question(x) for x in case.loans if x.lender == target), None)
    if group == PAPERS:  # only for a claim that is under way and has no date yet
        return next((_papers_question(case, a) for a in case.accounts if a.account_id == target and a.claim
                     and not a.claim.documents_complete_on and not a.claim.settled_on), None)
    return None


def questions(case: CaseFile) -> dict[str, Question]:
    """Every open question on the case, by fact."""
    found = {fact: _question(case, fact) for fact in case.not_sure}
    if not all(found.values()):
        logger.warning("Case %s lists an open fact that does not match it", case.case_id)
    return {fact: q for fact, q in found.items() if q}


def _settle(case: CaseFile, fact: str, answer: str) -> CaseFile:
    """The case with one answer applied."""
    group, target = kind(fact), fact.partition("_")[2]
    if group == WILL:
        return case.model_copy(update={"deceased": case.deceased.model_copy(update={"will": answer})})
    if group == AGE:
        return case.model_copy(update={"heirs": [
            h.model_copy(update={"adult": answer == YES}) if h.name == target else h for h in case.heirs]})
    if group == NOMINEE:
        nominee = None if answer == NO_NOMINEE else answer
        return case.model_copy(update={"accounts": [
            a.model_copy(update={"nominee": nominee}) if a.account_id == target else a for a in case.accounts]})
    if group == SIGNED:
        loan = next(x for x in case.loans if signed_fact(case, x) == fact)
        return case.with_co_borrower(loan.demand.demanded_from, answer == YES, loan.lender)
    if group == PAPERS and answer != NO:
        filed = {"documents_complete_on": date.fromisoformat(answer), "documents_submitted": list(ALL_PAPERS)}
        return case.model_copy(update={"accounts": [
            a.model_copy(update={"claim": a.claim.model_copy(update=filed)}) if a.account_id == target else a
            for a in case.accounts]})
    return case  # papers still missing leave the claim as it is; cover without its policy details changes no figure; `open_points` says what to do


def apply(case: CaseFile, answers: dict[str, str]) -> CaseFile:
    """The case with every answer applied. "Not sure" leaves a fact open."""
    known = questions(case)
    for fact, answer in answers.items():
        if fact in known and answer != UNSURE:
            case = _settle(case, fact, answer)
            case = case.model_copy(update={"not_sure": [f for f in case.not_sure if f != fact]})
    return case


def open_points(case: CaseFile, answers: dict[str, str] | None = None) -> list[str]:
    """What the family still has to find out."""
    notes = []
    for fact, question in questions(case).items():
        answer = (answers or {}).get(fact, UNSURE)
        if answer == UNSURE:
            notes.append(question.reminder)
        elif kind(fact) == COVER and answer == YES:
            notes.append(cover_note(fact.partition("_")[2]))
        elif kind(fact) == PAPERS and answer == NO:
            notes.append(f"Ask the bank in writing which papers it still needs for account {fact.partition('_')[2]}. Its time "
                         "limit starts only when it has them all.")
    return notes


def cover_note(lender: str) -> str:
    """What to do when there is cover but its details are not on the case."""
    return (f"You said the {lender} loan has life cover, but the policy details are missing, so the claim is not worked out here. "
            "Ask the lender in writing for the insurer's name, policy number and start date, then add them to your case.")

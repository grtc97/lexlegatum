"""Turn a family's form answers into a case file, or say in plain words what is missing.

Answers are plain dictionaries, so this module knows nothing about the screen. Personal answers are never logged.
"""
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from backend import config
from backend.engine import ALL_PAPERS, CLASS_I_IN_SCOPE, NOT_CLASS_I, rupees
from backend.family_facts import AGE, COVER, NO, NOMINEE, PAPERS, SIGNED, UNSURE, WILL, YES, open_points
from backend.schemas import (
    Account, CaseFile, Charge, Claim, CreditLife, Deceased, Heir, Loan, LoanDemand, RecoveryEvent,
)

logger = logging.getLogger(__name__)

OWN_CASE_ID = "own-case"
TRIAL_TITLE = "Trial version."
TRIAL_TEXT = ("No lawyer has checked the legal rules in this app yet. Before you act on a result or send a letter, ask a lawyer "
              "or your free legal aid office.")
YES_NO = {YES: "Yes", NO: "No"}
YES_NO_UNSURE = {**YES_NO, UNSURE: "Not sure"}

RELIGIONS = ["Hindu", "Muslim", "Christian", "Sikh", "Buddhist", "Jain", "Parsi", "Other"]
GENDERS = {"male": "Male", "female": "Female", "other": "Other"}
WILLS = {"none": "No Will", "uncontested": "Yes, and everyone accepts it", "contested": "Yes, and someone disputes it",
         UNSURE: "Not sure"}
RELATIONS = {
    "widow": "Wife", "husband": "Husband", "son": "Son", "daughter": "Daughter", "mother": "Mother", "father": "Father",
    "brother": "Brother", "sister": "Sister",
    "grandchild": "Child or widow of a son or daughter who died earlier", "other": "Another relative",
}
BANK_TYPES = {"commercial": "Commercial or other bank", "cooperative": "Co-operative bank"}
STAGES = {
    "not_filed": "We have not claimed yet",
    "incomplete": "We claimed, but the bank still needs papers",
    UNSURE: "We gave papers, but are not sure the bank has them all",
    "complete": "The bank has all the papers",
    "paid": "The bank has paid",
}
DEMANDS = {
    "SUCCESSION_CERTIFICATE": "Succession certificate", "THIRD_PARTY_SURETY": "Surety (guarantee) from another person",
    "PROBATE": "Probate of the Will", "LETTER_OF_ADMINISTRATION": "Letter of administration",
}
EVENTS = {
    "CALL": "Phone call", "VISIT": "Visit", "WORKPLACE_THREAT": "Threat to visit our home or workplace",
    "PERSONAL_LIABILITY_CLAIM": "Said a family member must pay from own money",
    "PAN_THREAT": "Threat to report the family's PAN",
}

# The form never asks for the PAN. Letters show this gap, to be filled in by hand.
PAN_GAP = "[PAN]"
_NAME = re.compile(r"[^\W_][\w .,'’&()/-]*")
_MAX_NAME = 80


@dataclass(frozen=True)
class Built:
    """The case, or what must be corrected first. `reminders` are answers the family was not sure about."""

    case: CaseFile | None
    problems: list[str] = field(default_factory=list)
    reminders: list[str] = field(default_factory=list)


def today_in_india() -> date:
    """Today's date in India, wherever the server runs."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


# --- Small checks --------------------------------------------------------------------

def clean(text: str | None) -> str:
    """Trim a typed name and collapse spaces."""
    return " ".join((text or "").split())


def is_plain_name(value: str) -> bool:
    """True for letters, numbers and simple punctuation within the length limit."""
    name = clean(value)
    return len(name) <= _MAX_NAME and bool(_NAME.fullmatch(name))


def _name_problem(value: str | None, what: str) -> list[str]:
    if not clean(value):
        return [f"Enter {what}."]
    if not is_plain_name(value):
        return [f"Check {what}: use letters, numbers and simple punctuation only, up to {_MAX_NAME} characters."]
    return []


def _date_problem(value: date | None, what: str, earliest: date | None, today: date, after: str = "") -> list[str]:
    if value is None:
        return [f"Enter {what}."]
    if value > today:
        return [f"Check {what}: it is in the future."]
    if earliest and value < earliest:
        return [f"Check {what}: it is before {after}."]
    return []


def _choice_problem(value: object, options: dict | list, what: str) -> list[str]:
    return [] if value in options else [f"Choose {what}."]


def _amount_problem(value: int | None, what: str, minimum: int = 1) -> list[str]:
    return [] if value is not None and value >= minimum else [f"Enter {what}."]


def _repeated(names: list[str]) -> bool:
    lowered = [n.casefold() for n in names if n]
    return len(set(lowered)) != len(lowered)


# --- What is missing, step by step -------------------------------------------------------

def check_person(a: dict, today: date) -> list[str]:
    """Step 1: the person who died."""
    problems = _name_problem(a.get("name"), "the full name of the person who died")
    problems += _date_problem(a.get("dob"), "the date of birth", None, today)
    problems += _date_problem(a.get("died"), "the date of death", a.get("dob"), today, "the date of birth")
    problems += _choice_problem(a.get("religion"), RELIGIONS, "the religion")
    problems += _choice_problem(a.get("gender"), GENDERS, "the gender")
    problems += _choice_problem(a.get("will"), WILLS, "whether there is a Will")
    if clean(a.get("place")):
        problems += _name_problem(a["place"], "the district of death")
    return problems


def check_family(a: dict, today: date) -> list[str]:
    """Step 2: the relatives. Shares are only right if every close relative is listed."""
    heirs = a.get("heirs", [])
    if not heirs:
        return ["Add at least one family member."]
    problems = []
    for number, heir in enumerate(heirs, start=1):
        problems += _name_problem(heir.get("name"), f"the name of family member {number}")
        problems += _choice_problem(heir.get("relation"), RELATIONS, f"how family member {number} is related")
        if heir.get("age") is None and heir.get("adult") not in YES_NO_UNSURE:
            problems.append(f"Enter the age of family member {number}, or choose if the person is 18 or older.")
        elif heir.get("age") is not None and not 0 <= heir["age"] <= 120:
            problems.append(f"Check the age of family member {number}.")
    names = [clean(h.get("name")) for h in heirs]
    if _repeated(names):
        problems.append("Two family members have the same name. Add a surname or initial to tell them apart.")
    for relation, label in (("mother", "mother"), ("father", "father"), ("husband", "husband")):
        if sum(h.get("relation") == relation for h in heirs) > 1:
            problems.append(f"More than one {label} is listed. Check the relations.")
    applicant = next((h for h in heirs if clean(h.get("name")) == clean(a.get("applicant"))), None)
    if applicant is None or not clean(a.get("applicant")):
        problems.append("Choose who will sign the letters.")
    elif not (applicant.get("adult") == YES if applicant.get("age") is None else applicant["age"] >= 18):
        problems.append("The person who signs the letters must be 18 or older.")
    elif applicant.get("relation") in NOT_CLASS_I and any(h.get("relation") in CLASS_I_IN_SCOPE for h in heirs):
        problems.append("The letters must be signed by someone who inherits: the wife, a son, a daughter or the mother.")
    problems += _choice_problem(a.get("dispute"), YES_NO, "whether anyone disagrees about the money")
    if not a.get("all_listed"):
        problems.append("Confirm that every close relative is listed. The shares are wrong if someone is left out.")
    return problems


def _claim_problems(account: dict, label: str, died: date | None, today: date) -> list[str]:
    stage = account.get("stage")
    if stage not in STAGES:
        return [f"Choose how far the claim has gone for {label}."]
    problems = []
    if stage in {"complete", "paid"}:
        problems += _date_problem(account.get("complete_on"), f"the date the bank had all papers for {label}", died, today,
                                  "the date of death")
    if stage in {"complete", "paid", UNSURE}:
        problems += _choice_problem(account.get("our_delay"), YES_NO, f"whether the family caused a delay for {label}")
    if stage == "paid":
        problems += _date_problem(account.get("paid_on"), f"the date the bank paid for {label}", account.get("complete_on"),
                                  today, "the day the bank had all papers")
    if account.get("complained") == YES:
        problems += _date_problem(account.get("complained_on"), f"the date of your complaint about {label}", died, today,
                                  "the date of death")
    return problems + _choice_problem(account.get("complained"), YES_NO, f"whether you have complained about {label}")


def check_accounts(a: dict, today: date) -> list[str]:
    """Step 3: the bank accounts. None is allowed if there is a loan."""
    problems = []
    for number, account in enumerate(a.get("accounts", [])):
        label = f"account {account_id(number)}"
        problems += _name_problem(account.get("bank"), f"the bank's name for {label}")
        problems += _choice_problem(account.get("type"), BANK_TYPES, f"the type of bank for {label}")
        problems += _amount_problem(account.get("amount"), f"the balance of {label}")
        problems += _name_problem(account.get("name_on_record"), f"the name on the bank's record for {label}")
        problems += _choice_problem(account.get("records_match"), YES_NO_UNSURE,
                                    f"whether the PAN and date of birth match for {label}")
        problems += _choice_problem(account.get("has_nominee"), YES_NO_UNSURE, f"whether {label} has a nominee")
        if account.get("has_nominee") == YES:
            problems += _name_problem(account.get("nominee"), f"the nominee's name for {label}")
        problems += _claim_problems(account, label, a.get("died"), today)
    return problems


def _demand_problems(loan: dict, label: str, today: date) -> list[str]:
    problems = _date_problem(loan.get("notice_on"), f"the date of the demand from {label}", loan.get("taken_on"), today,
                             "the day the loan was taken")
    problems += _amount_problem(loan.get("total"), f"the total that {label} demands")
    if loan.get("has_parts") not in YES_NO:
        return problems + [f"Choose whether the demand from {label} shows how the total is made up."]
    if loan["has_parts"] == NO:
        if loan.get("cover") == YES:
            problems.append(f"The insurance claim needs the outstanding principal. Ask {label} for it in writing, or choose "
                            "\"Not sure\" for the insurance for now.")
        return problems
    problems += _amount_problem(loan.get("principal"), f"the principal in the demand from {label} (0 if none)", 0)
    problems += _amount_problem(loan.get("interest"), f"the interest in the demand from {label} (0 if none)", 0)
    for number, charge in enumerate(loan.get("charges", []), start=1):
        problems += _name_problem(charge.get("label"), f"the name of charge {number} from {label}")
        problems += _amount_problem(charge.get("amount"), f"the amount of charge {number} from {label}")
        problems += _choice_problem(charge.get("in_kfs"), YES_NO_UNSURE,
                                    f"whether charge {number} from {label} is in the Key Facts Statement")
    if not problems:
        parts = loan["principal"] + loan["interest"] + sum(c["amount"] for c in loan.get("charges", []))
        if parts != loan["total"]:
            problems.append(f"For {label}, the parts add up to {rupees(parts)} but the total is {rupees(loan['total'])}. "
                            "Check the amounts.")
    return problems


def _cover_problems(loan: dict, label: str, today: date) -> list[str]:
    problems = _choice_problem(loan.get("cover"), YES_NO_UNSURE, f"whether the loan from {label} has insurance")
    if loan.get("cover") == YES:
        problems += _name_problem(loan.get("insurer"), f"the insurer of the loan from {label}")
        problems += _name_problem(loan.get("policy_number"), f"the policy number for the loan from {label}")
        problems += _date_problem(loan.get("policy_start"), f"the policy start date for the loan from {label}", None, today)
    return problems


def check_loans(a: dict, today: date) -> list[str]:
    """Step 4: the loans."""
    loans, died = a.get("loans", []), a.get("died")
    names = [clean(h.get("name")) for h in a.get("heirs", [])]
    problems = []
    if not loans and not a.get("accounts"):
        return ["Add at least one bank account or one loan."]
    for number, loan in enumerate(loans, start=1):
        label = clean(loan.get("lender")) or f"lender {number}"
        problems += _name_problem(loan.get("lender"), f"the name of lender {number}")
        problems += _date_problem(loan.get("taken_on"), f"the date the loan from {label} was taken", a.get("dob"), today,
                                  "the date of birth")
        if loan.get("taken_on") and died and loan["taken_on"] > died:
            problems.append(f"The loan from {label} is dated after the death. Do not pay it yet. Check the date, and if it is right, "
                            "ask the lender in writing how it was given.")
        problems += _amount_problem(loan.get("amount"), f"the original amount of the loan from {label}")
        problems += _choice_problem(clean(loan.get("person")) or None, names, f"who {label} is asking to pay")
        problems += _choice_problem(loan.get("signed"), YES_NO_UNSURE, f"whether that person signed the loan from {label}")
        problems += _demand_problems(loan, label, today) + _cover_problems(loan, label, today)
        if loan.get("cover") == YES and loan.get("policy_start") and died and loan["policy_start"] > died:
            problems.append(f"The policy for {label} starts after the death. Check the date.")
        for count, event in enumerate(loan.get("events", []), start=1):
            problems += _choice_problem(event.get("kind"), EVENTS, f"what happened in contact {count} by {label}")
            problems += _date_problem(event.get("on"), f"the date of contact {count} by {label}", died, today,
                                      "the date of death")
        problems += _choice_problem(loan.get("complained"), YES_NO, f"whether you have complained to {label}")
        if loan.get("complained") == YES:
            problems += _date_problem(loan.get("complained_on"), f"the date of your complaint to {label}", died, today,
                                      "the date of death")
    if _repeated([clean(x.get("lender")) for x in loans]):
        problems.append("Two loans have the same lender name. Add the loan number to one of them.")
    return problems


CHECKS: list[Callable[[dict, date], list[str]]] = [check_person, check_family, check_accounts, check_loans]


# --- Building the case ---------------------------------------------------------------------

def account_id(index: int) -> str:
    """A, B, C... then A27, A28..."""
    return chr(65 + index) if index < 26 else f"A{index + 1}"


def _account(index: int, a: dict, died_dob: date) -> Account:
    stage = a["stage"]
    submitted = a["complete_on"] if stage in {"complete", "paid"} else None
    match = a["records_match"]
    return Account(
        account_id=account_id(index), bank_name=clean(a["bank"]), bank_type=a["type"], amount=a["amount"],
        nominee=clean(a["nominee"]) if a["has_nominee"] == YES else None, name_on_record=clean(a["name_on_record"]),
        pan_on_record={YES: PAN_GAP, NO: "DIFFERENT", UNSURE: ""}[match], dob_on_record=died_dob,
        claim=Claim(
            documents_submitted=list(ALL_PAPERS) if submitted else [], documents_complete_on=submitted,
            settled_on=a["paid_on"] if stage == "paid" else None, delay_attributable_to_bank=a.get("our_delay") != YES,
            bank_demands=[d for d in DEMANDS if d in (a.get("demands") or [])],
            grievance_date=a["complained_on"] if a["complained"] == YES else None,
        ),
    )


def _clock(at: time) -> str:
    return f"{at.hour % 12 or 12}:{at.minute:02d} {'PM' if at.hour >= 12 else 'AM'}"


def _event(e: dict, person: str) -> RecoveryEvent:
    kind, at = e["kind"], e.get("at") if e["kind"] in {"CALL", "VISIT"} else None
    when = f"on {e['on']:%d %b %Y}" + (f" at {_clock(at)}" if at else "")
    what = {
        "CALL": f"Recovery agent called {person}", "VISIT": f"Recovery agent visited {person}",
        "WORKPLACE_THREAT": "Recovery agent threatened to visit the home or workplace",
        "PERSONAL_LIABILITY_CLAIM": f"Payment was demanded from {person} personally",
        "PAN_THREAT": "Recovery agent threatened to report the family PAN",
    }[kind]
    return RecoveryEvent(kind=kind, on=e["on"], at=at, description=f"{what} {when}")


def _loan(a: dict) -> Loan:
    person, parts = clean(a["person"]), a["has_parts"] == YES
    charges = [Charge(code=f"CHARGE_{n}", label=clean(c["label"]), amount=c["amount"])
               for n, c in enumerate(a.get("charges", []) if parts else [], start=1)]
    listed = [c.code for c, given in zip(charges, a.get("charges", [])) if given["in_kfs"] != NO]
    return Loan(
        lender=clean(a["lender"]), sanctioned_on=a["taken_on"], sanctioned_amount=a["amount"], kfs_charge_codes=listed,
        co_borrowers=[person] if a["signed"] == YES else [],
        credit_life=CreditLife(policy_number=clean(a["policy_number"]), insurer=clean(a["insurer"]),
                               policy_start=a["policy_start"]) if a["cover"] == YES else None,
        demand=LoanDemand(notice_date=a["notice_on"], demanded_from=person, total=a["total"],
                          principal=a["principal"] if parts else a["total"], interest=a["interest"] if parts else 0,
                          charges=charges),
        recovery_events=[_event(e, person) for e in a.get("events", [])],
        grievance_date=a["complained_on"] if a["complained"] == YES else None,
    )


def _heir(h: dict) -> Heir:
    adult = {YES: True, NO: False}.get(h.get("adult")) if h.get("age") is None else None
    return Heir(name=clean(h["name"]), relation=h["relation"], age=h.get("age"), adult=adult)


def _not_sure(a: dict) -> list[str]:
    """Open facts the Case Agent can ask about later, named as in backend/family_facts.py."""
    found = [WILL] if a["will"] == UNSURE else []
    found += [f"{AGE}_{clean(h['name'])}" for h in a["heirs"] if h.get("age") is None and h.get("adult") == UNSURE]
    found += [f"{NOMINEE}_{account_id(i)}" for i, x in enumerate(a["accounts"]) if x["has_nominee"] == UNSURE]
    found += [f"{PAPERS}_{account_id(i)}" for i, x in enumerate(a["accounts"]) if x["stage"] == UNSURE]
    for index, loan in enumerate(a["loans"]):
        lender = clean(loan["lender"])
        found += [SIGNED if index == 0 else f"{SIGNED}_{lender}"] if loan["signed"] == UNSURE else []
        found += [f"{COVER}_{lender}"] if loan["cover"] == UNSURE else []
    return found


def reminders(a: dict) -> list[str]:
    """Other answers that could change the result. Open facts have their own reminders in backend/family_facts.py."""
    notes = []
    for index, account in enumerate(a["accounts"]):
        name = f"account {account_id(index)} ({clean(account['bank'])})"
        if account["records_match"] == UNSURE:
            notes.append(f"Check the PAN and date of birth on {name}. Letters stay blocked until this is known.")
    for loan in a["loans"]:
        lender = clean(loan["lender"])
        if loan["has_parts"] == NO:
            notes.append(f"Ask {lender} for the principal, interest and each charge separately. Some charges may not be payable.")
        elif any(c["in_kfs"] == UNSURE for c in loan.get("charges", [])):
            notes.append(f"Check the Key Facts Statement of the {lender} loan. A charge that is not in it may not be payable.")
        if loan["taken_on"] < config.KFS_RULE_FROM and loan.get("charges") and loan["has_parts"] == YES:
            notes.append(f"The {lender} loan is from before {config.KFS_RULE_FROM:%d %b %Y}, when RBI's present Key Facts Statement "
                         "rule started. Ask an advocate or the lender which rule covers its charges.")
    return notes


def build(a: dict, today: date) -> Built:
    """Check every step and build the case."""
    problems = [p for check in CHECKS for p in check(a, today)]
    if problems:
        return Built(None, problems)
    loans = [_loan(x) for x in a["loans"]]
    try:
        case = CaseFile(
            case_id=OWN_CASE_ID, title="Your family's case", disclaimer="Entered by the family, not checked by anyone",
            as_of_date=today, applicant=clean(a["applicant"]),
            deceased=Deceased(name=clean(a["name"]), dob=a["dob"], pan=PAN_GAP, date_of_death=a["died"], religion=a["religion"],
                              gender=a["gender"], place_of_death=clean(a.get("place")),
                              will="none" if a["will"] == UNSURE else a["will"]),
            heirs=[_heir(h) for h in a["heirs"]],
            dispute_among_heirs=a["dispute"] == YES,
            accounts=[_account(i, x, a["dob"]) for i, x in enumerate(a["accounts"])],
            loan=loans[0] if loans else None, other_loans=loans[1:], not_sure=_not_sure(a),
        )
    except ValidationError as exc:  # only the count is logged: the details would hold the family's answers
        logger.error("Form answers passed the checks but not the schema: %d errors", exc.error_count())
        return Built(None, ["Some answers do not fit together. Please check each step again."])
    return Built(case, reminders=[*open_points(case), *reminders(a)])

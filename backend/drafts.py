"""Letters by the legal heir, built from engine outcomes. Never an advocate's notice."""
import io
import logging
import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone

from docx import Document

from backend.corpus import Citation, get_rules
from backend.engine import rupees
from backend.schemas import Account, CaseFile, CaseOutcome, RuleResult

logger = logging.getLogger(__name__)

GRIEVANCE_TITLE = "Objection & Grievance by Legal Heir"
DISCLAIMER = "This letter is written by the legal heir for information and grievance purposes. It is not an advocate's notice."


class DraftingBlocked(Exception):
    """Raised when the case has been handed to a human."""


@dataclass(frozen=True)
class Letter:
    """One letter, ready to show or download."""

    key: str
    label: str
    title: str
    recipient: str
    subject: str
    letter_date: date
    paragraphs: list[str]
    references: list[str]
    sender: str


def _references(results: list[RuleResult], corpus: dict[str, Citation]) -> list[str]:
    """Each cited instrument that has source text, with its paragraphs grouped."""
    ids = list(dict.fromkeys(c for r in results for c in r.citation_ids))
    grouped: dict[str, list[str]] = {}
    for entry in get_rules(ids, corpus):
        if entry.verbatim_text:
            paras = grouped.setdefault(entry.instrument, [])
            if entry.para and entry.para not in entry.instrument:
                paras.append(entry.para)
    return [", ".join([instrument, *paras]) for instrument, paras in grouped.items()]


def _intro(case: CaseFile, sender: str) -> str:
    relation = next((h.relation for h in case.heirs if h.name == sender), "legal heir")
    d = case.deceased
    return (f"I am {sender}, {relation} and legal heir of the late {d.name}, who died on {d.date_of_death:%d %b %Y}. "
            "My address and contact details are: [address, phone].")


def _for_bank(result: RuleResult) -> str:
    """Engine conclusion worded for the bank."""
    if result.rule_id == "DEP-06":
        demands = " and ".join(d.replace("_", " ").lower() for d in result.outputs["unlawful_demands"])
        return f"The branch asked for: {demands}. This demand is unlawful on the simplified route."
    out = result.outputs
    owed = f" Compensation of at least {rupees(out['compensation'])} is due so far." if out["compensation"] else ""
    return f"Settlement was due on {out['due_date']:%d %b %Y} and is {out['delay_days']} days late.{owed}"


def _claim_submitted(account: Account) -> str:
    """When the claim went in, if the completion date is known."""
    claim = f"My claim for account {account.account_id} of {rupees(account.amount)} was submitted"
    if account.claim and account.claim.documents_complete_on:
        return f"{claim} with complete documents on {account.claim.documents_complete_on:%d %b %Y}."
    return f"{claim} for settlement."


def _bank_request(results: list[RuleResult]) -> str:
    """Closing request, asking only for what the engine found."""
    objection = "I object to the demand and request" if any(r.rule_id == "DEP-06" for r in results) else "I request"
    owed = any(r.outputs.get("compensation") for r in results)
    return f"{objection} settlement of the claim{', with the delay compensation,' if owed else ''} without further delay."


def _first_person(text: str, sender: str) -> str:
    """Refer to the sender as I, me or my in the sender's own letter."""
    name = re.escape(sender)
    text = re.sub(rf"^{name}['’]s\b", "My", text)
    text = re.sub(rf"\b{name}['’]s\b", "my", text)
    text = re.sub(rf"^{name}\b", "I", text)
    return re.sub(rf"\b{name}\b", "me", text)


def bank_letter(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], sender: str) -> Letter | None:
    """Objection to unlawful demands and delay on one bank claim."""
    results = [r for r in outcome.results if r.rule_id in {"DEP-06", "TAT-02"}]
    if not results:
        return None
    account = next(a for a in case.accounts if a.account_id == results[0].facts_used["account_id"])
    paragraphs = [
        _intro(case, sender),
        _claim_submitted(account),
        *[_for_bank(r) for r in results],
        _bank_request(results),
    ]
    return Letter("bank", "Bank grievance", GRIEVANCE_TITLE, f"The Branch Manager and Grievance Officer, {account.bank_name}",
                  f"Deceased depositor claim, account {account.account_id}", case.as_of_date, paragraphs,
                  _references(results, corpus), sender)


def lender_letter(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], sender: str) -> Letter | None:
    """Objection to the loan demand and recovery conduct."""
    if case.loan is None:
        return None
    results = [r for r in outcome.results if r.rule_id in {"LOAN-01", "LOAN-02", "LOAN-03", "LOAN-04", "LOAN-05"}]
    ombudsman = outcome.get("OMB-01")
    demand = case.loan.demand
    paragraphs = [
        _intro(case, sender),
        f"I refer to your notice dated {demand.notice_date:%d %b %Y} demanding {rupees(demand.total)}.",
        # A grievance must not concede contractual liability, so LOAN-02 is left out.
        *[r.conclusion.replace(f"{sender}'s", "My") for r in results if r.rule_id not in {"LOAN-02", "LOAN-05"}],
    ]
    conduct = outcome.get("LOAN-05")
    if conduct:
        events = "; ".join(_first_person(e, sender) for e in conduct.facts_used["events"])
        paragraphs.append(f"I object to the following recovery conduct: {events}.")
    paragraphs.append("Please correct the demand, stop the conduct described above and reply in writing.")
    if ombudsman:
        paragraphs.append(f"If there is no satisfactory reply, I may approach the RBI Ombudsman from "
                          f"{ombudsman.outputs['eligible_on']:%d %b %Y}.")
    return Letter("lender", "Lender grievance", GRIEVANCE_TITLE, f"The Grievance Redressal Officer, {case.loan.lender}",
                  "Loan of the deceased borrower: objection to demand", case.as_of_date, paragraphs,
                  _references([r for r in results if r.rule_id != "LOAN-02"], corpus), sender)


def insurer_letter(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], sender: str) -> Letter | None:
    """Death-claim intimation under the credit-life cover."""
    cover = outcome.get("LOAN-04")
    if case.loan is None or case.loan.credit_life is None or cover is None:
        return None
    policy = case.loan.credit_life
    results = [r for r in (cover, outcome.get("INS-03")) if r]
    paragraphs = [
        _intro(case, sender),
        f"I intimate a death claim under policy {policy.policy_number}, linked to the loan from {case.loan.lender}.",
        f"The outstanding principal shown in the lender's demand is {rupees(case.loan.demand.principal)}. "
        "Please register the claim, pay the covered amount to the lender and confirm in writing.",
        "I enclose the death certificate. Please tell me in writing if any other document is needed.",
    ]
    return Letter("insurer", "Insurer intimation", "Death Claim Intimation by Legal Heir",
                  f"The Claims Department, {policy.insurer}", f"Death claim, policy {policy.policy_number}",
                  case.as_of_date, paragraphs, _references(results, corpus), sender)


def affidavit(case: CaseFile, outcome: CaseOutcome, sender: str) -> Letter | None:
    """Same-person affidavit draft where the bank record shows a name variant."""
    names = list(dict.fromkeys(a.name_on_record for a, i in zip(case.accounts, outcome.identity)
                               if i.verdict == "Same person, spelling variant"))
    if not names:
        return None
    d = case.deceased
    paragraphs = [
        f"I, {sender}, state that the late {d.name} and the person named {', '.join(names)} in the bank records "
        "are one and the same person.",
        f"The date of birth ({d.dob:%d %b %Y}) and PAN ({d.pan}) are the same in both records.",
        "This affidavit is to be sworn before a Notary Public before it is used.",
    ]
    return Letter("affidavit", "Same-person affidavit (draft)", "Same-Person Affidavit (Draft)", "To whom it may concern",
                  "Name variation in bank records", case.as_of_date, paragraphs, [], sender)


def build_letters(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> list[Letter]:
    """Every letter this case needs. Blocked when the case is with a human."""
    if outcome.hitl or not outcome.drafting_allowed:
        raise DraftingBlocked("Drafting has stopped because this case needs a human.")
    sender = case.loan.demand.demanded_from if case.loan else (case.heirs[0].name if case.heirs else "")
    letters = [bank_letter(case, outcome, corpus, sender), lender_letter(case, outcome, corpus, sender),
               insurer_letter(case, outcome, corpus, sender), affidavit(case, outcome, sender)]
    return [x for x in letters if x]


def with_paragraphs(letter: Letter, paragraphs: list[str]) -> Letter:
    """A copy of the letter with new wording."""
    return replace(letter, paragraphs=paragraphs)


def letter_text(letter: Letter) -> str:
    """Plain text for on-screen preview."""
    parts = [letter.title, f"Date: {letter.letter_date:%d %b %Y}", f"To: {letter.recipient}",
             f"Subject: {letter.subject}", *letter.paragraphs]
    if letter.references:
        parts.append("References: " + "; ".join(letter.references))
    parts += [f"{letter.sender}\n[signature]", DISCLAIMER]
    return "\n\n".join(parts)


def to_docx(letter: Letter) -> bytes:
    """Word file with clean document properties."""
    doc = Document()
    doc.add_heading(letter.title, level=1)
    doc.add_paragraph(f"Date: {letter.letter_date:%d %b %Y}")
    doc.add_paragraph(f"To: {letter.recipient}")
    doc.add_paragraph().add_run(f"Subject: {letter.subject}").bold = True
    for text in letter.paragraphs:
        doc.add_paragraph(text)
    if letter.references:
        doc.add_paragraph("References: " + "; ".join(letter.references))
    doc.add_paragraph(f"{letter.sender}\n[signature]")
    doc.add_paragraph(DISCLAIMER)
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = props.keywords = props.category = ""
    props.title = letter.title
    props.subject = ""
    props.created = props.modified = datetime.now(timezone.utc).replace(tzinfo=None)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()

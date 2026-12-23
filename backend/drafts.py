"""Letters by the legal heir, built from engine outcomes. Never an advocate's notice."""
import io
import logging
import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone

from docx import Document

from backend import engine
from backend.corpus import Citation, get_rules
from backend.engine import rupees
from backend.schemas import Account, CaseFile, CaseOutcome, Loan, RuleResult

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
    locked: frozenset[str] = frozenset()  # paragraphs with a legal result; AI wording must not touch them


def _key(kind: str, number: int) -> str:
    """Unique key for the first, second... letter of a kind."""
    return kind if number == 1 else f"{kind}_{number}"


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
    inherits = relation not in engine.NOT_CLASS_I or not any(h.relation in engine.CLASS_I_IN_SCOPE for h in case.heirs)
    return (f"I am {sender}, {relation}{' and legal heir' if inherits else ''} of the late {d.name}, who died on {d.date_of_death:%d %b %Y}. "
            "My address and contact details are: [address, phone].")


def _for_bank(result: RuleResult) -> str:
    """Engine conclusion worded for the bank."""
    if result.rule_id == "DEP-06":
        demands = " and ".join(d.replace("_", " ").lower() for d in result.outputs["unlawful_demands"])
        return f"The branch asked for: {demands}. This demand is unlawful on the simplified route."
    out = result.outputs
    owed = f" Compensation of at least {rupees(out['compensation'])} is due so far." if out["compensation"] else ""
    if out["settled"]:
        return (f"Settlement was due on {out['due_date']:%d %b %Y}. You paid on {result.facts_used['as_of']:%d %b %Y}, "
                f"{out['delay_days']} days late.{owed.replace(' so far', '')}")
    return f"Settlement was due on {out['due_date']:%d %b %Y} and is {out['delay_days']} days late.{owed}"


def needs_letter(account: Account, results: list[RuleResult]) -> list[RuleResult]:
    """What still has to be raised with the bank. Once the bank has paid, only compensation remains."""
    own = [r for r in results if r.facts_used["account_id"] == account.account_id]
    if account.claim and account.claim.settled_on:
        return [r for r in own if r.rule_id == "TAT-02" and r.outputs["compensation"]]
    return own


def _claim_submitted(account: Account) -> str:
    """When the claim went in, if the completion date is known."""
    claim = f"My claim for account {account.account_id} of {rupees(account.amount)} was submitted"
    if account.claim and account.claim.documents_complete_on:
        return f"{claim} with complete documents on {account.claim.documents_complete_on:%d %b %Y}."
    return f"{claim} for settlement."


def _bank_request(results: list[RuleResult]) -> str:
    """Closing request, asking only for what the engine found."""
    if all(r.outputs.get("settled") for r in results):
        return "I request payment of the delay compensation without further delay."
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


def _bank_letter(case: CaseFile, accounts: list[Account], results: list[RuleResult], corpus: dict[str, Citation],
                 sender: str, number: int, several: bool) -> Letter:
    """One grievance covering every affected account at one bank."""
    legal, body = [], []
    for account in accounts:
        found = [_for_bank(r) for r in needs_letter(account, results)]
        legal += found
        body += [_claim_submitted(account), *found]
    request = _bank_request(results)
    bank = accounts[0].bank_name
    ids = ", ".join(a.account_id for a in accounts)
    if len(accounts) > 1:
        request = request.replace("settlement of the claim", "settlement of these claims")
    return Letter(_key("bank", number), f"Bank grievance: {bank}" if several else "Bank grievance",
                  GRIEVANCE_TITLE, f"The Branch Manager and Grievance Officer, {bank}",
                  f"Deceased depositor claim, account{'s' if len(accounts) > 1 else ''} {ids}", case.as_of_date,
                  [_intro(case, sender), *body, request], _references(results, corpus), sender,
                  locked=frozenset([*legal, request]))


def bank_letters(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], sender: str) -> list[Letter]:
    """One objection per bank that made an unlawful demand or is late."""
    raised = [r for r in outcome.results if r.rule_id in {"DEP-06", "TAT-02"}]
    results = [r for a in case.accounts for r in needs_letter(a, raised)]
    affected = {r.facts_used["account_id"] for r in results}
    banks: dict[str, list[Account]] = {}
    for account in case.accounts:
        if account.account_id in affected:
            banks.setdefault(account.bank_name, []).append(account)
    letters = []
    for number, accounts in enumerate(banks.values(), start=1):
        ids = {a.account_id for a in accounts}
        own = [r for r in results if r.facts_used["account_id"] in ids]
        letters.append(_bank_letter(case, accounts, own, corpus, sender, number, several=len(banks) > 1))
    return letters


def lender_letter(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], loan: Loan, number: int,
                  several: bool) -> Letter:
    """Objection to one lender's demand and recovery conduct."""
    sender = loan.demand.demanded_from
    results = [r for r in outcome.results if r.facts_used.get("lender") == loan.lender and r.rule_id in {"LOAN-01", "LOAN-02", "LOAN-03", "LOAN-04", "LOAN-05",
                                                         "LOAN-06"}]
    ombudsman = outcome.ombudsman_for(loan.lender)
    demand = loan.demand
    # A grievance must not concede contractual liability, so LOAN-02 is left out.
    legal = [r.conclusion.replace(f"{sender}'s", "My") for r in results if r.rule_id not in {"LOAN-02", "LOAN-05", "LOAN-06"}]
    paragraphs = [
        _intro(case, sender),
        f"I refer to your notice dated {demand.notice_date:%d %b %Y} demanding {rupees(demand.total)}.",
        *legal,
    ]
    conduct = outcome.get("LOAN-05", lender=loan.lender)
    if conduct:
        events = "; ".join(_first_person(e, sender) for e in conduct.facts_used["events"])
        legal.append(f"I object to the following recovery conduct: {events}.")
        paragraphs.append(legal[-1])
    bereavement = outcome.get("LOAN-06", lender=loan.lender)
    if bereavement:
        dates = " and ".join(f"{d:%d %b %Y}" for d in bereavement.outputs["contact_dates"])
        legal.append(f"My family is in bereavement, and we were contacted about this loan on {dates}. Please avoid calls "
                     "and visits at this time, as the Reserve Bank's directions ask, and write to me instead.")
        paragraphs.append(legal[-1])
    paragraphs.append("Please correct the demand, stop the conduct described above and reply in writing.")
    if ombudsman:
        legal.append(f"If there is no satisfactory reply, I may approach the RBI Ombudsman from "
                     f"{ombudsman.outputs['eligible_on']:%d %b %Y}.")
        paragraphs.append(legal[-1])
    return Letter(_key("lender", number), f"Lender grievance: {loan.lender}" if several else "Lender grievance",
                  GRIEVANCE_TITLE, f"The Grievance Redressal Officer, {loan.lender}",
                  "Loan of the deceased borrower: objection to demand", case.as_of_date, paragraphs,
                  _references([r for r in results if r.rule_id != "LOAN-02"], corpus), sender,
                  locked=frozenset(legal))


def insurer_letter(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation], loan: Loan, number: int,
                   several: bool) -> Letter | None:
    """Death-claim intimation under the credit-life cover."""
    cover = outcome.get("LOAN-04", lender=loan.lender)
    if loan.credit_life is None or cover is None:
        return None
    sender, policy = loan.demand.demanded_from, loan.credit_life
    results = [r for r in (cover, outcome.get("INS-03", lender=loan.lender)) if r]
    paragraphs = [
        _intro(case, sender),
        f"I intimate a death claim under policy {policy.policy_number}, linked to the loan from {loan.lender}.",
        f"The outstanding principal shown in the lender's demand is {rupees(loan.demand.principal)}. "
        "Please register the claim, pay the covered amount to the lender and confirm in writing.",
        "I enclose the death certificate. Please tell me in writing if any other document is needed.",
    ]
    return Letter(_key("insurer", number), f"Insurer intimation: {policy.insurer}" if several else "Insurer intimation",
                  "Death Claim Intimation by Legal Heir",
                  f"The Claims Department, {policy.insurer}", f"Death claim, policy {policy.policy_number}",
                  case.as_of_date, paragraphs, _references(results, corpus), sender,
                  locked=frozenset(paragraphs[1:3]))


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
                  "Name variation in bank records", case.as_of_date, paragraphs, [], sender,
                  locked=frozenset(paragraphs))  # a sworn statement, and it holds the PAN: never sent to a model


def build_letters(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> list[Letter]:
    """Every letter this case needs. Blocked when the case is with a human."""
    if outcome.hitl or not outcome.drafting_allowed:
        raise DraftingBlocked("Drafting has stopped because this case needs a human.")
    asked = case.loan.demand.demanded_from if case.loan else (case.heirs[0].name if case.heirs else "")
    sender = case.applicant or asked
    several = len(case.loans) > 1
    covered = [loan for loan in case.loans if loan.credit_life]
    letters = [
        *bank_letters(case, outcome, corpus, sender),
        *(lender_letter(case, outcome, corpus, loan, n, several) for n, loan in enumerate(case.loans, start=1)),
        *(insurer_letter(case, outcome, corpus, loan, n, len(covered) > 1) for n, loan in enumerate(covered, start=1)),
        None if case.accounts and all(a.claim and a.claim.settled_on for a in case.accounts)
        else affidavit(case, outcome, sender),
    ]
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


def clean_properties(doc, title: str) -> None:
    """Remove author and tool details from a Word file; keep only a title."""
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = props.keywords = props.category = props.subject = ""
    props.title = title
    props.created = props.modified = datetime.now(timezone.utc).replace(tzinfo=None)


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
    clean_properties(doc, letter.title)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()

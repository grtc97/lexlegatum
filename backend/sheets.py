"""Family balance sheet, printable summary and the file for an advocate. Built only from case facts and engine results."""
import io
import logging
from dataclasses import dataclass, field

from docx import Document

from backend import engine, family_facts
from backend.case_builder import OWN_CASE_ID, TRIAL_TEXT, TRIAL_TITLE
from backend.corpus import Citation, get_rules
from backend.drafts import clean_properties
from backend.engine import rupees
from backend.family_tools import PlanItem
from backend.schemas import CaseFile, CaseOutcome

logger = logging.getLogger(__name__)

INFO_NOTE = "Legal information, not legal advice. Check every figure against the original papers."


@dataclass(frozen=True)
class BalanceSheet:
    """What the family has, what is owed from it, and what is left. Whole rupees."""

    deposits: int
    dues: int
    paid_from_estate: int
    insurer_pays: int
    not_leviable: int
    compensation: int
    left_for_heirs: int
    per_heir: dict[str, int]
    notes: list[str] = field(default_factory=list)

    @property
    def dues_beyond_estate(self) -> int:
        """Dues that the estate cannot cover."""
        return self.dues - self.paid_from_estate


def _total(outcome: CaseOutcome, rule_ids: set[str], key: str) -> int:
    return sum(r.outputs.get(key, 0) for r in outcome.results if r.rule_id in rule_ids)


def balance_sheet(case: CaseFile, outcome: CaseOutcome) -> BalanceSheet | None:
    """One view of the family's money. None while a dispute or identity question is open."""
    if outcome.hitl:
        return None
    deposits = engine.estate_value(case) or 0
    dues = _total(outcome, {"LOAN-01", "LOAN-02"}, "dues")
    from_estate = min(dues, deposits)
    left = deposits - from_estate
    heirs = outcome.get("HEIR-01")
    notes = ["Only the deposits listed on this case are counted. Add other assets, such as a house or shares, before relying on it."]
    if any(a.nominee for a in case.accounts):
        notes.append("Deposits with a nominee are included, because the nominee holds them for the heirs.")
    if outcome.get("LOAN-02"):
        notes.append("Someone signed a loan, so a lender can also ask that person for its dues.")
    if dues > deposits:
        notes.append("The dues are more than the estate. An heir who did not sign does not pay the rest from own assets.")
    if heirs is None:
        notes.append("The shares follow the Will, so they are not worked out here.")
    return BalanceSheet(
        deposits=deposits, dues=dues, paid_from_estate=from_estate,
        insurer_pays=_total(outcome, {"LOAN-04"}, "credit_life_claim"),
        not_leviable=_total(outcome, {"LOAN-03"}, "not_leviable"),
        compensation=_total(outcome, {"TAT-02"}, "compensation"), left_for_heirs=left,
        per_heir=engine.split_amount(left, heirs.outputs["shares"]) if heirs and left else {}, notes=notes,
    )


def balance_rows(sheet: BalanceSheet) -> list[tuple[str, str, str]]:
    """Rows for the screen and the printed summary."""
    rows = [("Deposits listed", rupees(sheet.deposits), "The estate, on the facts given")]
    if sheet.dues:
        rows.append(("Loan dues payable from the estate", f"Up to {rupees(sheet.paid_from_estate)}", "Never more than the estate"))
    left = rupees(sheet.left_for_heirs) if sheet.left_for_heirs else "Nothing, if all dues are paid"
    rows.append(("Left for the heirs", f"At least {left}" if sheet.dues and sheet.left_for_heirs else left,
                 "Before any other debts or costs"))
    if sheet.compensation:
        rows.append(("Delay compensation from the bank", f"At least {rupees(sheet.compensation)}", "Extra, once the bank pays it"))
    if sheet.insurer_pays:
        rows.append(("Loan amount to claim from the insurer", rupees(sheet.insurer_pays), "It goes towards the loan"))
    if sheet.not_leviable:
        rows.append(("Charges not in the KFS", rupees(sheet.not_leviable), "Not leviable without explicit consent"))
    return rows


# --- Documents -------------------------------------------------------------------

def _mask(pan: str) -> str:
    """Show only the last two characters of a PAN."""
    return "*" * max(0, len(pan) - 2) + pan[-2:]


def _table(doc, head: list[str], rows: list[tuple]) -> None:
    table = doc.add_table(rows=1, cols=len(head))
    table.style = "Light Grid Accent 1"
    for cell, text in zip(table.rows[0].cells, head):
        cell.text = text
    for row in rows:
        for cell, text in zip(table.add_row().cells, row):
            cell.text = str(text)


def _bullets(doc, items: list[str]) -> None:
    for item in dict.fromkeys(items):
        doc.add_paragraph(item, style="List Bullet")


def _facts(doc, case: CaseFile) -> None:
    d = case.deceased
    doc.add_paragraph(f"{d.name}, died {d.date_of_death:%d %b %Y}" + (f", {d.place_of_death}" if d.place_of_death else "")
                      + f". {d.religion}, {d.gender}. Will: {d.will}."
                      + ("" if d.pan.startswith("[") else f" PAN ending {_mask(d.pan)[-2:]}."))
    doc.add_paragraph("Family: " + "; ".join(f"{h.name} ({h.relation}, {h.age_text})" for h in case.heirs) + ".")
    doc.add_paragraph(f"Facts as of {case.as_of_date:%d %b %Y}. {case.disclaimer}.")


def _sources(doc, outcome: CaseOutcome, corpus: dict[str, Citation]) -> None:
    doc.add_heading("Sources", level=2)
    ids = list(dict.fromkeys(c for r in outcome.results for c in r.citation_ids))
    _bullets(doc, [f"{e.instrument}{f', {e.para}' if e.para else ''}. "
                   f"{'Checked by a person' if e.verified else 'Not yet checked by a lawyer'}."
                   f"{'' if e.verbatim_text else ' Text not held yet.'}" for e in get_rules(ids, corpus)])


def _save(doc, title: str) -> bytes:
    doc.add_paragraph(INFO_NOTE)
    clean_properties(doc, title)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def plan_docx(items: list[PlanItem]) -> bytes:
    """Printable plan-ahead checklist."""
    doc = Document()
    doc.add_heading("Plan-ahead checklist", level=1)
    for item in items:
        doc.add_paragraph(f"☐ {item.task}")
        doc.add_paragraph(item.why, style="List Bullet")
    return _save(doc, "Plan-ahead checklist")


def summary_docx(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> bytes:
    """Printable summary for the family: facts, money, results, next steps and sources."""
    doc = Document()
    doc.add_heading("Family summary", level=1)
    if case.case_id == OWN_CASE_ID:  # the samples are fictional
        notice = doc.add_paragraph()
        notice.add_run(TRIAL_TITLE).bold = True
        notice.add_run(f" {TRIAL_TEXT}")
    _facts(doc, case)
    sheet = balance_sheet(case, outcome)
    if sheet:
        doc.add_heading("The money", level=2)
        _table(doc, ["Item", "Amount", "Note"], balance_rows(sheet))
        if sheet.per_heir:
            doc.add_paragraph("Each heir's part of what is left: " + "; ".join(f"{n} {rupees(v)}" for n, v in sheet.per_heir.items()) + ".")
        _bullets(doc, sheet.notes)
    doc.add_heading("What we found", level=2)
    _bullets(doc, [f"{r.facts_used['lender']}: {r.conclusion}" if len(case.loans) > 1 and "lender" in r.facts_used
                   else r.conclusion for r in outcome.results])
    doc.add_heading("What to do", level=2)
    _bullets(doc, [r.action_required for r in outcome.results if r.action_required])
    _sources(doc, outcome, corpus)
    return _save(doc, "Family summary")


_QUESTIONS = {
    "contested": ["Is the Will valid, and who may challenge it?", "Which proceeding is needed: probate, letter of administration "
                  "or succession certificate?", "Should the bank be told in writing about the dispute now?"],
    "identity": ["Which papers will satisfy the bank that both records are the same person?",
                 "Is an affidavit enough, or is a correction of records needed?"],
    "succession": ["Which succession law applies, and what is each heir's share?", "Does a minor heir need a guardian's application?"],
}


def _advocate_questions(case: CaseFile, outcome: CaseOutcome) -> list[str]:
    """Open questions that match why the case stopped."""
    asked = _QUESTIONS["contested"] if engine.is_contested(case) else []
    if not engine.identity_clear(outcome.identity):
        asked = asked + _QUESTIONS["identity"]
    if outcome.get("DATE-01"):
        asked = asked + ["Which RBI rules applied to the bank on the date of this claim?"]
    if outcome.get("HEIR-02"):
        asked = asked + _QUESTIONS["succession"]
    return asked


def advocate_file(case: CaseFile, outcome: CaseOutcome, corpus: dict[str, Citation]) -> bytes:
    """Case file for legal aid or an advocate when the case has stopped. It holds facts and questions, not a draft letter."""
    doc = Document()
    doc.add_heading("Case file for an advocate or legal aid", level=1)
    stop = outcome.get("HITL-01")
    doc.add_heading("Why this case stopped", level=2)
    _bullets(doc, stop.facts_used["reasons"] if stop else ["The family asked for help."])
    doc.add_heading("Facts given by the family", level=2)
    _facts(doc, case)
    if case.accounts:
        doc.add_heading("Accounts", level=2)
        _table(doc, ["Account", "Bank", "Amount", "Nominee", "Name on record", "Papers complete on"], [
            (a.account_id, a.bank_name, rupees(a.amount), a.nominee or "None", a.name_on_record,
             f"{a.claim.documents_complete_on:%d %b %Y}" if a.claim and a.claim.documents_complete_on
             else "Not sure" if f"{family_facts.PAPERS}_{a.account_id}" in case.not_sure else "Not yet")
            for a in case.accounts])
    if case.loans:
        doc.add_heading("Loans", level=2)
        _table(doc, ["Lender", "Demand", "Asked from", "Signed by (as recorded)", "Insurance cover"], [
            (x.lender, rupees(x.demand.total), x.demand.demanded_from, ", ".join(x.co_borrowers + x.guarantors) or "Deceased only",
             x.credit_life.insurer if x.credit_life else "None") for x in case.loans])
        events = [f"{e.on:%d %b %Y}: {e.description or e.kind}" for x in case.loans for e in x.recovery_events]
        if events:
            doc.add_paragraph("Contacts by the lender or its agents:")
            _bullets(doc, events)
    doc.add_heading("Questions for the advocate", level=2)
    _bullets(doc, _advocate_questions(case, outcome) or ["What should the family do first?"])
    _sources(doc, outcome, corpus)
    return _save(doc, "Case file for an advocate")

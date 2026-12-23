"""Legal checks that other AI agents can call. The rules engine decides; no model is called and nothing is stored.

Each tool takes the facts it needs and nothing more: no PAN, Aadhaar, account or policy number. A fact that is not given is
an error, so the calling agent has to ask the family instead of guessing. The agent must also name the facts it assumed; if one of
them decides the answer, nothing is checked. When a result needs a human, the answer says stop.
"""
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, time
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend import case_builder as builder
from backend import config, ds, engine
from backend.corpus import Citation
from backend.schemas import (
    Account, CaseFile, Charge, Claim, CreditLife, Deceased, Heir, Loan, LoanDemand, RecoveryEvent, RuleResult,
)

logger = logging.getLogger(__name__)

NOTICE = ("This is legal information for India, not legal advice. No lawyer has checked these rules yet. Please ask a lawyer or your "
          "free legal aid office before you act.")
STOP = ("Stop here. Do not work out this point yourself and do not draft or send anything about it. Tell the family to contact "
        "legal aid or an advocate.")
CONFIRM = ("Show the family these facts and ask them to correct any that is wrong. Point out the ones marked assumed. If one changes, "
           "call the tool again.")
_DISPUTE = "The heirs disagree, or someone disputes the Will."
_MAX_MONEY = 10**12
_OLDEST = date(1900, 1, 1)
_BANK = "the bank"
_PLACEHOLDER = date(2000, 1, 1)  # for case fields that the called rule never reads


class BadInput(Exception):
    """The facts cannot be used; the message is for the calling agent and never repeats a value."""


# --- Inputs --------------------------------------------------------------------------------------

def _plain(value: str) -> str:
    if not builder.is_plain_name(value):
        raise ValueError("use letters, numbers and simple punctuation only, at most 80 characters")
    return builder.clean(value)


def _not_ancient(value: date) -> date:
    if value < _OLDEST:
        raise ValueError("the date is too old")
    return value


def _local(value: time) -> time:
    if value.tzinfo:
        raise ValueError("give the local time in India, without a time zone")
    return value


Name = Annotated[str, Field(max_length=200), AfterValidator(_plain)]
Day = Annotated[date, AfterValidator(_not_ancient)]
Money = Annotated[int, Field(ge=0, le=_MAX_MONEY)]
Dispute = Annotated[bool, Field(description="True if the heirs disagree about the money or anyone disputes the Will")]
Today = Annotated[Day | None, Field(description="The day to check for, not in the future. Leave out for today")]


class Facts(BaseModel):
    """Base for tool inputs: unknown fields are refused, and types are not converted silently."""

    model_config = ConfigDict(extra="forbid", strict=True)


class FamilyFacts(Facts):
    """Facts about one family. The caller has to say which of them the family did not state."""

    assumed: list[str] = Field(max_length=40, description=(
        "Every field here whose value the family did not state and that does not follow plainly from their words ('my father' means "
        "male). Also name fields you set to null, false, 0 or none without being told. For a list, name the list. An empty list "
        "only if the family told you everything"))

    @classmethod
    def names(cls) -> list[str]:
        """The facts themselves, without the list of assumed ones."""
        return [name for name in cls.model_fields if name != "assumed"]

    @model_validator(mode="after")
    def _known_names(self) -> "FamilyFacts":
        if set(self.assumed) - set(self.names()):
            raise ValueError("assumed: use only the names of this tool's other fields")
        return self


class _Dated(FamilyFacts):
    on_date: Today = None

    @property
    def today(self) -> date:
        return self.on_date or builder.today_in_india()

    def _past(self, **days: date | None) -> None:
        """Refuse dates after the day being checked."""
        late = [name for name, day in days.items() if day and day > self.today]
        if late:
            raise ValueError(f"{', '.join(late)}: the date is after the day being checked")

    @model_validator(mode="after")
    def _not_future(self) -> "_Dated":
        if self.on_date and self.on_date > builder.today_in_india():
            raise ValueError("on_date: the date is in the future")
        return self


class IdentityFacts(FamilyFacts):
    name_of_deceased: Name = Field(description="Name on the death certificate")
    name_on_record: Name = Field(description="Name on the bank's or lender's record")
    pan_matches: bool = Field(description="Whether the PAN on both papers is the same. Never send the PAN itself")
    date_of_birth_matches: bool = Field(description="Whether the date of birth on both papers is the same")


class RouteFacts(_Dated):
    amount: Annotated[Money, Field(ge=1)] = Field(description="Balance in whole rupees")
    bank_type: Literal["commercial", "cooperative"] = Field(description="Use commercial for any bank that is not co-operative")
    nominee: Name | None = Field(description="Name of the nominee, or null if there is none")
    other_deposits_without_nominee: Money = Field(
        description="Total of the person's other deposits at this same bank that have no nominee; 0 if none. The limit is per bank")
    will: Literal["none", "uncontested", "contested"] = Field(description="Whether there is a Will, and if anyone disputes it")
    in_dispute: Dispute
    papers_complete_on: Day | None = Field(None, description="The day the bank had every paper, if it does; the limits of that day apply")
    papers_asked_for: list[Literal["SUCCESSION_CERTIFICATE", "THIRD_PARTY_SURETY", "PROBATE", "LETTER_OF_ADMINISTRATION"]] = Field(
        [], max_length=10, description="Extra papers the bank insists on, to check if it may")

    @model_validator(mode="after")
    def _dates(self) -> "RouteFacts":
        self._past(papers_complete_on=self.papers_complete_on)
        return self


class DeadlineFacts(_Dated):
    amount: Annotated[Money, Field(ge=1)] = Field(description="Balance in whole rupees")
    papers_complete_on: Day = Field(description="The day the bank had every paper it needs. If it still needs papers, do not call this tool")
    paid_on: Day | None = Field(description="The day the bank paid, or null if it has not")
    delay_caused_by_family: bool = Field(description="True if the family caused the delay after giving the papers")
    in_dispute: Dispute

    @model_validator(mode="after")
    def _dates(self) -> "DeadlineFacts":
        self._past(papers_complete_on=self.papers_complete_on, paid_on=self.paid_on)
        if self.paid_on and self.paid_on < self.papers_complete_on:
            raise ValueError("paid_on: the date is before papers_complete_on")
        return self


class HeirFacts(Facts):
    name: Name = Field(description="A first name is enough")
    relation: Literal["widow", "husband", "son", "daughter", "mother", "father", "brother", "sister", "grandchild", "other"] = Field(
        description="Relation to the person who died. grandchild also means the child or widow of a child who died earlier")
    is_adult: bool | None = Field(description="Whether this person is 18 or older; null if not known")


class SharesFacts(FamilyFacts):
    religion: Literal["Hindu", "Muslim", "Christian", "Sikh", "Buddhist", "Jain", "Parsi", "Other"] = Field(
        description="Religion of the person who died; inheritance law in India depends on it. Ask; never assume it")
    gender: Literal["male", "female", "other"] = Field(description="Gender of the person who died")
    will: Literal["none", "uncontested", "contested"]
    in_dispute: Dispute
    heirs: list[HeirFacts] = Field(min_length=1, max_length=40, description="Every living wife or husband, child, mother and "
                                   "father, and the children and widow of a child who died earlier")
    every_close_relative_is_listed: bool = Field(description="True only if the family confirmed it. Shares are wrong if one is missing")

    @model_validator(mode="after")
    def _family(self) -> "SharesFacts":
        if not self.every_close_relative_is_listed:
            raise ValueError("every_close_relative_is_listed: ask the family to list every close relative first")
        names = [h.name.casefold() for h in self.heirs]
        if len(set(names)) != len(names):
            raise ValueError("heirs: two people have the same name; add an initial to tell them apart")
        for relation in ("mother", "father", "husband"):
            if sum(h.relation == relation for h in self.heirs) > 1:
                raise ValueError(f"heirs: more than one {relation} is listed")
        return self


class ChargeFacts(Facts):
    label: Name = Field(description="Name of the fee or charge")
    amount: Money
    in_key_facts_statement: bool | None = Field(
        description="True if it is in the loan's Key Facts Statement or the borrower agreed to it separately; null if not known")


class LoanFacts(FamilyFacts):
    person_asked_to_pay: Name = Field(description="The family member the lender asks for money. A first name is enough")
    person_signed_the_loan: bool = Field(description="True if that person signed as co-borrower or guarantor. Ask; do not assume")
    loan_taken_on: Day
    principal: Money = Field(description="Principal in the demand, in whole rupees")
    interest: Money
    charges: list[ChargeFacts] = Field(max_length=40, description="Every other fee in the demand; an empty list if none")
    insurer_of_loan_cover: Name | None = Field(description="The insurer, if the loan has life cover; null if it has none")
    estate_value: Money | None = Field(description="What the person who died left behind, in whole rupees; null if not known")
    more_than_one_lender: bool = Field(description="True if other lenders also have claims on the estate")
    in_dispute: Dispute


class EventFacts(Facts):
    kind: Literal["CALL", "VISIT", "WORKPLACE_THREAT", "PERSONAL_LIABILITY_CLAIM", "PAN_THREAT"] = Field(
        description="PERSONAL_LIABILITY_CLAIM: said a family member must pay from own money. PAN_THREAT: threatened to report the PAN")
    on: Day
    at: Annotated[time, AfterValidator(_local)] | None = Field(description="Local time as HH:MM for a call or visit; null if not known")


class ConductFacts(_Dated):
    date_of_death: Day
    person_contacted: Name
    person_signed_the_loan: bool = Field(description="True if that person signed as co-borrower or guarantor")
    events: list[EventFacts] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _dates(self) -> "ConductFacts":
        self._past(date_of_death=self.date_of_death, events=max(e.on for e in self.events))
        if min(e.on for e in self.events) < self.date_of_death:
            raise ValueError("events: a date is before the death; this tool covers contact after it")
        return self


class InsuranceFacts(_Dated):
    policy_start: Day
    date_of_death: Day
    insurer_told_on: Day | None = Field(description="The day the insurer was told about the death; null if not yet")

    @model_validator(mode="after")
    def _dates(self) -> "InsuranceFacts":
        self._past(date_of_death=self.date_of_death, insurer_told_on=self.insurer_told_on)
        if self.policy_start > self.date_of_death:
            raise ValueError("policy_start: the date is after the death")
        if self.insurer_told_on and self.insurer_told_on < self.date_of_death:
            raise ValueError("insurer_told_on: the date is before the death")
        return self


class ComplaintFacts(_Dated):
    institution: Literal["bank", "lender", "insurer"] = Field(description="Who the complaint is about")
    complained_on: Day = Field(description="The day the written complaint was sent to the institution itself")
    unsatisfactory_reply_on: Day | None = Field(description="The day of its reply, if there was one and it did not help; else null")

    @model_validator(mode="after")
    def _dates(self) -> "ComplaintFacts":
        self._past(complained_on=self.complained_on, unsatisfactory_reply_on=self.unsatisfactory_reply_on)
        if self.unsatisfactory_reply_on and self.unsatisfactory_reply_on < self.complained_on:
            raise ValueError("unsatisfactory_reply_on: the date is before the complaint")
        return self


class LawFacts(Facts):
    citation_id: str = Field(max_length=40, description="An id from citation_ids in a result, or from list_sources")


class NoFacts(Facts):
    """No input."""


# --- The checks ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Found:
    """What a check found. `extra` holds fields that only one tool has."""

    results: list[RuleResult]
    note: str = ""
    extra: dict[str, Any] | None = None


def _case(will: str, in_dispute: bool, today: date, accounts: list[Account] = (), heirs: list[Heir] = (),
          religion: str = "Hindu", gender: str = "male") -> CaseFile:
    """A case with only the facts a rule reads; the rest are placeholders."""
    return CaseFile(
        case_id="mcp", title="", disclaimer="", as_of_date=today, heirs=list(heirs), accounts=list(accounts),
        dispute_among_heirs=in_dispute, dispute_note=_DISPUTE if in_dispute else "",
        deceased=Deceased(name="", dob=_PLACEHOLDER, pan="", date_of_death=_PLACEHOLDER, religion=religion, gender=gender, will=will))


def _account(name: str, amount: int, bank_type: str = "commercial", nominee: str | None = None, claim: Claim | None = None) -> Account:
    return Account(account_id=name, bank_name=_BANK, bank_type=bank_type, amount=amount, nominee=nominee, name_on_record="",
                   pan_on_record="", dob_on_record=_PLACEHOLDER, claim=claim)


def _loan(person: str, signed: bool, taken_on: date = _PLACEHOLDER, principal: int = 0, interest: int = 0,
          charges: list[ChargeFacts] = (), insurer: str | None = None, events: list[RecoveryEvent] = ()) -> Loan:
    """A loan for the engine. Every charge counts as listed in the Key Facts Statement unless the family says it is not."""
    coded = [Charge(code=f"C{n}", label=c.label, amount=c.amount) for n, c in enumerate(charges)]
    return Loan(
        lender="the lender", sanctioned_on=taken_on, sanctioned_amount=1, co_borrowers=[person] if signed else [],
        kfs_charge_codes=[x.code for x, c in zip(coded, charges) if c.in_key_facts_statement is not False],
        credit_life=CreditLife(policy_number="the loan's policy", insurer=insurer, policy_start=taken_on) if insurer else None,
        demand=LoanDemand(notice_date=_PLACEHOLDER, demanded_from=person, principal=principal, interest=interest, charges=coded,
                          total=principal + interest + sum(c.amount for c in coded)),
        recovery_events=list(events))


def _handoff(reason: str = _DISPUTE) -> RuleResult:
    return engine.human_handoff([reason], [])


def _identity(f: IdentityFacts, corpus: dict[str, Citation]) -> Found:
    other = _PLACEHOLDER if f.date_of_birth_matches else date(2000, 1, 2)
    found = ds.check_identity(f.name_of_deceased, "SAME", _PLACEHOLDER, f.name_on_record, "SAME" if f.pan_matches else "OTHER", other)
    extra = {"verdict": found.verdict, "name_score": round(found.name_score)}
    if found.verdict in {ds.IMPERSONATION, ds.NEEDS_REVIEW}:
        reason = ("The PAN or date of birth on the record does not match." if found.verdict == ds.IMPERSONATION else
                  "The name on the record is too different; proof is needed that it is the same person.")
        return Found([_handoff(reason)], extra=extra)
    note = "" if found.verdict == ds.EXACT_MATCH else "A same-person affidavit can explain the different spelling."
    return Found([], note, extra)


def _route(f: RouteFacts, corpus: dict[str, Citation]) -> Found:
    claim = Claim(documents_complete_on=f.papers_complete_on, bank_demands=list(f.papers_asked_for))
    account = _account("A", f.amount, f.bank_type, f.nominee, claim)
    others = [_account("B", f.other_deposits_without_nominee, f.bank_type)] if f.other_deposits_without_nominee else []
    route = engine.route_deposit(account, _case(f.will, f.in_dispute, f.today, [account, *others]))
    if route.hitl:
        return Found([route])
    flag = engine.flag_unlawful_demands(account, route)
    # Only these routes have a fixed list of papers, so only there can the engine say that nothing extra was asked for.
    fixed = route.rule_id in {"DEP-01", "DEP-02", "DEP-03"}
    note = "" if flag or not f.papers_asked_for else ("None of the papers asked for is outside this route." if fixed else
                                                      "This route has no fixed list of papers, so the ones asked for were not judged.")
    return Found([route, flag] if flag else [route], note)


def _deadline(f: DeadlineFacts, corpus: dict[str, Citation]) -> Found:
    if f.in_dispute:
        return Found([_handoff()])
    claim = Claim(documents_complete_on=f.papers_complete_on, settled_on=f.paid_on, delay_attributable_to_bank=not f.delay_caused_by_family)
    return Found([engine.settlement_deadline(_account("A", f.amount, claim=claim), f.today)])


def _shares(f: SharesFacts, corpus: dict[str, Citation]) -> Found:
    if f.in_dispute or f.will == "contested":
        return Found([_handoff()])
    if f.will == "uncontested":
        return Found([], "The Will decides who gets what, not the shares for a person who left no Will.")
    heirs = [Heir(name=h.name, relation=h.relation, adult=h.is_adult) for h in f.heirs]
    result = engine.heir_shares(_case("none", False, _PLACEHOLDER, heirs=heirs, religion=f.religion, gender=f.gender))
    return Found([result], extra={"shares": result.outputs.get("shares", {})})


def _audit_loan(f: LoanFacts, corpus: dict[str, Citation]) -> Found:
    loan = _loan(f.person_asked_to_pay, f.person_signed_the_loan, f.loan_taken_on, f.principal, f.interest, f.charges, f.insurer_of_loan_cover)
    note = (f"The loan is from before {config.KFS_RULE_FROM:%d %b %Y}, when RBI's present Key Facts Statement rule started, so its "
            "charges were not judged.") if f.charges and f.loan_taken_on < config.KFS_RULE_FROM else ""
    unknown = [c.label for c in f.charges if c.in_key_facts_statement is None]
    if unknown and not note:
        note = (f"Not judged: {', '.join(unknown)}. Ask the lender for the Key Facts Statement; a charge outside it is not leviable "
                "without explicit consent. Until then, any amount given here counts it.")
    charges = engine.flag_unlisted_charges(loan)
    if f.in_dispute:  # an unlawful charge stays unlawful, but who pays from the estate has to wait
        return Found([r for r in (_handoff(), charges) if r], note)
    liability = engine.heir_liability(loan, f.estate_value or None, f.more_than_one_lender)
    return Found([r for r in (liability, charges, engine.credit_life_claim(loan)) if r], note)


def _hours(events: list[EventFacts]) -> str:
    """The hours the rules allow, for the kinds of contact reported."""
    kinds = [word for word, applies in (
        ("calls", any(e.kind == "CALL" for e in events)),
        ("visits", any(e.kind == "VISIT" and e.on >= config.NEW_RECOVERY_RULES_FROM for e in events))) if applies]
    start, end = (f"{t.hour % 12 or 12}:{t:%M} {'a.m.' if t.hour < 12 else 'p.m.'}" for t in (config.CALL_WINDOW_START, config.CALL_WINDOW_END))
    return f"Recovery {' and '.join(kinds)} are allowed only from {start} to {end}" if kinds else ""


def _conduct(f: ConductFacts, corpus: dict[str, Citation]) -> Found:
    events = [RecoveryEvent(kind=e.kind, on=e.on, at=e.at, description=e.kind.replace("_", " ").lower()) for e in f.events]
    loan = _loan(f.person_contacted, f.person_signed_the_loan, events=events)
    broken = engine.recovery_conduct(loan)
    results = [r for r in (broken, engine.bereavement_contact(loan, f.date_of_death)) if r]
    breaches = broken.outputs["breaches"] if broken else []
    note = " ".join(x for x in ("" if results else "No breach found in what was reported.", _hours(f.events)) if x)
    return Found(results, note, {"breaches": breaches})


def _insurance(f: InsuranceFacts, corpus: dict[str, Citation]) -> Found:
    note = "" if f.insurer_told_on else "The insurer has not been told yet, so its dates assume it is told on the day being checked."
    return Found([engine.section45_check(f.policy_start, f.date_of_death), engine.claim_timeline(f.insurer_told_on or f.today)], note)


def _ombudsman(f: ComplaintFacts, corpus: dict[str, Citation]) -> Found:
    if f.institution == "insurer":
        return Found([engine.insurer_path()])
    if f.unsatisfactory_reply_on:
        return Found([engine.ombudsman_after_reply(f.complained_on, f.unsatisfactory_reply_on)])
    return Found([engine.ombudsman_dates(f.complained_on)])


def _law(f: LawFacts, corpus: dict[str, Citation]) -> Found:
    entry = corpus.get(f.citation_id)
    if entry is None:
        raise BadInput("citation_id: not in the corpus. Use an id from a result or from list_sources. Do not make up a source.")
    return Found([], extra={"law": {
        "citation_id": entry.citation_id, "instrument": entry.instrument, "para": entry.para, "source_url": entry.source_url,
        "exact_text": entry.verbatim_text.strip() or None, "our_summary": entry.plain_summary, "checked_by_a_lawyer": entry.verified}},
        note="" if entry.verbatim_text.strip() else "The exact text is not held yet. Do not quote this source.")


def _sources(f: NoFacts, corpus: dict[str, Citation]) -> Found:
    return Found([], extra={"sources": [_source(c) for c in corpus.values()]})


# --- The list of tools ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """One check: what it is for, the facts it needs and the code that runs it."""

    title: str
    description: str
    facts: type[Facts]
    run: Callable[[Any, dict[str, Citation]], Found]


TOOLS: dict[str, Tool] = {
    "check_identity": Tool("Compare a name with a bank record", "Whether a bank or lender record is about the person who died, when "
                           "the spelling differs.", IdentityFacts, _identity),
    "route_account": Tool("Find the route for a bank deposit", "Which RBI procedure applies when claiming a deceased person's bank "
                          "deposit, which papers it needs, and whether extra papers the bank asks for are lawful.", RouteFacts, _route),
    "check_deadline": Tool("Check if the bank is late", "Whether the bank is late in settling a deceased person's deposit and the least "
                           "compensation it owes. The bank's time limit starts only when it has every paper.", DeadlineFacts, _deadline),
    "heir_shares": Tool("Work out the heirs' shares", "Who inherits and in what shares. Works out Hindu men who left no Will; other "
                        "cases go to a human.", SharesFacts, _shares),
    "audit_loan": Tool("Check a loan demand", "What a family member owes on a deceased person's loan, which charges cannot be "
                       "collected and what the loan's life cover should pay.", LoanFacts, _audit_loan),
    "check_recovery_conduct": Tool("Check calls, visits and threats", "Whether a lender's contact with the family after the death broke "
                                   "RBI's rules, or came during bereavement.", ConductFacts, _conduct),
    "check_insurance": Tool("Check a life cover claim", "Whether the insurer can refuse a life cover claim, and by when it must settle.",
                            InsuranceFacts, _insurance),
    "ombudsman_dates": Tool("Find the Ombudsman dates", "When the family can go to the RBI Ombudsman after complaining to a bank or "
                            "lender, and the last date. For an insurer, the path to follow.", ComplaintFacts, _ombudsman),
    "lookup_law": Tool("Read a legal source", "The exact text and origin of a source named in a result.", LawFacts, _law),
    "list_sources": Tool("List the legal sources", "Every legal source these checks use.", NoFacts, _sources),
}


def _source(entry: Citation) -> dict:
    return {"citation_id": entry.citation_id, "instrument": entry.instrument, "para": entry.para,
            "exact_text_held": bool(entry.verbatim_text.strip()), "checked_by_a_lawyer": entry.verified}


def _explain(exc: ValidationError) -> str:
    """What is wrong with the input, without repeating any value."""
    missing, lines = [], []
    for error in exc.errors(include_input=False, include_url=False, include_context=False)[:20]:
        place = ".".join(str(x)[:40] for x in error["loc"])
        if error["type"] == "missing" and place == "assumed":
            lines.append("assumed: name the facts the family did not state, or give an empty list if they told you everything")
            continue
        if error["type"] == "missing":
            missing.append(place)
            continue
        reason = "not a field of this tool" if error["type"] == "extra_forbidden" else error["msg"].removeprefix("Value error, ")
        lines.append(f"{place}: {reason}" if place else reason)
    if missing:
        lines.append(f"Missing: {', '.join(missing)}. Ask the family for these; do not guess")
    return "; ".join(lines)


# How each fact is shown to the family: its label, and the words for "null", an empty list or an amount of zero.
FACT_WORDS: dict[str, tuple[str, str]] = {
    "on_date": ("Checked for", "today"),
    "name_of_deceased": ("Name of the person who died", ""), "name_on_record": ("Name on the record", ""),
    "pan_matches": ("The PAN matches", ""), "date_of_birth_matches": ("The date of birth matches", ""),
    "amount": ("Amount", "none"), "bank_type": ("Type of bank", ""), "nominee": ("Nominee", "none"),
    "other_deposits_without_nominee": ("Other deposits at this bank without a nominee", "none"),
    "will": ("Will", ""), "in_dispute": ("The heirs disagree, or someone disputes the Will", ""),
    "papers_complete_on": ("The bank had every paper on", "no date given"), "papers_asked_for": ("Extra papers the bank asked for", "none"),
    "paid_on": ("The bank paid on", "not paid yet"), "delay_caused_by_family": ("The family caused the delay", ""),
    "religion": ("Religion of the person who died", ""), "gender": ("Gender of the person who died", ""), "heirs": ("Close relatives", "none"),
    "every_close_relative_is_listed": ("Every close relative is listed", ""),
    "person_asked_to_pay": ("Person asked to pay", ""), "person_signed_the_loan": ("That person signed the loan", ""),
    "loan_taken_on": ("Loan taken on", ""), "principal": ("Principal demanded", "none"), "interest": ("Interest demanded", "none"),
    "charges": ("Other charges demanded", "none"), "insurer_of_loan_cover": ("Insurer of the loan's life cover", "no life cover"),
    "estate_value": ("Value of what the person left", "not known"), "more_than_one_lender": ("Other lenders also claim money", ""),
    "date_of_death": ("Date of death", ""), "person_contacted": ("Person contacted", ""), "events": ("Contacts by the lender", "none"),
    "policy_start": ("Policy started on", ""), "insurer_told_on": ("The insurer was told on", "not told yet"),
    "institution": ("Complaint against the", ""), "complained_on": ("Complaint sent on", ""),
    "unsatisfactory_reply_on": ("Reply that did not help", "none"),
}
_WILL_WORDS = {"none": "no Will", "uncontested": "yes, nobody disputes it", "contested": "yes, and someone disputes it"}


def _row_words(row: Facts) -> str:
    """One relative, charge or contact in words."""
    if isinstance(row, HeirFacts):
        return f"{row.name} ({row.relation}, {({True: 'adult', False: 'under 18', None: 'age not known'})[row.is_adult]})"
    if isinstance(row, ChargeFacts):
        listed = {True: "in", False: "not in", None: "not known if it is in"}[row.in_key_facts_statement]
        return f"{row.label}, {engine.rupees(row.amount) if row.amount else 'no amount'} ({listed} the Key Facts Statement)"
    at = f" at {row.at:%H:%M}" if row.at else ", time not known" if row.kind in {"CALL", "VISIT"} else ""
    return f"{builder.EVENTS[row.kind]}, {row.on:%d %b %Y}{at}"


def _value_words(field: str, value: Any, empty: str) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not value:  # null, zero or an empty list
        return empty
    if isinstance(value, list):
        return "; ".join(builder.DEMANDS[x] if isinstance(x, str) else _row_words(x) for x in value)
    if isinstance(value, date):
        return f"{value:%d %b %Y}"
    if isinstance(value, int):
        return engine.rupees(value)
    return _WILL_WORDS[value] if field == "will" else value


def facts_used(facts: FamilyFacts) -> list[str]:
    """Every fact a result rests on, also the ones left at their default, so the family can spot a wrong or invented one."""
    shown = {name: FACT_WORDS[name] for name in facts.names()}
    return [f"{label}: {_value_words(name, getattr(facts, name), empty)}{' (assumed)' if name in facts.assumed else ''}"
            for name, (label, empty) in shown.items()]


# What an agent may assume, as long as the result marks it. Every other fact decides the answer, so a new field is refused by default.
_ONLY_BLANK = {"papers_complete_on", "papers_asked_for", "insurer_of_loan_cover", "estate_value", "more_than_one_lender"}
_ONLY_A_LABEL = {"person_asked_to_pay", "person_contacted"}


def _undecided(facts: FamilyFacts) -> list[str]:
    """Assumed facts that decide the answer."""
    def harmless(name: str) -> bool:
        if name == "on_date":
            return getattr(facts, name) in {None, builder.today_in_india()}
        return name in _ONLY_A_LABEL or (name in _ONLY_BLANK and not getattr(facts, name))
    return [name for name in facts.names() if name in facts.assumed and not harmless(name)]


def _check(tool: Tool, facts: Facts, disputed: bool, corpus: dict[str, Citation]) -> tuple[Found, list[str]]:
    """Run the check, unless it would rest on a guess. Returns what it found and the facts behind it."""
    if not isinstance(facts, FamilyFacts):
        return tool.run(facts, corpus), []
    guessed = _undecided(facts)
    if guessed and disputed:
        return Found([_handoff()]), []
    if guessed:
        raise BadInput(f"Nothing was checked. The family did not state: {', '.join(guessed)}. The answer depends on this. Ask them, and "
                       "do not answer yet, not even as an example. If they do not know, the bank, lender or insurer may be able to say")
    return tool.run(facts, corpus), facts_used(facts)


def _finding(result: RuleResult) -> dict:
    """One result in words. The engine's own label for the account means nothing to a caller."""
    question, conclusion, step = (x.replace("account A", "this account") for x in (result.issue, result.conclusion, result.action_required))
    return {"question": question, "conclusion": conclusion, "next_step": step, "citation_ids": result.citation_ids}


def _disputed(tool: Tool, arguments: dict[str, Any]) -> bool:
    """True if the caller reports a dispute to a tool that asks about one."""
    fields = tool.facts.model_fields
    return ("in_dispute" in fields and arguments.get("in_dispute") is True) or ("will" in fields and arguments.get("will") == "contested")


def call(name: str, arguments: dict[str, Any], corpus: dict[str, Citation]) -> dict:
    """Run one check. Raises KeyError for an unknown tool and BadInput for facts that cannot be used."""
    tool = TOOLS[name]
    disputed = _disputed(tool, arguments)
    try:
        found, used = _check(tool, tool.facts.model_validate_json(json.dumps(arguments)), disputed, corpus)
    except ValidationError as exc:
        if not disputed:
            raise BadInput(_explain(exc)) from None
        found, used = Found([_handoff()]), []  # a dispute stops the case whatever else is missing, so do not ask for more facts
    needs_human = any(r.hitl for r in found.results)
    cited = list(dict.fromkeys(c for r in found.results for c in r.citation_ids))
    return {
        "needs_human": needs_human,
        **({"stop": STOP} if needs_human else {}),
        "findings": [_finding(r) for r in found.results],
        **({"note": found.note} if found.note else {}),
        **(found.extra or {}),
        **({"facts_used": used, "confirm": CONFIRM} if used else {}),
        "cited_sources": [_source(corpus[c]) for c in cited],
        "notice": NOTICE,
    }

"""Typed case facts (input) and rule results (output)."""
import json
import logging
from datetime import date, time
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)


class CaseLoadError(Exception):
    """Raised when a case file is missing or invalid."""


class Strict(BaseModel):
    """Base model: unknown fields are errors, so typos in data files are caught."""

    model_config = ConfigDict(extra="forbid")


class BankType(StrEnum):
    COMMERCIAL = "commercial"
    COOPERATIVE = "cooperative"


class WillStatus(StrEnum):
    NONE = "none"
    UNCONTESTED = "uncontested"
    CONTESTED = "contested"


class Deceased(Strict):
    name: str
    dob: date
    pan: str
    date_of_death: date
    religion: str
    gender: str
    place_of_death: str = ""
    will: WillStatus = WillStatus.NONE


class Heir(Strict):
    name: str
    relation: str
    age: int | None = Field(None, ge=0)
    adult: bool | None = None  # used only when the age is not known

    @property
    def is_adult(self) -> bool | None:
        """True or False, or None if not known."""
        return self.adult if self.age is None else self.age >= 18

    @property
    def age_text(self) -> str:
        """Age in words, for screens and documents."""
        if self.age is not None:
            return str(self.age)
        return {True: "adult", False: "under 18", None: "age not known"}[self.adult]


class Claim(Strict):
    documents_submitted: list[str] = []
    documents_complete_on: date | None = None
    settled_on: date | None = None
    delay_attributable_to_bank: bool = True
    bank_demands: list[str] = []
    bank_remark: str = ""
    grievance_date: date | None = None  # when the family complained to this bank


class Account(Strict):
    account_id: str
    bank_name: str
    bank_type: BankType
    amount: int = Field(gt=0)
    components: dict[str, int] = {}
    nominee: str | None = None
    name_on_record: str
    pan_on_record: str
    dob_on_record: date
    claim: Claim | None = None

    @model_validator(mode="after")
    def _components_add_up(self) -> "Account":
        if self.components and sum(self.components.values()) != self.amount:
            raise ValueError("account components do not add up to amount")
        return self


class Charge(Strict):
    code: str
    label: str
    amount: int = Field(ge=0)
    explicit_consent: bool = False


class CreditLife(Strict):
    policy_number: str
    insurer: str
    policy_start: date


class RecoveryEvent(Strict):
    """A contact or statement by the lender or its agent."""

    kind: str
    on: date
    at: time | None = None
    description: str = ""


class LoanDemand(Strict):
    notice_date: date
    demanded_from: str
    total: int = Field(ge=0)
    principal: int = Field(ge=0)
    interest: int = Field(ge=0)
    charges: list[Charge] = []

    @model_validator(mode="after")
    def _parts_add_up(self) -> "LoanDemand":
        if self.principal + self.interest + sum(c.amount for c in self.charges) != self.total:
            raise ValueError("demand parts do not add up to total")
        return self


class Loan(Strict):
    lender: str
    sourced_via: str = ""
    sanctioned_on: date
    sanctioned_amount: int = Field(gt=0)
    kfs_charge_codes: list[str] = []
    credit_life: CreditLife | None = None
    co_borrowers: list[str] = []
    guarantors: list[str] = []
    demand: LoanDemand
    recovery_events: list[RecoveryEvent] = []
    grievance_date: date | None = None  # when the family complained to this lender


class CaseFile(Strict):
    case_id: str
    title: str
    disclaimer: str
    as_of_date: date
    deceased: Deceased
    heirs: list[Heir]
    dispute_among_heirs: bool = False
    dispute_note: str = ""
    accounts: list[Account] = []
    loan: Loan | None = None
    other_loans: list[Loan] = []
    grievance_date: date | None = None
    bereavement_until: date | None = None  # the family's own date, if they give one
    applicant: str = ""  # who signs the bank letters; empty means the person the lender asks, or the first heir
    not_sure: list[str] = []  # facts the family does not know yet; names are explained in backend/family_facts.py

    @model_validator(mode="after")
    def _loans_are_distinct(self) -> "CaseFile":
        names = [loan.lender for loan in self.loans]
        if self.other_loans and self.loan is None:
            raise ValueError("other_loans needs a first loan")
        if len(set(names)) != len(names):
            raise ValueError("give each loan a different lender name")
        return self

    @property
    def loans(self) -> list[Loan]:
        """Every loan, the main one first."""
        return ([self.loan] if self.loan else []) + self.other_loans

    def with_co_borrower(self, name: str, enabled: bool, lender: str | None = None) -> "CaseFile":
        """Return a copy with `name` added to or removed from the co-borrowers of one lender's loan, or of every loan."""
        def updated(loan: Loan) -> Loan:
            if lender not in (None, loan.lender):
                return loan
            others = [n for n in loan.co_borrowers if n != name]
            return loan.model_copy(update={"co_borrowers": others + [name] if enabled else others})

        return self.model_copy(update={"loan": updated(self.loan) if self.loan else None,
                                       "other_loans": [updated(loan) for loan in self.other_loans]})


class RuleResult(Strict):
    """One legal outcome. Rule text is never stored here; it is looked up by citation ID."""

    rule_id: str
    issue: str
    citation_ids: list[str] = []
    facts_used: dict[str, Any] = {}
    conclusion: str
    action_required: str = ""
    hitl: bool = False
    outputs: dict[str, Any] = {}


class IdentityResult(Strict):
    verdict: str
    name_score: float
    raw_token_sort: float
    pan_match: bool
    dob_match: bool


class CaseOutcome(Strict):
    """Everything the UI needs for one case."""

    case_id: str
    results: list[RuleResult]
    identity: list[IdentityResult] = []
    readiness_before: int | None = None
    readiness_after: int | None = None
    hitl: bool = False
    drafting_allowed: bool = True

    def get(self, rule_id: str, account_id: str | None = None, lender: str | None = None) -> RuleResult | None:
        """Return the first result for a rule, optionally for one account or one lender."""
        for result in self.results:
            facts = result.facts_used
            if (result.rule_id == rule_id and account_id in (None, facts.get("account_id"))
                    and lender in (None, facts.get("lender"))):
                return result
        return None

    def ombudsman_for(self, institution: str) -> RuleResult | None:
        """Ombudsman dates for one bank or lender, or the shared dates if all complaints went on the same day."""
        dates = [r for r in self.results if r.rule_id == "OMB-01"]
        return next((r for r in dates if r.facts_used.get("institution", institution) == institution), None)


def load_case(path: Path) -> CaseFile:
    """Read and validate a case file."""
    try:
        return CaseFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error("Could not load case %s: %s", path.name, exc)
        raise CaseLoadError(f"Could not load case file {path.name}") from exc

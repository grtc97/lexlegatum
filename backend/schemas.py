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
    age: int = Field(ge=0)


class Claim(Strict):
    documents_submitted: list[str] = []
    documents_complete_on: date | None = None
    settled_on: date | None = None
    delay_attributable_to_bank: bool = True
    bank_demands: list[str] = []
    bank_remark: str = ""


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
    grievance_date: date | None = None

    def with_co_borrower(self, name: str, enabled: bool) -> "CaseFile":
        """Return a copy with `name` added to or removed from the loan's co-borrowers."""
        if self.loan is None:
            return self
        others = [n for n in self.loan.co_borrowers if n != name]
        loan = self.loan.model_copy(update={"co_borrowers": others + [name] if enabled else others})
        return self.model_copy(update={"loan": loan})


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

    def get(self, rule_id: str, account_id: str | None = None) -> RuleResult | None:
        """Return the first result for a rule, optionally for one account."""
        for result in self.results:
            if result.rule_id == rule_id and account_id in (None, result.facts_used.get("account_id")):
                return result
        return None


def load_case(path: Path) -> CaseFile:
    """Read and validate a case file."""
    try:
        return CaseFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error("Could not load case %s: %s", path.name, exc)
        raise CaseLoadError(f"Could not load case file {path.name}") from exc

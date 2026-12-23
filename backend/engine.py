"""Rules engine. Plain Python decides every legal outcome and names its citations."""
import logging
from datetime import date, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from backend import config, ds
from backend.dated_values import legal, legal_int, starts
from backend.schemas import (
    Account, BankType, CaseFile, CaseOutcome, Charge, IdentityResult, Loan, RecoveryEvent, RuleResult, WillStatus,
)

logger = logging.getLogger(__name__)

NOMINEE_DOCS = ["ANNEX_I_A", "DEATH_CERTIFICATE", "NOMINEE_OVD"]
HEIR_PROOF = "ANNEX_I_E_OR_LEGAL_HEIR_CERTIFICATE"
SIMPLIFIED_DOCS = ["ANNEX_I_B", "DEATH_CERTIFICATE", "CLAIMANT_OVD", "ANNEX_I_C", "ANNEX_I_D", HEIR_PROOF]
WILL_DOCS = ["ANNEX_I_B", "DEATH_CERTIFICATE", "CLAIMANT_OVD", "ANNEX_I_C", "ANNEX_I_D"]
ALL_PAPERS = list(dict.fromkeys(NOMINEE_DOCS + SIMPLIFIED_DOCS))  # "the bank has every paper", on any route
# A demand for either form of heirship proof is within para 10(a), so it is never flagged.
NEVER_FLAGGED = {"ANNEX_I_E", "LEGAL_HEIR_CERTIFICATE"}
CLASS_I_IN_SCOPE = {"widow", "son", "daughter", "mother"}
NOT_CLASS_I = {"father", "brother", "sister"}
PREDECEASED_LINE = {"grandchild", "widow_of_predeceased_son", "child_of_predeceased_child"}


def rupees(amount: int | Decimal) -> str:
    """Format rupees with Indian digit grouping."""
    digits = str(int(amount))
    if len(digits) <= 3:
        return f"₹{digits}"
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return f"₹{','.join(groups)},{tail}"


def _add_years(start: date, years: int) -> date:
    """Same calendar day `years` later; 29 Feb becomes 28 Feb."""
    try:
        return start.replace(year=start.year + years)
    except ValueError:
        return start.replace(year=start.year + years, day=28)


def _months_between(start: date, end: date) -> int:
    """Completed months between two dates."""
    return (end.year - start.year) * 12 + end.month - start.month - (end.day < start.day)


# --- Bank deposits -----------------------------------------------------------

def is_contested(case: CaseFile) -> bool:
    """True where heirs dispute, or a Will is contested."""
    return case.dispute_among_heirs or case.deceased.will == WillStatus.CONTESTED


def _aggregate_without_nominee(account: Account, case: CaseFile) -> int:
    """Total without a nominee at the same bank; the threshold applies to the aggregate."""
    others = [a.amount for a in case.accounts if a.account_id != account.account_id
              and a.bank_name == account.bank_name and not a.nominee]
    return account.amount + sum(others)


def _claim_date(account: Account, as_of: date) -> date:
    """The date whose limits apply to a claim: when the papers were complete, or today if they are not yet."""
    return account.claim.documents_complete_on if account.claim and account.claim.documents_complete_on else as_of


def _before_the_rules(account: Account, on: date) -> RuleResult | None:
    """DATE-01: the claim is older than the limits this app holds, so a person must check it."""
    start = starts("settlement_days")
    if on >= start:
        return None
    return RuleResult(
        rule_id="DATE-01", issue=f"Do RBI's 2025 Directions apply to account {account.account_id}?",
        citation_ids=["RBI-DC25-TAT"], facts_used={"account_id": account.account_id, "claim_date": on}, hitl=True,
        conclusion=(f"Not certain. The claim dates from {on:%d %b %Y}, and banks had until {start:%d %b %Y} to put RBI's 2025 "
                    "Directions in place. A person must check which rules applied."),
        action_required="Hand over to legal aid or an advocate.",
    )


def route_deposit(account: Account, case: CaseFile) -> RuleResult:
    """DEP-01 to DEP-05 and DEP-07: which settlement route applies to this account."""
    facts = {"account_id": account.account_id, "amount": account.amount,
             "bank_type": str(account.bank_type), "nominee": account.nominee}
    issue = f"Which procedure applies to account {account.account_id}?"
    if is_contested(case):
        return RuleResult(
            rule_id="DEP-05", issue=issue, citation_ids=["RBI-DC25-DISP"],
            facts_used={**facts, "dispute": case.dispute_note or "yes"}, hitl=True,
            conclusion=("The claim is contested, so the simplified route is closed. The bank settles only on probate, letter of "
                        "administration, succession certificate or a court order."),
            action_required="Hand over to legal aid or an advocate.",
        )
    if early := _before_the_rules(account, _claim_date(account, case.as_of_date)):
        return early
    if account.nominee:
        return RuleResult(
            rule_id="DEP-01", issue=issue, facts_used=facts,
            citation_ids=["RBI-DC25-NOM", "BR-45ZA", "SC-TALWAR10", "SC-YEZDANI23"],
            conclusion=(f"Nominee route. {account.nominee} can collect {rupees(account.amount)} "
                        "but holds it as trustee for the legal heirs."),
            action_required="Submit the nominee claim documents; no succession certificate, indemnity or surety.",
            outputs={"trustee": account.nominee, "prescribed_documents": NOMINEE_DOCS},
        )
    if case.deceased.will == WillStatus.UNCONTESTED:
        return RuleResult(
            rule_id="DEP-07", issue=issue, citation_ids=["RBI-DC25-WILL", "RBI-DC25-DISP"], facts_used=facts,
            conclusion=("The default is probate or letter of administration. The bank may, at its discretion, act on the "
                        "Will without probate if that is lawful, no heir or beneficiary disputes it and the bank is "
                        "satisfied it is genuine. No third-party surety can be insisted on."),
            action_required=("Ask the bank to act without probate, offering Annex I-C and, if applicable, Annex I-D; "
                             "otherwise apply for probate or letter of administration."),
            outputs={"prescribed_documents": WILL_DOCS},
        )
    commercial = account.bank_type == BankType.COMMERCIAL
    limit = legal_int(f"simplified_limit_{'commercial' if commercial else 'cooperative'}", _claim_date(account, case.as_of_date))
    total = _aggregate_without_nominee(account, case)
    facts["aggregate_amount"] = total
    if total <= limit:
        return RuleResult(
            rule_id="DEP-02" if commercial else "DEP-03", issue=issue, citation_ids=["RBI-DC25-SIMP"],
            facts_used={**facts, "limit": limit},
            conclusion=(f"Simplified route: {rupees(total)} is within the {rupees(limit)} limit (a bank may set a higher one). "
                        "No succession certificate and no third-party surety."),
            action_required=("Submit Annex I-B, death certificate, claimants' OVD, Annex I-C, Annex I-D, and either Annex I-E "
                             "or a legal heir certificate."),
            outputs={"prescribed_documents": SIMPLIFIED_DOCS},
        )
    return RuleResult(
        rule_id="DEP-04", issue=issue, citation_ids=["RBI-DC25-SIMP", "ISA-372"],
        facts_used={**facts, "limit": limit},
        conclusion=(f"{rupees(total)} is above the {rupees(limit)} limit. The bank settles on a succession "
                    "certificate, or on a legal heir certificate or sworn Annex I-E affidavit with the other forms; "
                    "in the second case it may ask for a third-party surety."),
        action_required="Compare the two options with legal help before applying to court.",
        outputs={"prescribed_documents": []},
    )


def flag_unlawful_demands(account: Account, route: RuleResult) -> RuleResult | None:
    """DEP-06: the bank asked for something its route does not prescribe."""
    if account.claim is None or route.rule_id not in {"DEP-01", "DEP-02", "DEP-03"}:
        return None
    prescribed = route.outputs["prescribed_documents"]
    unlawful = [d for d in account.claim.bank_demands if d not in prescribed and d not in NEVER_FLAGGED]
    if not unlawful:
        return None
    labels = " and ".join(d.replace("_", " ").lower() for d in unlawful)
    return RuleResult(
        rule_id="DEP-06", issue="Can the bank demand these extra documents?",
        citation_ids=route.citation_ids[:1],
        facts_used={"account_id": account.account_id, "bank_remark": account.claim.bank_remark},
        conclusion=f"No. The demand for {labels} is unlawful on this route.",
        action_required="Send an Objection & Grievance by Legal Heir to the bank.",
        outputs={"unlawful_demands": unlawful},
    )


# --- Heirs -------------------------------------------------------------------

def heir_shares(case: CaseFile) -> RuleResult:
    """HEIR-01 shares for a Hindu male intestate; anything else is HEIR-02."""
    issue = "Who inherits, and in what shares?"
    deceased = case.deceased
    relations = [h.relation for h in case.heirs]
    facts = {"religion": deceased.religion, "gender": deceased.gender,
             "will": str(deceased.will), "heirs": {h.name: h.relation for h in case.heirs}}
    out_of_scope = (
        deceased.religion.lower() != "hindu"
        or deceased.gender.lower() != "male"
        or deceased.will != WillStatus.NONE
        or any(h.is_adult is False for h in case.heirs)
        or any(r in PREDECEASED_LINE for r in relations)
        or any(r not in CLASS_I_IN_SCOPE | NOT_CLASS_I for r in relations)
        or not any(r in CLASS_I_IN_SCOPE for r in relations)
    )
    if out_of_scope:
        citations = ["HSA-15"] if deceased.religion.lower() == "hindu" and deceased.gender.lower() == "female" else []
        return RuleResult(
            rule_id="HEIR-02", issue=issue, citation_ids=citations, facts_used=facts, hitl=True,
            conclusion="This succession is outside the automated scope.",
            action_required="Hand over to legal aid or an advocate.",
        )
    unknown = [h.name for h in case.heirs if h.is_adult is None]
    if unknown:
        return RuleResult(
            rule_id="HEIR-02", issue=issue, citation_ids=[], facts_used=facts, hitl=True,
            conclusion=(f"Not worked out yet: it is not known if {' and '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} 18 "
                        "or older. A child's share needs a person to handle it."),
            action_required="Find out the age and update the case, or contact legal aid.",
        )
    widows = relations.count("widow")
    single = [h for h in case.heirs if h.relation in CLASS_I_IN_SCOPE - {"widow"}]
    stirpes = len(single) + (1 if widows else 0)
    shares = {}
    for heir in case.heirs:
        if heir.relation == "widow":
            shares[heir.name] = str(Fraction(1, stirpes * widows))
        elif heir in single:
            shares[heir.name] = str(Fraction(1, stirpes))
    summary = ", ".join(f"{name} {share}" for name, share in shares.items())
    left_out = [h for h in case.heirs if h.name not in shares]
    names = " and ".join(f"{h.name} ({h.relation.replace('_', ' ')})" for h in left_out)
    note = (f" {names} {'take' if len(left_out) > 1 else 'takes'} no share, because Class I heirs come first and "
            f"{'they are' if len(left_out) > 1 else 'this relative is'} not in Class I.") if left_out else ""
    return RuleResult(
        rule_id="HEIR-01", issue=issue, citation_ids=["HSA-8", "HSA-10", "HSA-SCH"], facts_used=facts,
        conclusion=f"Class I heirs inherit together: {summary}.{note}",
        action_required="Name all Class I heirs in every claim.",
        outputs={"shares": shares, "left_out": [h.name for h in left_out]},
    )


def split_amount(amount: int, shares: dict[str, str]) -> dict[str, int]:
    """Split whole rupees by share; leftover rupees go to the first heirs so nothing is lost."""
    parts = {name: int(amount * Fraction(share)) for name, share in shares.items()}
    leftover = amount - sum(parts.values())
    for name in list(parts)[:leftover]:
        parts[name] += 1
    return parts


# --- Deadlines, compensation and escalation ----------------------------------

def settlement_deadline(account: Account, as_of: date, bank_rate: Decimal | None = None) -> RuleResult | None:
    """TAT-01 (in time) or TAT-02 (late, with compensation). None until documents are complete.

    The Bank Rate is the one on the date all documents were received (para 33). It comes from the dated table unless
    `bank_rate` is given.
    """
    claim = account.claim
    if claim is None or claim.documents_complete_on is None:
        return None
    received = claim.documents_complete_on
    if early := _before_the_rules(account, received):
        return early
    due = received + timedelta(days=legal_int("settlement_days", received))
    end = claim.settled_on or as_of
    facts = {"account_id": account.account_id, "documents_complete_on": claim.documents_complete_on, "as_of": end}
    issue = f"Is the bank late on account {account.account_id}?"
    if claim.settled_on and end <= due:
        return RuleResult(
            rule_id="TAT-01", issue=issue, citation_ids=["RBI-DC25-TAT"], facts_used=facts,
            conclusion=f"No. The bank paid on {end:%d %b %Y}, within the 15-day window.",
            outputs={"due_date": due, "settled": True},
        )
    if end <= due:
        days_left = (due - end).days
        return RuleResult(
            rule_id="TAT-01", issue=issue, citation_ids=["RBI-DC25-TAT"], facts_used=facts,
            conclusion=(f"The bank received complete documents on {claim.documents_complete_on:%d %b %Y}. It is within the "
                        f"15-day window; {days_left} days left."),
            action_required=f"Follow up by {due:%d %b %Y}.", outputs={"due_date": due, "days_left": days_left},
        )
    delay_days = (end - due).days
    bank_rate = bank_rate or legal("bank_rate", received)
    rate = bank_rate + legal("compensation_margin", received)
    per_day = Decimal(account.amount) * rate / 100 / 365
    owed = claim.delay_attributable_to_bank
    paid = f" The bank paid on {end:%d %b %Y}." if claim.settled_on else ""
    compensation = int((per_day * delay_days).quantize(Decimal("1"), ROUND_HALF_UP)) if owed else 0
    conclusion = (
        f"Due {due:%d %b %Y}; {delay_days} days late. Compensation of at least {rupees(compensation)} at {rate}% a year."
        if owed else f"Due {due:%d %b %Y}; {delay_days} days late, but the delay is not attributable to the bank."
    ) + paid
    return RuleResult(
        rule_id="TAT-02", issue=issue, citation_ids=["RBI-DC25-TAT", "RBI-DC25-COMP"],
        facts_used={**facts, "amount": account.amount, "bank_rate": bank_rate},
        conclusion=conclusion,
        action_required="Claim the delay compensation in the grievance." if owed else "Follow up with the bank.",
        outputs={"due_date": due, "delay_days": delay_days, "rate_percent": rate,
                 "per_day": per_day if owed else Decimal("0"), "compensation": compensation,
                 "settled": bool(claim.settled_on)},
    )


def locker_penalty(days_late: int, on: date | None = None) -> RuleResult:
    """TAT-03: penalty where the locker timeline was missed, at the rate on `on` (today if not given)."""
    penalty = max(0, days_late) * legal_int("locker_penalty_per_day", on or date.today())
    return RuleResult(
        rule_id="TAT-03", issue="Is a locker penalty payable?", citation_ids=["RBI-DC25-LOCK"],
        facts_used={"days_late": days_late}, conclusion=f"Locker penalty {rupees(penalty)}.",
        outputs={"penalty": penalty},
    )


def _ombudsman_days(grievance_on: date) -> tuple[int, int]:
    """Waiting and filing days. A complaint filed now falls under the 2026 Scheme even if the grievance is older."""
    on = max(grievance_on, starts("ombudsman_wait_days"))
    return legal_int("ombudsman_wait_days", on), legal_int("ombudsman_filing_days", on)


def ombudsman_dates(grievance_on: date, institution: str = "") -> RuleResult:
    """OMB-01: earliest and last dates for the RBI Ombudsman, assuming no reply."""
    wait, filing = _ombudsman_days(grievance_on)
    eligible = grievance_on + timedelta(days=wait)
    file_by = eligible + timedelta(days=filing)
    return RuleResult(
        rule_id="OMB-01", issue="When can the family go to the RBI Ombudsman?", citation_ids=["RBIOS26"],
        facts_used={"grievance_on": grievance_on, **({"institution": institution} if institution else {})},
        conclusion=(f"{institution}: eligible" if institution else "Eligible")
        + f" from {eligible:%d %b %Y} if there is no satisfactory reply; file by {file_by:%d %b %Y}.",
        action_required="Send the grievance to the institution first.",
        outputs={"eligible_on": eligible, "file_by": file_by},
    )


def ombudsman_after_reply(grievance_on: date, replied_on: date) -> RuleResult:
    """OMB-01 after an unsatisfactory reply: no need to wait; 90 days from the later of day 30 or the reply."""
    wait, filing = _ombudsman_days(grievance_on)
    file_by = max(grievance_on + timedelta(days=wait), replied_on) + timedelta(days=filing)
    return RuleResult(
        rule_id="OMB-01", issue="What if the reply is not satisfactory?", citation_ids=["RBIOS26"],
        facts_used={"grievance_on": grievance_on, "replied_on": replied_on},
        conclusion=(f"The family can go to the RBI Ombudsman now, from {replied_on:%d %b %Y}, and should file by "
                    f"{file_by:%d %b %Y}."),
        action_required="Attach the grievance and the reply.",
        outputs={"eligible_on": replied_on, "file_by": file_by},
    )


def grievance_results(case: CaseFile) -> list[RuleResult]:
    """Ombudsman dates: one shared result, or one per institution when they were not all told on the same day."""
    dates = {a.bank_name: a.claim.grievance_date or case.grievance_date for a in case.accounts if a.claim}
    dates |= {loan.lender: loan.grievance_date or case.grievance_date for loan in case.loans}
    sent = {name: on for name, on in dates.items() if on} or ({"": case.grievance_date} if case.grievance_date else {})
    everyone = len(sent) == max(len(dates), 1)  # a complaint to one institution starts no clock for the others
    if everyone and len(set(sent.values())) == 1:
        return [ombudsman_dates(next(iter(sent.values())))]
    return [ombudsman_dates(on, name) for name, on in sent.items()]


def insurer_path() -> RuleResult:
    """OMB-02: escalation path for a grievance against the insurer."""
    return RuleResult(
        rule_id="OMB-02", issue="How is an insurer grievance escalated?", citation_ids=["IOB-RULES17"],
        conclusion="Insurer's grievance officer, then Bima Bharosa, then the Insurance Ombudsman.",
        action_required="Write to the insurer's grievance officer first.",
    )


# --- Loan and recovery -------------------------------------------------------

def _is_contract_party(loan: Loan) -> bool:
    """True if the person the demand targets signed the loan as co-borrower or guarantor."""
    return loan.demand.demanded_from in loan.co_borrowers + loan.guarantors


def _unlisted_charges(loan: Loan) -> list[Charge]:
    """Demanded charges that are neither in the KFS nor explicitly consented to. Older loans are outside this rule."""
    if loan.sanctioned_on < config.KFS_RULE_FROM:
        return []
    return [c for c in loan.demand.charges if c.code not in loan.kfs_charge_codes and not c.explicit_consent]


def _uncovered_dues(loan: Loan) -> int:
    """Dues left after unlisted charges and credit-life-covered principal are removed."""
    principal = 0 if loan.credit_life else loan.demand.principal
    listed = sum(c.amount for c in loan.demand.charges) - sum(c.amount for c in _unlisted_charges(loan))
    return principal + loan.demand.interest + listed


def estate_value(case: CaseFile) -> int | None:
    """Value of the assets listed on the case (deposits only today), or None if none are listed."""
    return sum(a.amount for a in case.accounts) or None


def _estate_sentence(rest: int, estate: int | None, several: bool) -> str:
    """What is payable from the estate, never more than the estate itself."""
    if estate is None or rest <= estate:
        text = f"Up to {rupees(rest)} is payable only from the estate."
    else:
        text = (f"Dues of {rupees(rest)} remain, but the estate listed is {rupees(estate)}, so up to {rupees(estate)} is "
                "payable, only from the estate.")
    if several and estate is not None:
        text += f" All lenders together cannot take more than the estate of {rupees(estate)}."
    return text


def heir_liability(loan: Loan, estate: int | None = None, several: bool = False) -> RuleResult:
    """LOAN-01 (heir only) or LOAN-02 (co-borrower or guarantor).

    `estate` is the value of the assets listed; the amount payable from the estate never exceeds it.
    """
    person, demand, rest = loan.demand.demanded_from, loan.demand, _uncovered_dues(loan)
    issue = f"Is {person} personally liable for {rupees(demand.total)}?"
    facts = {"demanded_from": person, "total": demand.total,
             "co_borrowers": loan.co_borrowers, "guarantors": loan.guarantors}
    if _is_contract_party(loan):
        exposure = demand.total - sum(c.amount for c in _unlisted_charges(loan))
        before_cover = " before any insurance payment" if loan.credit_life else ""
        return RuleResult(
            rule_id="LOAN-02", issue=issue, citation_ids=["CPC-50-2"], facts_used=facts,
            conclusion=(f"Yes. {person} signed the loan and is personally liable under the contract, up to "
                        f"{rupees(exposure)}{before_cover}. The estate limit protects an heir only."),
            action_required=("Claim the credit-life cover first and discuss repayment options." if loan.credit_life
                             else "Discuss repayment options with the lender."),
            outputs={"zero_flag": False, "own_assets_liability": exposure, "estate_only_max": 0,
                     "dues": rest},
        )
    return RuleResult(
        rule_id="LOAN-01", issue=issue, citation_ids=["CPC-50-2", "CPC-52"], facts_used=facts,
        conclusion=(f"{person}'s liability is ₹0 from own assets, capped at the estate. "
                    f"{_estate_sentence(rest, estate, several)}"),
        action_required="Send an Objection & Grievance by Legal Heir to the lender.",
        outputs={"zero_flag": True, "own_assets_liability": 0,
                 "estate_only_max": rest if estate is None else min(rest, estate), "dues": rest},
    )


def flag_unlisted_charges(loan: Loan) -> RuleResult | None:
    """LOAN-03: charges outside the KFS are not leviable without explicit consent."""
    charges = _unlisted_charges(loan)
    if not charges:
        return None
    amount = sum(c.amount for c in charges)
    return RuleResult(
        rule_id="LOAN-03", issue="Can the lender collect this charge?", citation_ids=["RBI-KFS"],
        facts_used={"charges": [c.label for c in charges], "kfs_charge_codes": loan.kfs_charge_codes},
        conclusion=f"{rupees(amount)} is not in the KFS and is not leviable without explicit consent.",
        action_required="Object to the charge.", outputs={"not_leviable": amount},
    )


def credit_life_claim(loan: Loan) -> RuleResult | None:
    """LOAN-04: principal covered by credit-life insurance."""
    if loan.credit_life is None:
        return None
    cover, principal = loan.credit_life, loan.demand.principal
    return RuleResult(
        rule_id="LOAN-04", issue="Should the family pay the outstanding principal?",
        citation_ids=["RBI-KFS", "IRDAI-PPI24"],
        facts_used={"policy_number": cover.policy_number, "insurer": cover.insurer, "principal": principal},
        conclusion=(f"{rupees(principal)} is to be claimed from {cover.insurer} under {cover.policy_number}. "
                    "Demanding it from the family is unfair while cover exists."),
        action_required="Intimate the insurer and the lender.", outputs={"credit_life_claim": principal},
    )


def is_outside_call_hours(at: time) -> bool:
    """True before 8 a.m. or after 7 p.m."""
    return not config.CALL_WINDOW_START <= at <= config.CALL_WINDOW_END


def _event_breach(event: RecoveryEvent, loan: Loan) -> str | None:
    """Breach code for one recovery event, or None."""
    if event.kind == "CALL":
        return "CALL_OUTSIDE_HOURS" if event.at and is_outside_call_hours(event.at) else None
    if event.kind == "VISIT":  # the hours for visits are written into the rules only from 2027
        late = event.on >= config.NEW_RECOVERY_RULES_FROM and event.at and is_outside_call_hours(event.at)
        return "VISIT_OUTSIDE_HOURS" if late else None
    if event.kind == "PERSONAL_LIABILITY_CLAIM" and _is_contract_party(loan):
        return None
    return event.kind


def recovery_conduct(loan: Loan) -> RuleResult | None:
    """LOAN-05: recovery-conduct breaches, citing the rules in force on each event date."""
    found = [(e, breach) for e in loan.recovery_events if (breach := _event_breach(e, loan))]
    if not found:
        return None
    citations = {"RBI-REC27" if e.on >= config.NEW_RECOVERY_RULES_FROM else "RBI-RA22" for e, _ in found}
    return RuleResult(
        rule_id="LOAN-05", issue="Did the lender's recovery conduct break the rules?",
        citation_ids=sorted(citations), facts_used={"events": [e.description for e, _ in found]},
        conclusion=f"{len(found)} recovery-conduct breach{'es' if len(found) > 1 else ''} found.",
        action_required="Complain to the lender's Grievance Redressal Officer.",
        outputs={"breaches": [breach for _, breach in found]},
    )


def bereavement_contact(loan: Loan, death: date, until: date | None = None) -> RuleResult | None:
    """LOAN-06: calls or visits during the family's bereavement, for events from 1 January 2027.

    RBI says such contact is to be avoided but sets no period, so this is kept apart from the counted breaches.
    """
    end = until or death + timedelta(days=config.BEREAVEMENT_DAYS)
    contacts = [e for e in loan.recovery_events if e.kind in {"CALL", "VISIT"}
                and e.on >= config.NEW_RECOVERY_RULES_FROM and death <= e.on <= end]
    if not contacts:
        return None
    person = loan.demand.demanded_from
    listed = " and ".join(f"a {e.kind.lower()} on {e.on:%d %b %Y} ({(e.on - death).days} days after the death)"
                          for e in contacts)
    period = "the period the family gave" if until else f"{config.BEREAVEMENT_DAYS} days of the death"
    caution = "" if _is_contract_party(loan) else (
        f" The rule speaks of a borrower or guarantor; {person} is an heir, so a lawyer should confirm how it applies.")
    return RuleResult(
        rule_id="LOAN-06", issue="Should recovery staff contact the family during bereavement?",
        citation_ids=["RBI-REC27"],
        facts_used={"contacts": [e.description or e.kind.lower() for e in contacts], "date_of_death": death,
                    "counted_until": end},
        conclusion=(f"No, this is to be avoided. There was {listed}. RBI's rules from 1 January 2027 tell recovery staff "
                    f"to avoid calls and visits at a time of bereavement. They set no number of days; we looked within "
                    f"{period}.{caution}"),
        action_required="Ask the lender in writing to stop calls and visits for now and to write instead.",
        outputs={"contact_dates": [e.on for e in contacts]},
    )


# --- Insurance ---------------------------------------------------------------

def section45_check(policy_start: date, death: date) -> RuleResult:
    """INS-01 (under three years) or INS-02 (three years or more)."""
    months = _months_between(policy_start, death)
    facts = {"policy_start": policy_start, "date_of_death": death}
    issue = "Can the insurer repudiate the claim?"
    if death < _add_years(policy_start, config.SECTION45_YEARS):
        return RuleResult(
            rule_id="INS-01", issue=issue, citation_ids=["INS-45"], facts_used=facts,
            conclusion=(f"The policy was {months} months old. Within three years, the insurer may repudiate only for fraud "
                        "or material misstatement, with written grounds. If it alleges fraud after the insured's death, "
                        "the law puts the onus of disproving it on the beneficiaries."),
            action_required="Keep medical records and the proposal form ready.", outputs={"policy_age_months": months},
        )
    return RuleResult(
        rule_id="INS-02", issue=issue, citation_ids=["INS-45"], facts_used=facts,
        conclusion="The policy was at least three years old and cannot be called in question on any ground.",
        action_required="Claim the full cover.", outputs={"policy_age_months": months},
    )


def claim_timeline(intimated_on: date) -> RuleResult:
    """INS-03: death-claim settlement dates (verify against the circular)."""
    settle, investigated = intimated_on + timedelta(days=15), intimated_on + timedelta(days=45)
    return RuleResult(
        rule_id="INS-03", issue="When must the insurer settle?", citation_ids=["IRDAI-PPI24"],
        facts_used={"intimated_on": intimated_on},
        conclusion=f"By {settle:%d %b %Y}, or {investigated:%d %b %Y} if an investigation is needed.",
        action_required="Intimate the claim now.",
        outputs={"settle_by": settle, "settle_by_if_investigated": investigated},
    )


def health_moratorium(continuous_months: int) -> RuleResult:
    """INS-04: 60-month moratorium for health policies."""
    protected = continuous_months >= config.HEALTH_MORATORIUM_MONTHS
    return RuleResult(
        rule_id="INS-04", issue="Can the health claim be contested for non-disclosure?",
        citation_ids=["IRDAI-HLT24"], facts_used={"continuous_months": continuous_months},
        conclusion="No, except for established fraud." if protected else "The moratorium has not been completed.",
        outputs={"protected": protected},
    )


# --- Human in the loop and orchestration -------------------------------------

def human_handoff(reasons: list[str], citation_ids: list[str], city: str = "") -> RuleResult:
    """HITL-01: stop drafting and hand over to a human."""
    authority = f"{city} District Legal Services Authority" if city else "District Legal Services Authority"
    return RuleResult(
        rule_id="HITL-01", issue="Does this need a human?", citation_ids=citation_ids,
        facts_used={"reasons": reasons}, hitl=True,
        conclusion="Yes. Drafting has stopped: " + "; ".join(reasons),
        action_required=f"Contact the {authority} (free legal aid) or an advocate.",
    )


def check_identities(case: CaseFile) -> list[IdentityResult]:
    """Compare the deceased with the record held on each account."""
    d = case.deceased
    return [
        ds.check_identity(d.name, d.pan, d.dob, a.name_on_record, a.pan_on_record, a.dob_on_record)
        for a in case.accounts
    ]


def _handoff_reasons(case: CaseFile, identity: list[IdentityResult], routes: dict[str, RuleResult],
                     heirs: RuleResult | None) -> list[str]:
    """Every reason this case must go to a human."""
    reasons = []
    if is_contested(case):
        reasons.append(case.dispute_note or "Heirs or the Will are in dispute.")
    if any(i.verdict == ds.IMPERSONATION for i in identity):
        reasons.append("A bank record does not match the deceased's PAN or date of birth.")
    unchecked = any(not a.pan_on_record for a in case.accounts)
    if unchecked:
        reasons.append("The PAN and date of birth on a bank record have not been checked yet. Look at the passbook or ask the "
                       "branch, then update the case.")
    if any(i.verdict == ds.NEEDS_REVIEW and a.pan_on_record for i, a in zip(identity, case.accounts)):
        reasons.append("The name on a bank record is too different from the deceased's name; proof is needed that it "
                       "is the same person.")
    reasons += list(dict.fromkeys(r.conclusion for r in routes.values() if r.rule_id == "DATE-01"))
    if heirs is not None and heirs.hitl:
        reasons.append(heirs.conclusion)
    return reasons


def _documents_share(case: CaseFile, routes: dict[str, RuleResult]) -> float:
    """Share of prescribed documents already submitted on filed claims."""
    needed = [(a, d) for a in case.accounts if a.claim
              for d in routes[a.account_id].outputs.get("prescribed_documents", [])]
    if not needed:
        return 0.0
    return sum(d in a.claim.documents_submitted for a, d in needed) / len(needed)


def _readiness(case: CaseFile, routes: dict[str, RuleResult], identity: list[IdentityResult],
               pack_ready: bool) -> int:
    """Readiness before or after the Action Pack (affidavit, annex copies, letters)."""
    exact = bool(identity) and all(i.verdict == ds.EXACT_MATCH for i in identity)
    resolvable = bool(identity) and all(i.verdict in {ds.EXACT_MATCH, ds.SAME_PERSON} for i in identity)
    return ds.readiness_score(
        documents_share=_documents_share(case, routes),
        identity="verified" if exact or (pack_ready and resolvable) else "variant_unresolved",
        route_and_heirs=True,
        annex_pack_ready=pack_ready,
        loan="resolved" if case.loan is None else ("drafted" if pack_ready else "open"),
    )


def _account_results(case: CaseFile, routes: dict[str, RuleResult], shares: dict[str, str],
                     bank_rate: Decimal | None) -> list[RuleResult]:
    """Route, unlawful demands and deadline for every account."""
    results: list[RuleResult] = []
    for account in case.accounts:
        route = routes[account.account_id]
        if shares:
            route.outputs["per_heir"] = split_amount(account.amount, shares)
        optional = [flag_unlawful_demands(account, route), settlement_deadline(account, case.as_of_date, bank_rate)]
        results += [route] + [r for r in optional if r]
    return results


def _for_lender(loan: Loan, results: list[RuleResult | None]) -> list[RuleResult]:
    """Drop empty results and record which lender each one is about."""
    found = [r for r in results if r]
    for result in found:
        result.facts_used["lender"] = loan.lender
    return found


def _conduct_results(case: CaseFile, loan: Loan) -> list[RuleResult]:
    """Outcomes that do not depend on who inherits: extra charges and recovery conduct."""
    return _for_lender(loan, [flag_unlisted_charges(loan), recovery_conduct(loan),
                              bereavement_contact(loan, case.deceased.date_of_death, case.bereavement_until)])


def _loan_results(case: CaseFile) -> list[RuleResult]:
    """All loan, recovery and insurance outcomes, loan by loan."""
    results: list[RuleResult] = []
    for loan in case.loans:
        found = _conduct_results(case, loan)
        charges = [r for r in found if r.rule_id == "LOAN-03"]
        conduct = [r for r in found if r.rule_id != "LOAN-03"]
        results += _for_lender(loan, [heir_liability(loan, estate_value(case), len(case.loans) > 1), *charges,
                                      credit_life_claim(loan), *conduct])
        if loan.credit_life:
            results += _for_lender(loan, [section45_check(loan.credit_life.policy_start, case.deceased.date_of_death),
                                          claim_timeline(case.as_of_date)])
    return results + ([insurer_path()] if any(loan.credit_life for loan in case.loans) else [])


def identity_clear(identity: list[IdentityResult]) -> bool:
    """True if every bank record is confirmed as the deceased's."""
    return all(i.verdict in {ds.EXACT_MATCH, ds.SAME_PERSON} for i in identity)


def still_actionable(case: CaseFile, identity: list[IdentityResult]) -> list[RuleResult]:
    """What the family can act on even while a dispute goes to a human. Nothing if identity is in doubt."""
    if not identity_clear(identity):
        return []
    found = [r for loan in case.loans for r in _conduct_results(case, loan)]
    return found + (grievance_results(case) if found else [])


def run_case(case: CaseFile, bank_rate: Decimal | None = None) -> CaseOutcome:
    """Run every applicable rule; if a human is needed, stop before any drafting."""
    identity = check_identities(case)
    routes = {a.account_id: route_deposit(a, case) for a in case.accounts}
    has_will = case.deceased.will != WillStatus.NONE
    heirs = None if is_contested(case) or has_will else heir_shares(case)
    reasons = _handoff_reasons(case, identity, routes, heirs)
    if reasons:
        logger.info("Case %s handed to a human", case.case_id)
        stops = [r for r in [*routes.values(), heirs] if r and r.hitl]
        citations = list(dict.fromkeys(c for r in stops for c in r.citation_ids))
        return CaseOutcome(case_id=case.case_id, identity=identity, hitl=True, drafting_allowed=False,
                           results=[*stops, human_handoff(reasons, citations, case.deceased.place_of_death),
                                    *still_actionable(case, identity)])
    shares = heirs.outputs["shares"] if heirs else {}
    results = [heirs] if heirs else []
    results += _account_results(case, routes, shares, bank_rate) + _loan_results(case)
    results += grievance_results(case)
    return CaseOutcome(
        case_id=case.case_id, results=results, identity=identity,
        readiness_before=_readiness(case, routes, identity, pack_ready=False),
        readiness_after=_readiness(case, routes, identity, pack_ready=True),
    )

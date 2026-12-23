"""Data-science helpers: name matching (DS-01), readiness (DS-02), Pi exposure (DS-04)."""
import logging
import re
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from backend.config import NAME_MATCH_THRESHOLD
from backend.dated_values import legal, legal_int, starts
from backend.schemas import IdentityResult

logger = logging.getLogger(__name__)

EXACT_MATCH = "Exact match"
SAME_PERSON = "Same person, spelling variant"
IMPERSONATION = "Possible impersonation"
NEEDS_REVIEW = "Needs review"

_HONORIFICS = {"LATE", "SHRI", "SMT", "MR", "MRS", "MS", "DR"}
_MIN_PREFIX = 4

IDENTITY_POINTS = {"verified": 25, "variant_unresolved": 10, "mismatch": 0}
LOAN_POINTS = {"resolved": 10, "drafted": 5, "open": 0}


def normalise_name(name: str) -> list[str]:
    """Uppercase, strip punctuation and honorifics, and split into tokens."""
    tokens = re.sub(r"[^\w\s]", " ", name.upper()).split()
    return [t for t in tokens if t not in _HONORIFICS]


def _token_score(a: str, b: str) -> float:
    """Score one token pair: exact, initial, short form, else fuzzy ratio."""
    if a == b:
        return 1.0
    short, long = sorted((a, b), key=len)
    if len(short) == 1 and long.startswith(short):
        return 0.9
    if len(short) >= _MIN_PREFIX and long.startswith(short):
        return 0.8
    return fuzz.ratio(a, b) / 100


def name_score(a: str, b: str) -> float:
    """Initial- and short-form-aware score, 0-100. Surnames must match exactly."""
    first, second = normalise_name(a), normalise_name(b)
    if not first or not second or first[-1] != second[-1]:
        return 0.0
    short, long = sorted((first, second), key=len)
    if len(short) == 1 < len(long):  # a surname alone cannot confirm identity
        return 0.0
    scores, start = [1.0], 0
    for token in short[:-1]:
        candidates = list(enumerate(long[:-1]))[start:]
        if not candidates:
            scores.append(0.0)
            continue
        best, index = max(((_token_score(token, t), -i) for i, t in candidates))
        scores.append(best)
        start = -index + 1
    return round(sum(scores) / len(scores) * 100, 2)


def raw_token_sort(a: str, b: str) -> float:
    """Plain rapidfuzz token_sort on normalised names, shown for transparency."""
    return float(fuzz.token_sort_ratio(" ".join(normalise_name(a)), " ".join(normalise_name(b))))


def check_identity(
    name_a: str, pan_a: str, dob_a: date, name_b: str, pan_b: str, dob_b: date
) -> IdentityResult:
    """Compare two records. A PAN or DOB mismatch always goes to a human."""
    score = name_score(name_a, name_b)
    pan_match = bool(pan_a) and pan_a.strip().upper() == pan_b.strip().upper()
    dob_match = dob_a == dob_b
    if not pan_b.strip():  # not checked yet: nobody should act on it, but it is not a mismatch
        verdict = NEEDS_REVIEW
    elif not (pan_match and dob_match):
        verdict = IMPERSONATION
    elif score == 100.0 and normalise_name(name_a) == normalise_name(name_b):
        verdict = EXACT_MATCH  # a score of 100 alone can also mean an omitted middle name
    elif score >= NAME_MATCH_THRESHOLD:
        verdict = SAME_PERSON
    else:
        verdict = NEEDS_REVIEW
    return IdentityResult(
        verdict=verdict,
        name_score=score,
        raw_token_sort=raw_token_sort(name_a, name_b),
        pan_match=pan_match,
        dob_match=dob_match,
    )


def readiness_score(
    documents_share: float, identity: str, route_and_heirs: bool, annex_pack_ready: bool, loan: str
) -> int:
    """Transparent 0-100 rubric with expert-set weights (30 + 25 + 20 + 15 + 10)."""
    return round(
        30 * documents_share
        + IDENTITY_POINTS[identity]
        + (20 if route_and_heirs else 0)
        + (15 if annex_pack_ready else 0)
        + LOAN_POINTS[loan]
    )


class PiDataError(Exception):
    """Raised when the Pi claims file is missing or invalid."""


_PI_COLUMNS = {
    "claim_id", "bank_name", "bank_type", "claim_type", "amount_inr", "docs_complete_on",
    "settled_on", "delay_attributable_to_bank", "grievance_on",
}


def _optional_date(value: str) -> date | None:
    """Parse an ISO date; blank means not yet."""
    return date.fromisoformat(value) if value else None


def _pi_row(row: pd.Series, as_of: date, bank_rate: Decimal | None) -> pd.Series:
    """Days overdue, compensation and Ombudsman date for one claim.

    For lockers, `settled_on` is the date the inventory appointment was communicated.
    """
    end = _optional_date(row["settled_on"]) or as_of
    received = date.fromisoformat(row["docs_complete_on"])
    due = received + timedelta(days=legal_int("settlement_days", received))
    days = max(0, (end - due).days)
    attributable = row["delay_attributable_to_bank"] == "true"
    if not attributable or days == 0:
        owed = Decimal(0)
    elif row["claim_type"] == "locker":
        owed = Decimal(days * legal_int("locker_penalty_per_day", received))
    elif row["claim_type"] == "deposit":
        rate = (bank_rate or legal("bank_rate", received)) + legal("compensation_margin", received)
        owed = Decimal(row["amount_inr"]) * rate / 100 * days / 365
    else:
        raise ValueError(f"unknown claim type {row['claim_type']!r}")
    grievance = _optional_date(row["grievance_on"])
    wait = legal_int("ombudsman_wait_days", max(grievance, starts("ombudsman_wait_days"))) if grievance else 0
    return pd.Series({
        "days_overdue": days,
        "compensation_inr": int(owed.quantize(Decimal("1"), ROUND_HALF_UP)),
        "ombudsman_eligible_on": grievance + timedelta(days=wait) if grievance else None,
        "breached": attributable and days > 0,
    })


def summarize_pi_exposure(csv_path: Path, as_of: date, bank_rate: Decimal | None = None) -> tuple[pd.DataFrame, dict]:
    """Institution view: exposure per claim, riskiest first, plus totals.

    Each claim uses the Bank Rate on the date its documents were complete, unless `bank_rate` is given.
    A breach is an overdue claim whose delay is attributable to the bank.
    """
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        missing = _PI_COLUMNS - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"missing columns {sorted(missing)} or no rows")
        df = df.join(df.apply(_pi_row, axis=1, as_of=as_of, bank_rate=bank_rate))
        df["amount_inr"] = df["amount_inr"].astype(int)
    except (OSError, ValueError, ArithmeticError) as exc:
        logger.error("Could not read Pi claims: %s", exc)
        raise PiDataError("Could not read the Pi claims file") from exc
    df = df.sort_values(["compensation_inr", "days_overdue"], ascending=False, ignore_index=True)
    summary = {
        "total_claims": len(df),
        "breached_claims": int(df["breached"].sum()),
        "total_exposure_inr": int(df["compensation_inr"].sum()),
    }
    return df, summary

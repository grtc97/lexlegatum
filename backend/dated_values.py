"""Values that change over time, such as RBI limits, the Bank Rate and model prices.

Each value sits in a JSON table with start and end dates and its source. To add a change, close the last period with an
end date and add a new one; old cases then keep the value that applied to them.
"""
import json
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from backend import config

logger = logging.getLogger(__name__)


class DatedValueError(ValueError):
    """The table is broken."""


class NotInForce(DatedValueError):
    """No value applied on that date."""


@dataclass(frozen=True)
class Period:
    """One value and the days it applied, both ends included. `end` is None while it still applies."""

    value: Decimal
    start: date
    end: date | None
    source: str
    url: str


def _periods(name: str, rows: list[dict]) -> list[Period]:
    """Read one value's periods; they must follow each other without gaps or overlaps."""
    periods = [Period(Decimal(r["value"]), date.fromisoformat(r["from"]),
                      date.fromisoformat(r["to"]) if r["to"] else None, r["source"], r["url"]) for r in rows]
    if not periods or any(p.value <= 0 or (p.end and p.end < p.start) for p in periods):
        raise DatedValueError(f"{name}: empty, not positive, or ends before it starts")
    for earlier, later in zip(periods, periods[1:]):
        if earlier.end is None or later.start != earlier.end + timedelta(days=1):
            raise DatedValueError(f"{name}: gap or overlap before {later.start}")
    return periods


@lru_cache
def load_table(path: Path) -> dict[str, list[Period]]:
    """Every value in a table, checked."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {name: _periods(name, entry["periods"]) for name, entry in data["values"].items()}
    except DatedValueError:
        raise
    except (OSError, KeyError, TypeError, ValueError, InvalidOperation) as exc:
        logger.error("Could not read %s: %s", path.name, exc)
        raise DatedValueError(f"Could not read {path.name}") from exc


def period_on(path: Path, name: str, on: date) -> Period:
    """The period that covers a date."""
    for period in load_table(path).get(name, []):
        if period.start <= on and (period.end is None or on <= period.end):
            return period
    raise NotInForce(f"No {name} for {on:%d %b %Y}")


# --- Legal values ------------------------------------------------------------------

def legal(name: str, on: date) -> Decimal:
    """A legal rate or percentage on a date."""
    return period_on(config.LEGAL_VALUES_PATH, name, on).value


def legal_int(name: str, on: date) -> int:
    """A legal limit in rupees or days on a date."""
    return int(legal(name, on))


def starts(name: str) -> date:
    """First date for which the table holds a legal value."""
    return load_table(config.LEGAL_VALUES_PATH)[name][0].start

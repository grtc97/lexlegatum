"""Save a family's answers to a file they keep, and read them back later. The app itself stores nothing.

A file can be damaged, or made by someone else, so it is never trusted: only known fields with valid values are read, and the
rest is left out and counted. Answers are never logged.
"""
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, time
from typing import Any

from backend import case_builder as builder

logger = logging.getLogger(__name__)

APP, VERSION = "LexLegatum", 1
MAX_BYTES = 200_000
MAX_ROWS = 40
MAX_MONEY = 10**12
_OLDEST = date(1900, 1, 1)
_ABOUT = "A LexLegatum case, saved to continue later. It holds family details: keep it private."


class SavedCaseError(Exception):
    """The file cannot be opened; the message is for the family."""


@dataclass(frozen=True)
class SavedCase:
    """What was read. `left_out` counts answers that could not be used."""

    answers: dict
    step: int
    saved_on: date | None
    left_out: int


# --- What each field may hold. Every check returns the value, or raises ValueError. -----------------

def _text(value: Any, today: date) -> str:
    if not isinstance(value, str) or (value.strip() and not builder.is_plain_name(value)):
        raise ValueError
    return builder.clean(value)


def _day(value: Any, today: date) -> date:
    found = date.fromisoformat(value) if isinstance(value, str) else None
    if found is None or not _OLDEST <= found <= today:
        raise ValueError
    return found


def _clock(value: Any, today: date) -> time:
    if not isinstance(value, str):
        raise ValueError
    return time.fromisoformat(value).replace(second=0, microsecond=0, tzinfo=None)


def _whole(least: int, most: int) -> Callable[[Any, date], int]:
    def check(value: Any, today: date) -> int:
        if type(value) is not int or not least <= value <= most:  # True and False are not numbers here
            raise ValueError
        return value
    return check


def _one_of(options: Any) -> Callable[[Any, date], str]:
    def check(value: Any, today: date) -> str:
        if not isinstance(value, str) or value not in options:
            raise ValueError
        return value
    return check


def _demands(value: Any, today: date) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v in builder.DEMANDS for v in value):
        raise ValueError
    return list(dict.fromkeys(value))


def _flag(value: Any, today: date) -> bool:
    if not isinstance(value, bool):
        raise ValueError
    return value


_YES_NO, _UNSURE = _one_of(builder.YES_NO), _one_of(builder.YES_NO_UNSURE)
_MONEY, _MONEY_OR_NONE_LEFT = _whole(1, MAX_MONEY), _whole(0, MAX_MONEY)
_PERSON = {"name": _text, "dob": _day, "died": _day, "place": _text, "religion": _one_of(builder.RELIGIONS),
           "gender": _one_of(builder.GENDERS), "will": _one_of(builder.WILLS), "applicant": _text, "dispute": _YES_NO,
           "all_listed": _flag}
_HEIR = {"name": _text, "relation": _one_of(builder.RELATIONS), "age": _whole(0, 120), "adult": _UNSURE}
_ACCOUNT = {"bank": _text, "type": _one_of(builder.BANK_TYPES), "amount": _MONEY, "name_on_record": _text,
            "records_match": _UNSURE, "has_nominee": _UNSURE, "nominee": _text, "stage": _one_of(builder.STAGES),
            "complete_on": _day, "our_delay": _YES_NO, "paid_on": _day, "demands": _demands, "complained": _YES_NO,
            "complained_on": _day}
_CHARGE = {"label": _text, "amount": _MONEY, "in_kfs": _UNSURE}
_EVENT = {"kind": _one_of(builder.EVENTS), "on": _day, "at": _clock}
_LOAN = {"lender": _text, "taken_on": _day, "amount": _MONEY, "person": _text, "signed": _UNSURE, "notice_on": _day,
         "total": _MONEY, "has_parts": _YES_NO, "principal": _MONEY_OR_NONE_LEFT, "interest": _MONEY_OR_NONE_LEFT,
         "cover": _UNSURE, "insurer": _text, "policy_number": _text, "policy_start": _day, "complained": _YES_NO,
         "complained_on": _day}
_LOAN_ROWS = {"charges": _CHARGE, "events": _EVENT}


# --- Saving --------------------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    if isinstance(value, time):
        return value.strftime("%H:%M")
    return value.isoformat() if isinstance(value, date) else value


def _write(fields: dict, given: dict) -> dict:
    return {k: _plain(given[k]) for k in fields if given.get(k) not in (None, "")}


def dump(answers: dict, step: int, today: date) -> bytes:
    """The answers so far as a file, complete or not. The PAN is never asked for, so it is never in the file."""
    loans = [{**_write(_LOAN, x), **{k: [_write(f, r) for r in x.get(k) or []] for k, f in _LOAN_ROWS.items()}}
             for x in answers.get("loans") or []]
    data = {"app": APP, "version": VERSION, "about": _ABOUT, "saved_on": today.isoformat(), "step": step,
            "answers": {**_write(_PERSON, answers), "heirs": [_write(_HEIR, x) for x in answers.get("heirs") or []],
                        "accounts": [_write(_ACCOUNT, x) for x in answers.get("accounts") or []], "loans": loans}}
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


# --- Reading -------------------------------------------------------------------------------------

class _Reader:
    """Reads known fields and counts what it leaves out."""

    def __init__(self, today: date) -> None:
        self.today, self.left_out = today, 0

    def fields(self, fields: dict, given: dict, rows: tuple[str, ...] = ()) -> dict:
        """Every known field, None where there is no usable answer."""
        self.left_out += len(set(given) - set(fields) - set(rows))
        found = dict.fromkeys(fields)
        for key, check in fields.items():
            if given.get(key) is None:
                continue
            try:
                found[key] = check(given[key], self.today)
            except ValueError:
                self.left_out += 1
        return found

    def rows(self, given: Any) -> list[dict]:
        """A list of rows, without anything that is not one."""
        items = given if isinstance(given, list) else []
        good = [x for x in items if isinstance(x, dict)][:MAX_ROWS]
        self.left_out += len(items) - len(good) + (given is not None and not isinstance(given, list))
        return good


def load(content: bytes, today: date) -> SavedCase:
    """Read a saved case; raises SavedCaseError if it is not one."""
    if len(content) > MAX_BYTES:
        raise SavedCaseError("This file is too large to be a saved case.")
    try:
        data = json.loads(content.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:  # also covers text that is not UTF-8
        logger.warning("Saved case not readable: %s", type(exc).__name__)
        raise SavedCaseError("This file cannot be read. Choose the file you saved from this app.") from None
    if not isinstance(data, dict) or data.get("app") != APP or not isinstance(data.get("answers"), dict):
        raise SavedCaseError("This is not a saved LexLegatum case.")
    if data.get("version") != VERSION:
        raise SavedCaseError("This file was saved by a different version of the app and cannot be opened.")
    given, reader = data["answers"], _Reader(today)
    answers = reader.fields(_PERSON, given, ("heirs", "accounts", "loans"))
    answers["heirs"] = [reader.fields(_HEIR, x) for x in reader.rows(given.get("heirs"))]
    answers["accounts"] = [reader.fields(_ACCOUNT, x) for x in reader.rows(given.get("accounts"))]
    answers["loans"] = [
        {**reader.fields(_LOAN, x, tuple(_LOAN_ROWS)),
         **{k: [reader.fields(f, r) for r in reader.rows(x.get(k))] for k, f in _LOAN_ROWS.items()}}
        for x in reader.rows(given.get("loans"))]
    step = data.get("step")
    step = step if type(step) is int and 0 <= step <= len(builder.CHECKS) else 0
    try:
        saved_on = _day(data.get("saved_on"), today)
    except ValueError:
        saved_on = None
    logger.info("Saved case opened; %d answers left out", reader.left_out)
    return SavedCase(answers, step, saved_on, reader.left_out)

"""Spending limits for live Gemini calls: a server-side switch and a daily token budget shared by every visitor.

Each call first reserves an estimate and later replaces it with the real count, so calls made at the same moment cannot
all pass the check. The counter lives in this process, or in Redis if it is configured. Without Redis it starts again
when the instance restarts or scales to zero.
"""
import logging
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol

import requests

from backend.config import Settings
from backend.usage import token_counts

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3  # a careful guess: English is nearer 4, Hindi can be lower
OUTPUT_ALLOWANCE = 2_000  # answer plus thinking; the real count replaces it
REDIS_KEY = "lexlegatum:gemini_tokens:{day}"
REDIS_TIMEOUT_S = 3
REDIS_KEEP_S = 3 * 24 * 3600


class LiveAIBlocked(Exception):
    """No live call may be made. The message is written for the visitor."""


class LiveAIOff(LiveAIBlocked):
    def __init__(self) -> None:
        super().__init__("Live AI is off on this site; saved results are shown.")


class BudgetReached(LiveAIBlocked):
    def __init__(self) -> None:
        super().__init__("Today's live AI limit is reached. It resets at 5:30 a.m. India time (midnight UTC).")


class CounterUnavailable(LiveAIBlocked):
    """The shared counter cannot be read, so spending cannot be checked: no call is made."""

    def __init__(self) -> None:
        super().__init__("Live AI is not available right now; saved results are shown.")


# --- Counters --------------------------------------------------------------------------------------

class Counter(Protocol):
    """Tokens used per UTC day."""

    def try_add(self, day: str, tokens: int, limit: int) -> int | None:
        """Add the tokens and return the day's total, or return None and add nothing if that would pass the limit."""

    def add(self, day: str, tokens: int) -> int:
        """Correct the day's total (`tokens` can be negative) and return it."""


class MemoryCounter:
    """One counter for this process, shared by all browser sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}

    def try_add(self, day: str, tokens: int, limit: int) -> int | None:
        with self._lock:
            total = self._used.get(day, 0) + tokens
            return None if total > limit else self._save(day, total)

    def add(self, day: str, tokens: int) -> int:
        with self._lock:
            return self._save(day, max(0, self._used.get(day, 0) + tokens))

    def _save(self, day: str, total: int) -> int:
        self._used[day] = total
        for old in sorted(self._used)[:-2]:  # yesterday stays, for calls that were running at midnight
            del self._used[old]
        return total


class RedisCounter:
    """A counter in Redis over its web address (Upstash REST API), so it outlives restarts. Every failure blocks the call."""

    def __init__(self, url: str, token: str) -> None:
        self._url, self._token = url.rstrip("/"), token

    def _run(self, *commands: list[str]) -> int:
        """Send the commands together; return the first one's number."""
        try:
            if not self._url.startswith("https://") or not self._token:
                raise ValueError("needs an https address and a token")
            reply = requests.post(f"{self._url}/pipeline", json=list(commands), timeout=REDIS_TIMEOUT_S, allow_redirects=False,
                                  headers={"Authorization": f"Bearer {self._token}"})
            if reply.status_code != 200:
                raise ValueError(f"status {reply.status_code}")
            rows = reply.json()
            if len(rows) != len(commands) or any("error" in row for row in rows):
                raise ValueError("a command failed")
            return int(rows[0]["result"])
        except (requests.RequestException, ValueError, TypeError, KeyError, IndexError) as exc:
            # The type only: a message can hold the address.
            logger.error("The Redis token counter failed (%s)", type(exc).__name__)
            raise CounterUnavailable from None

    def try_add(self, day: str, tokens: int, limit: int) -> int | None:
        total = self.add(day, tokens)
        if total <= limit:
            return total
        self.add(day, -tokens)
        return None

    def add(self, day: str, tokens: int) -> int:
        key = REDIS_KEY.format(day=day)
        return self._run(["INCRBY", key, str(tokens)], ["EXPIRE", key, str(REDIS_KEEP_S)])


_memory = MemoryCounter()


def reset() -> None:
    """Empty this process's counter (for tests)."""
    global _memory
    _memory = MemoryCounter()


def _counter(settings: Settings) -> Counter:
    if settings.redis_url or settings.redis_token:  # only one of them is a mistake: the call is blocked, not left uncounted
        return RedisCounter(settings.redis_url, settings.redis_token)
    return _memory


def _today() -> date:
    return datetime.now(UTC).date()


# --- One call --------------------------------------------------------------------------------------

@dataclass
class Hold:
    """Tokens reserved for one model call."""

    model: str
    tokens: int
    day: str
    limit: int
    counter: Counter | None  # None: no daily budget is set

    def settle(self, metadata: Any) -> None:
        """Replace the estimate with the real count. Answers without a count keep the estimate."""
        prompt, _, output = token_counts(metadata)
        real = prompt + output
        self._correct(real or self.tokens)
        logger.info("Gemini %s used %s tokens (%s input, %s output)", self.model, f"{real:,}", f"{prompt:,}", f"{output:,}")

    def failed(self, exc: Exception) -> None:
        """Give the tokens back if Google refused the call. A timeout keeps them, because it may still be billed."""
        code = getattr(exc, "code", None)
        if isinstance(code, int) and 400 <= code < 504 and code != 499:
            self._correct(0)

    def _correct(self, real: int) -> None:
        if self.counter is None:
            return
        try:
            total = self.counter.add(self.day, real - self.tokens)
        except CounterUnavailable:  # the answer is already paid for, so it is still used
            logger.warning("The estimate of %d tokens was kept", self.tokens)
            return
        self.tokens = real
        logger.info("Live AI today: %s of %s tokens", f"{total:,}", f"{self.limit:,}")


def require_live(settings: Settings) -> None:
    """Raise LiveAIOff unless the server allows live AI and has a key."""
    if not settings.live_ai:
        raise LiveAIOff


def reserve(settings: Settings, model: str, characters: int) -> Hold:
    """Must come before every model call. Raises LiveAIBlocked if the call may not be made."""
    require_live(settings)
    tokens, day, limit = characters // CHARS_PER_TOKEN + OUTPUT_ALLOWANCE, _today().isoformat(), settings.gemini_daily_token_budget
    if limit == 0:
        return Hold(model, tokens, day, 0, None)
    counter = _counter(settings)
    if counter.try_add(day, tokens, limit) is None:
        logger.warning("Live AI stopped: the daily budget of %s tokens has no room for this call", f"{limit:,}")
        raise BudgetReached
    return Hold(model, tokens, day, limit, counter)

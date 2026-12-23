"""Tokens, time and cost of an agent run."""
import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from backend import config
from backend.dated_values import DatedValueError, period_on

logger = logging.getLogger(__name__)


def token_counts(metadata: Any) -> tuple[int, int, int]:
    """Input, cached and output tokens of one reply. Cached is part of input; output includes thinking, which is billed."""
    def count(name: str) -> int:
        return getattr(metadata, name, None) or 0

    return (count("prompt_token_count") + count("tool_use_prompt_token_count"), count("cached_content_token_count"),
            count("candidates_token_count") + count("thoughts_token_count"))


@dataclass
class Usage:
    """Totals for one run. `seconds` leaves out the time spent waiting for the family's answer."""

    model_calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0  # part of input_tokens
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    seconds: float = 0.0
    cost_usd: float | None = 0.0  # None if a model has no price in the table

    def add(self, model: str, metadata: Any, on: date) -> None:
        """Add one model reply."""
        prompt, cached, output = token_counts(metadata)
        self.model_calls += 1
        self.input_tokens += prompt
        self.cached_tokens += cached
        self.output_tokens += output
        cost = _cost(model, prompt - cached, cached, output, on)
        self.cost_usd = None if cost is None or self.cost_usd is None else self.cost_usd + cost

    def as_dict(self) -> dict:
        """Plain data for saving."""
        cost = None if self.cost_usd is None else round(self.cost_usd, 6)
        return {**asdict(self), "seconds": round(self.seconds, 1), "cost_usd": cost}


def _cost(model: str, fresh: int, cached: int, output: int, on: date) -> float | None:
    """US dollars at the paid price on that date, or None if the price is not known."""
    try:
        price = {kind: float(period_on(config.MODEL_PRICES_PATH, f"{model}/{kind}", on).value)
                 for kind in ("input", "cached_input", "output")}
    except DatedValueError as exc:
        logger.warning("Cost not known: %s", exc)
        return None
    return (fresh * price["input"] + cached * price["cached_input"] + output * price["output"]) / 1_000_000


def usage_line(usage: dict) -> str:
    """One line for the screen and the log."""
    calls, tokens = usage["model_calls"], usage["input_tokens"] + usage["output_tokens"]
    cost = "cost not known" if usage["cost_usd"] is None else f"about ${usage['cost_usd']:.4f} at Google's paid price"
    return f"{calls} model call{'' if calls == 1 else 's'} · {usage['seconds']:.0f} seconds · {tokens:,} tokens · {cost}"

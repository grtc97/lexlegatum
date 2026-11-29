"""Record agent runs for Demo mode: golden case (both answers) and the Contested Will.

Run from the repo root: python scripts/record_agent.py
"""
import copy
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import agent, config  # noqa: E402
from backend.corpus import load_corpus  # noqa: E402
from backend.schemas import load_case  # noqa: E402

logger = logging.getLogger("record_agent")


def start(path: Path, settings: config.Settings) -> agent.AgentRun:
    """Run a case until it finishes or pauses for the family."""
    return agent.advance(agent.AgentRun(load_case(path), settings.bank_rate, load_corpus()), settings)


def finished(run: agent.AgentRun) -> dict | None:
    """The run as plain data, or None if it failed or its summary was rejected."""
    logger.info("%s signed=%s: %s, %d steps, checked=%s", run.case.case_id, run.co_borrower, run.status,
                len(run.steps), run.final_checked)
    usable = run.status in (agent.DONE, agent.HANDED_OFF) and run.final_checked
    return agent.to_record(run) if usable else None


def record_branches(path: Path, settings: config.Settings) -> list[dict | None]:
    """One run up to the family's question, then both answers, so the earlier steps are identical."""
    paused = start(path, settings)
    if paused.status != agent.WAITING:
        logger.error("The agent did not ask the family; status %s", paused.status)
        return [None, None]
    branches = [(copy.deepcopy(paused), signed) for signed in (False, True)]
    return [finished(agent.advance(agent.answer(run, signed), settings)) for run, signed in branches]


def main() -> int:
    """Record all runs; nothing is saved unless every run is usable."""
    settings = config.get_settings()
    config.setup_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    runs = [*record_branches(config.GOLDEN_PATH, settings), finished(start(config.CONTESTED_WILL_PATH, settings))]
    if not all(runs):
        logger.error("A run was not usable; nothing saved")
        return 1
    agent.RECORDED_PATH.write_text(json.dumps(runs, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

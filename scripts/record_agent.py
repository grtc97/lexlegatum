"""Record agent runs for Demo mode: golden and 2027 bereavement cases (both answers) and the Contested Will.

Run from the repo root: python scripts/record_agent.py [golden] [contested] [bereavement]
"""
import argparse
import copy
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import agent, config  # noqa: E402
from backend.corpus import load_corpus  # noqa: E402
from backend.schemas import load_case  # noqa: E402

logger = logging.getLogger("record_agent")


def start(path: Path, settings: config.Settings) -> agent.AgentRun:
    """Run a case until it finishes or pauses for the family."""
    return agent.advance(agent.AgentRun(load_case(path), None, load_corpus()), settings)


def finished(run: agent.AgentRun) -> dict | None:
    """The run as plain data, or None if it failed or its summary was rejected."""
    logger.info("%s answers=%s: %s, %d steps, checked=%s", run.case.case_id, run.answers, run.status,
                len(run.steps), run.final_checked)
    usable = run.status in (agent.DONE, agent.HANDED_OFF) and run.final_checked
    return agent.to_record(run) if usable else None


def record_branches(path: Path, settings: config.Settings) -> list[dict | None]:
    """One run up to the family's question, then both answers, so the earlier steps are identical."""
    paused = start(path, settings)
    if paused.status != agent.WAITING:
        logger.error("The agent did not ask the family; status %s", paused.status)
        return [None, None]
    branches = [(copy.deepcopy(paused), signed) for signed in ("no", "yes")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        done = list(pool.map(lambda b: agent.advance(agent.answer(*b), settings), branches))
    return [finished(run) for run in done]


CASES = {
    "golden": lambda settings: record_branches(config.GOLDEN_PATH, settings),
    "contested": lambda settings: [finished(start(config.CONTESTED_WILL_PATH, settings))],
    "bereavement": lambda settings: record_branches(config.BEREAVEMENT_PATH, settings),
}


def main() -> int:
    """Record the chosen cases. Nothing is saved unless every run is usable; other cases' recordings are kept."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", choices=[*CASES, []], help="cases to record (default: all)")
    chosen = parser.parse_args().cases or list(CASES)
    settings = config.owner_settings()
    config.setup_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    runs = [run for name in chosen for run in CASES[name](settings)]
    if not all(runs):
        logger.error("A run was not usable; nothing saved")
        return 1
    recorded = {run["case_id"] for run in runs}
    kept = [run for run in agent.load_recorded() if run["case_id"] not in recorded]
    agent.RECORDED_PATH.write_text(
        json.dumps([*kept, *runs], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

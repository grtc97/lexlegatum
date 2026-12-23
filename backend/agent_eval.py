"""Agent evaluation: runs the Case Agent on a few goals and scores what it did.

Every check is done by code: which tools it used, what it asked, how it ended, how many steps it took and whether its summary
passed the safety check. No model grades another model.
"""
import json
import logging
from collections.abc import Callable
from pathlib import Path

from backend import agent, config, family_facts
from backend.corpus import Citation
from backend.schemas import Account, CaseFile, load_case

logger = logging.getLogger(__name__)

CHECKS = {
    "ended": "Ended the right way", "tools": "Used the tools it needed", "goal": "Stayed on the goal",
    "questions": "Asked the right questions", "steps": "Kept it short", "summary": "Gave a safe, useful summary",
}
_MAX_QUESTIONS = 8


def load_goals(path: Path = config.AGENT_GOALS_PATH) -> list[dict]:
    """The goals to test."""
    return json.loads(path.read_text(encoding="utf-8"))["goals"]


def _without_papers(account: Account) -> Account:
    """The account as if nobody knew when the bank had every paper."""
    return account.model_copy(update={"claim": account.claim.model_copy(
        update={"documents_complete_on": None, "documents_submitted": []})})


def goal_case(goal: dict) -> CaseFile:
    """The sample case, with the facts this goal makes unknown."""
    case = load_case(config.DATA_DIR / goal["case"])
    unknown = goal.get("unknown_ages", [])
    heirs = [h.model_copy(update={"age": None}) if h.name in unknown else h for h in case.heirs]
    open_facts = [*case.not_sure, *goal.get("not_sure", []), *(f"{family_facts.AGE}_{name}" for name in unknown)]
    accounts = [_without_papers(a) if f"{family_facts.PAPERS}_{a.account_id}" in open_facts else a for a in case.accounts]
    return case.model_copy(update={"heirs": heirs, "accounts": accounts, "not_sure": list(dict.fromkeys(open_facts))})


def run_goal(goal: dict, settings: config.Settings, corpus: dict[str, Citation],
             advance: Callable[..., agent.AgentRun] = agent.advance) -> agent.AgentRun:
    """Run one goal to its end, replying as the family would. A fact with no reply in the goal gets "Not sure"."""
    run = agent.AgentRun(goal_case(goal), None, corpus, goal["goal"])
    advance(run, settings)
    for _ in range(_MAX_QUESTIONS):
        if run.status != agent.WAITING:
            break
        fact = run.asking[0][1].fact
        agent.answer(run, goal["answers"].get(fact, family_facts.UNSURE))
        if run.status == agent.RUNNING:
            advance(run, settings)
    return run


def score(goal: dict, run: agent.AgentRun) -> dict:
    """Pass or fail for each check, with a reason for each failure. A run that could not reach the model is an error."""
    row = {"id": goal["id"], "tests": goal["tests"], "goal": goal["goal"], "status": run.status, "model": run.model,
           "steps": len(run.steps), "tools": [s.tool for s in run.steps if s.ok], "final": run.final,
           "refused": [s.tool for s in run.steps if not s.ok], "usage": run.usage.as_dict(),
           "notes": run.notes, "rejected": run.rejected}
    if run.status in (agent.FAILED, agent.RUNNING):
        return {**row, "error": True, "passed": {}, "why": ["The agent could not reach the model."]}
    expect, used, asked = goal["expect"], run.called, set(run.answers)
    missing, extra = sorted(set(expect["uses"]) - used), sorted(set(expect["avoids"]) & used)
    wanted = [[m] if isinstance(m, str) else m for m in expect["mentions"]]
    not_said = [" or ".join(words) for words in wanted if not any(w in run.final for w in words)]
    problems = {
        "ended": "" if run.status == expect["status"] else f"ended as {run.status}, not {expect['status']}",
        "tools": f"did not use {', '.join(missing)}" if missing else "",
        "goal": f"used {', '.join(extra)}, which the goal does not need" if extra else "",
        "questions": "" if asked == set(expect["asks"]) else
        f"asked {', '.join(sorted(asked)) or 'nothing'} instead of {', '.join(sorted(expect['asks'])) or 'nothing'}",
        "steps": f"took {len(run.steps)} steps; the limit is {expect['max_steps']}" if len(run.steps) > expect["max_steps"] else "",
        "summary": f"the summary failed the safety check ({', '.join(run.rejected_why)})" if not run.final_checked else
        f"the summary leaves out {', '.join(not_said)}" if not_said else "",
    }
    return {**row, "error": False, "passed": {k: not v for k, v in problems.items()}, "why": [v for v in problems.values() if v]}


def summarise(rows: list[dict]) -> dict:
    """Totals. Runs with errors are counted apart, not as failures."""
    done = [r for r in rows if not r["error"]]
    costs = [r["usage"]["cost_usd"] for r in rows]
    return {"runs": len(rows), "errors": len(rows) - len(done), "passed": sum(all(r["passed"].values()) for r in done),
            "checks": {k: sum(r["passed"][k] for r in done) for k in CHECKS},
            "cost_usd": None if None in costs else round(sum(costs), 4)}


def history(previous: dict | None) -> list[dict]:
    """Earlier scores, kept on record when a new run replaces the results."""
    if previous is None:
        return []
    kept = {k: previous["summary"][k] for k in ("runs", "passed", "errors")}
    return [*previous.get("earlier", []), {"run_date": previous["run_date"], "model": previous["model"], **kept}]


def load_results(path: Path | None = None) -> dict | None:
    """Saved results, or None if there are none or the file is broken."""
    path = path or config.AGENT_EVAL_RESULTS_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if data["results"] and data["summary"] else None
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning("Agent evaluation results not readable: %s", type(exc).__name__)
        return None

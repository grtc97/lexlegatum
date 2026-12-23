"""Test the Case Agent on the goals in data/agent_goals.json. Makes paid Gemini calls. Never called by the app.

python scripts/run_agent_eval.py                 (every goal once)
python scripts/run_agent_eval.py G2 G5           (only these; nothing is saved)
python scripts/run_agent_eval.py --runs 3        (every goal three times, because the agent can vary)
"""
import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import agent_eval, config  # noqa: E402
from backend.corpus import load_corpus  # noqa: E402
from backend.usage import usage_line  # noqa: E402

logger = logging.getLogger("run_agent_eval")
WORKERS = 3


def main() -> int:
    """Run the goals, log each result and save the scorecard."""
    goals = agent_eval.load_goals()
    parser = argparse.ArgumentParser()
    parser.add_argument("goals", nargs="*", choices=[*(g["id"] for g in goals), []])
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    settings = config.owner_settings()
    config.setup_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not settings.gemini_api_key:
        logger.error("GEMINI_API_KEY is not set")
        return 1
    corpus = load_corpus()
    chosen = [g for g in goals if not args.goals or g["id"] in args.goals for _ in range(max(1, args.runs))]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(lambda g: agent_eval.score(g, agent_eval.run_goal(g, settings, corpus)), chosen))
    for row in rows:
        result = "ERROR" if row["error"] else "pass" if all(row["passed"].values()) else "FAIL"
        logger.info("%s %s: %s | %s", row["id"], result, "; ".join(row["why"]) or "all checks passed", usage_line(row["usage"]))
    summary = agent_eval.summarise(rows)
    logger.info("Summary: %s", json.dumps(summary))
    if args.goals:
        return 0
    if summary["errors"] == len(rows):
        logger.error("No run reached the model; nothing saved")
        return 1
    data = {"model": settings.gemini_model, "run_date": date.today().isoformat(), "runs_per_goal": max(1, args.runs),
            "earlier": agent_eval.history(agent_eval.load_results()), "summary": summary, "results": rows}
    config.AGENT_EVAL_RESULTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

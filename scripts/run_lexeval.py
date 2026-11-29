"""Run LexEval-20 once and save the scorecard. Never called by the app.

python scripts/run_lexeval.py --limit 5    (trial; stops early if calls fail)
python scripts/run_lexeval.py              (all; already answered questions are kept)
python scripts/run_lexeval.py --fresh      (ignore saved rows)
python scripts/run_lexeval.py --plain-only (redo only the plain-LLM answers and grades)
"""
import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, eval as lexeval, llm  # noqa: E402
from backend.corpus import load_corpus  # noqa: E402

logger = logging.getLogger("run_lexeval")
MAX_ERRORS_IN_A_ROW = 3


def _grade(question: dict, answer: str, settings: config.Settings, prefix: str) -> dict:
    """Grade one answer, or record the error."""
    try:
        g = lexeval.grade_answer(question, answer, settings)
        return {f"{prefix}_grade": g.grade, f"{prefix}_reason": g.reason, f"{prefix}_missed": g.missed_points}
    except llm.LLMError as exc:
        return {f"{prefix}_grade": "error", f"{prefix}_reason": str(exc), f"{prefix}_missed": []}


def _plain(question: dict, settings: config.Settings) -> dict:
    """Closed-book baseline row fields."""
    try:
        answer = lexeval.plain_answer(question["question"], settings)
    except llm.LLMError as exc:
        return {"plain_llm_answer": "", "plain_llm_grade": "error", "plain_llm_reason": str(exc), "plain_llm_missed": []}
    return {"plain_llm_answer": answer, **_grade(question, answer, settings, "plain_llm")}


def _lexlegatum(question: dict, settings: config.Settings, corpus: dict) -> dict:
    """LexLegatum row fields. Out of scope is a wrong answer; a failed call is an error."""
    blank = {"lexlegatum_answer": "", "lexlegatum_rule_id": "", "lexlegatum_citations": [],
             "lexlegatum_citations_valid": False, "lexlegatum_facts": {}, "lexlegatum_missed": []}
    try:
        facts = lexeval.read_question(question["question"], settings)
    except llm.LLMError as exc:
        return {**blank, "lexlegatum_grade": "error", "lexlegatum_reason": str(exc)}
    blank["lexlegatum_facts"] = facts.model_dump(exclude_defaults=True)
    try:
        solved = lexeval.solve_lexeval_question(facts, settings.bank_rate, corpus)
    except lexeval.LexEvalError as exc:
        return {**blank, "lexlegatum_grade": "wrong", "lexlegatum_reason": str(exc)}
    return {**blank, "lexlegatum_answer": solved["answer"], "lexlegatum_rule_id": solved["rule_id"],
            "lexlegatum_citations": solved["citation_ids"], "lexlegatum_citations_valid": solved["citations_valid"],
            **_grade(question, solved["answer"], settings, "lexlegatum")}


def save(rows: list[dict], settings: config.Settings, total: int) -> dict:
    """Write the scorecard."""
    data = {"benchmark": "LexEval-20", "model": settings.gemini_model, "run_date": date.today().isoformat(),
            "graded_by": "ai", "human_checked": False,
            "plain_answer_limit": lexeval.PLAIN_LIMIT, "total_questions": total,
            "summary": lexeval.summarise(rows), "results": rows}
    earlier = (lexeval.load_lexeval_results() or {}).get("first_run")
    if earlier:
        data["first_run"] = earlier  # an earlier run's scores stay on record
    config.LEXEVAL_RESULTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def rerun_plain(questions: list[dict], settings: config.Settings) -> int:
    """Redo the baseline on every saved row; keep LexLegatum's answers. The old file is backed up in logs/."""
    saved = lexeval.load_lexeval_results()
    if saved is None or len(saved["results"]) != len(questions):
        logger.error("Finish a full run first")
        return 1
    config.LOG_DIR.mkdir(exist_ok=True)
    (config.LOG_DIR / "lexeval_before_plain_rerun.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    by_id = {q["id"]: q for q in questions}
    rows, errors = [], 0
    for row in saved["results"]:
        fresh = {**row, **_plain(by_id[row["id"]], settings)}
        rows.append(fresh)
        logger.info("%s plain %s -> %s", row["id"], row["plain_llm_grade"], fresh["plain_llm_grade"])
        errors = errors + 1 if fresh["plain_llm_grade"] == "error" else 0
        if errors >= MAX_ERRORS_IN_A_ROW:
            logger.error("Stopping: calls are failing; saved results are unchanged")
            return 1
    logger.info("Summary: %s", json.dumps(save(rows, settings, len(questions))["summary"]))
    return 0


def main() -> int:
    """Run the benchmark, saving after every question."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--plain-only", action="store_true")
    args = parser.parse_args()
    settings = config.get_settings()
    config.setup_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    corpus = load_corpus()
    questions = json.loads(config.LEXEVAL_PATH.read_text(encoding="utf-8"))["questions"]
    if args.plain_only:
        return rerun_plain(questions, settings)
    saved = None if args.fresh else lexeval.load_lexeval_results()
    done = {r["id"]: r for r in (saved or {"results": []})["results"]
            if "error" not in (r["plain_llm_grade"], r["lexlegatum_grade"])}
    rows, errors = [], 0
    for question in questions[: args.limit]:
        if question["id"] in done:
            rows.append(done[question["id"]])
            continue
        row = {k: question[k] for k in ("id", "category", "question", "why_llms_miss")}
        row.update(_plain(question, settings))
        row.update(_lexlegatum(question, settings, corpus))
        rows.append(row)
        save(rows, settings, len(questions))
        logger.info("%s plain=%s lexlegatum=%s", row["id"], row["plain_llm_grade"], row["lexlegatum_grade"])
        errors = errors + 1 if "error" in (row["plain_llm_grade"], row["lexlegatum_grade"]) else 0
        if errors >= MAX_ERRORS_IN_A_ROW:
            logger.error("Stopping: %d questions in a row had failed calls", errors)
            return 1
    logger.info("Summary: %s", json.dumps(save(rows, settings, len(questions))["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

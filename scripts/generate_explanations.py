"""Pre-generate explanations for Demo mode: golden case, with and without the co-borrower toggle.

Run from the repo root: python scripts/generate_explanations.py
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, engine, llm  # noqa: E402
from backend.corpus import load_corpus  # noqa: E402
from backend.schemas import load_case  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> int:
    """Generate and save both explanations; keep any that fail unchanged."""
    settings = config.get_settings()
    config.setup_logging(settings.log_level)
    corpus, saved, failures = load_corpus(), llm.load_saved(), 0
    golden = load_case(config.GOLDEN_PATH)
    person = golden.loan.demand.demanded_from
    for flag in (False, True):
        case = golden.with_co_borrower(person, flag)
        facts = llm.build_facts(case, engine.run_case(case, settings.bank_rate))
        try:
            result = llm.generate_explanation(facts, settings, corpus)
        except llm.LLMError as exc:
            logger.error("co-borrower=%s: %s", flag, exc)
            failures += 1
            continue
        saved[llm.facts_key(facts)] = {"co_borrower": flag, "english": result.english, "hindi": result.hindi}
    llm.EXPLANATIONS_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %d explanations, %d failed", len(saved), failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

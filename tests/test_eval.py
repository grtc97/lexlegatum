"""LexEval: the engine answers typed facts for all 20 questions; scoring is honest. No network calls."""
import json
from decimal import Decimal

import pytest

from backend import config, eval as lexeval, llm
from backend.corpus import load_corpus
from backend.eval import HeirCount, QuestionFacts

RATE = Decimal("5.75")
FAMILY = [HeirCount(relation="widow"), HeirCount(relation="son"), HeirCount(relation="mother")]

# What a perfect reading of each question looks like, the rule it must reach and words it must contain.
CASES = {
    "Q01": (dict(topic="deposit_no_nominee", bank_type="commercial", amount=1150000,
                 demands=["SUCCESSION_CERTIFICATE"]), "DEP-02", "unlawful"),
    "Q02": (dict(topic="deposit_no_nominee", bank_type="cooperative", amount=800000), "DEP-04", "Annex I-E affidavit"),
    "Q03": (dict(topic="deposit_no_nominee", within_threshold=True, demands=["THIRD_PARTY_SURETY"]), "DEP-02", "surety"),
    "Q04": (dict(topic="nominee_deposit", demands=["SUCCESSION_CERTIFICATE"]), "DEP-01", "annex i a"),
    "Q05": (dict(topic="nominee_deposit"), "DEP-01", "trustee"),
    "Q06": (dict(topic="settlement_time"), "TAT-01", "15 calendar days"),
    "Q07": (dict(topic="delay_compensation"), "TAT-02", "not less than the prevailing Bank Rate"),
    "Q08": (dict(topic="delay_compensation", amount=1150000, documents_complete_on="2026-11-01", as_of="2026-11-29",
                 bank_rate_percent=5.75), "TAT-02", "₹3,993"),
    "Q09": (dict(topic="locker"), "TAT-03", "₹5,000"),
    "Q10": (dict(topic="dispute"), "DEP-05", "court order"),
    "Q11": (dict(topic="will"), "DEP-07", "default is probate"),
    "Q12": (dict(topic="heir_shares", heirs=FAMILY), "HEIR-01", "1/3"),
    "Q13": (dict(topic="heir_shares", heirs=FAMILY + [HeirCount(relation="daughter")]), "HEIR-01", "1/4"),
    "Q14": (dict(topic="loan_liability"), "LOAN-01", "₹0 from own assets, capped at the estate"),
    "Q15": (dict(topic="loan_liability", is_co_borrower_or_guarantor=True), "LOAN-02", "personally liable"),
    "Q16": (dict(topic="loan_charge", charge_amount=12000, charge_in_kfs=False), "LOAN-03", "₹12,000"),
    "Q17": (dict(topic="recovery_conduct", contact_date="2026-11-20", contact_time="21:40",
                 threats=["WORKPLACE_THREAT"]), "LOAN-05", "call outside hours"),
    "Q18": (dict(topic="ombudsman", as_of="2026-11-29"), "OMB-01", "29 Mar 2027"),
    "Q19": (dict(topic="life_policy", policy_start="2025-03-10", date_of_death="2026-10-12"), "INS-01", "19 months"),
    "Q20": (dict(topic="health_policy", continuous_months=72), "INS-04", "established fraud"),
}


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_every_question_has_a_case():
    ids = [q["id"] for q in json.loads(config.LEXEVAL_PATH.read_text(encoding="utf-8"))["questions"]]
    assert sorted(ids) == sorted(CASES)


@pytest.mark.parametrize("q_id", CASES)
def test_engine_answers_with_valid_citations(q_id, corpus):
    facts, rule_id, words = CASES[q_id]
    solved = lexeval.solve_lexeval_question(QuestionFacts(**facts), RATE, corpus)
    assert solved["citations_valid"] and solved["rule_id"] == rule_id
    assert words in solved["answer"]
    assert "₹0 is payable" not in solved["answer"] and "up to ₹0" not in solved["answer"]


def test_unsupported_question_is_not_answered(corpus):
    with pytest.raises(lexeval.LexEvalError):
        lexeval.solve_lexeval_question(QuestionFacts(topic="unsupported"), RATE, corpus)


def test_bad_dates_do_not_crash(corpus):
    facts = QuestionFacts(topic="delay_compensation", documents_complete_on="1 Nov")
    assert lexeval.solve_lexeval_question(facts, RATE, corpus)["citation_ids"] == ["RBI-DC25-COMP"]


def test_solver_never_sees_the_expected_answer():
    assert "expected" not in lexeval.READ_PROMPT.lower() and "expected" not in lexeval.PLAIN_PROMPT.lower()


def test_baseline_never_switches_model():
    settings = lexeval.pinned(config.Settings(gemini_model="a", gemini_fallback_model="b"))
    assert settings.gemini_fallback_model == "a"


def row(plain, lex, valid=True):
    return {"plain_llm_grade": plain, "lexlegatum_grade": lex, "lexlegatum_citations_valid": valid}


def test_failed_calls_are_errors_not_wrong_answers():
    summary = lexeval.summarise([row("error", "correct"), row("correct", "correct"), row("wrong", "error", False)])
    assert summary["plain_llm"] == {"correct": 1, "partial": 0, "wrong": 1, "error": 1, "score_pct": 50.0}
    assert summary["lexlegatum"]["score_pct"] == 100.0
    assert summary["lexlegatum"]["valid_citations_pct"] == 100.0


def test_results_missing_or_corrupt(tmp_path):
    assert lexeval.load_lexeval_results(tmp_path / "none.json") is None
    bad = tmp_path / "bad.json"
    for content in ("{", "[]", "{}", '{"results": [], "summary": {}}'):
        bad.write_text(content, encoding="utf-8")
        assert lexeval.load_lexeval_results(bad) is None


def test_plain_rerun_needs_a_complete_run(tmp_path, monkeypatch):
    from scripts import run_lexeval

    monkeypatch.setattr(lexeval, "load_lexeval_results", lambda *a: {"results": [{}], "summary": {}})
    assert run_lexeval.rerun_plain([{"id": "Q01"}, {"id": "Q02"}], config.Settings()) == 1


def test_plain_rerun_keeps_lexlegatum_answers(tmp_path, monkeypatch):
    from scripts import run_lexeval

    saved = {"results": [{"id": "Q01", "lexlegatum_answer": "kept", **row("partial", "correct")}], "summary": {}}
    monkeypatch.setattr(lexeval, "load_lexeval_results", lambda *a: saved)
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "LEXEVAL_RESULTS_PATH", tmp_path / "out.json")
    monkeypatch.setattr(run_lexeval, "_plain", lambda q, s: {"plain_llm_grade": "correct"})
    assert run_lexeval.rerun_plain([{"id": "Q01"}], config.Settings()) == 0
    new = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert new["results"][0]["lexlegatum_answer"] == "kept"
    assert new["summary"]["plain_llm"]["correct"] == 1 and new["plain_answer_limit"] == "up to 150 words"
    assert (tmp_path / "logs" / "lexeval_before_plain_rerun.json").exists()

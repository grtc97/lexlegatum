"""Explanations and letters: checks, fallbacks, wording and clean files. No network calls."""
import io
import json
import zipfile
from decimal import Decimal

import pytest

from backend import config, drafts, engine, llm
from backend.corpus import load_corpus
from backend.schemas import load_case

RATE = Decimal("5.75")
SETTINGS = config.Settings(gemini_api_key="x", live_ai_enabled=True, gemini_model="m1", gemini_fallback_model="m2")


@pytest.fixture
def corpus():
    return load_corpus()


@pytest.fixture(params=[False, True], ids=["heir", "co_borrower"])
def setup(request):
    case = load_case(config.GOLDEN_PATH).with_co_borrower("Sunita", request.param)
    outcome = engine.run_case(case, RATE)
    return case, outcome, llm.build_facts(case, outcome), request.param


@pytest.fixture
def heir():
    case = load_case(config.GOLDEN_PATH)
    return case, engine.run_case(case, RATE)


# Checks
@pytest.mark.parametrize("text,ok", [
    ("The bank owes ₹3,993.", True),
    ("The bank owes ₹5,000.", False),
    ("The rate is 10.25%.", False),
    ("Three heirs, 1/3 each.", True),
])
def test_numbers_must_come_from_facts(text, ok):
    assert llm.numbers_ok(text, "Compensation of at least ₹3,993 at 9.75% a year.") is ok


@pytest.mark.parametrize("text,ok", [
    ("Liability is ₹0 from own assets, capped at the estate.", True),
    ("Liability is ₹0.", False),
    ("The fee is void.", False),
    ("Please avoid calls during bereavement.", True),
    ("This is not a legal notice.", False),
    ("The fee of ₹0.50 is not leviable.", True),
])
def test_wording_rules(text, ok):
    assert llm.wording_ok(text) is ok


def test_unknown_citation_is_rejected(corpus):
    assert not llm.text_ok("See RBI-FAKE99.", "facts", corpus)


def test_zero_not_allowed_for_co_borrower(setup, corpus):
    *_, facts, co_borrower = setup
    text = "Liability is ₹0 from own assets, capped at the estate."
    assert llm.text_ok(text, facts, corpus) is not co_borrower


def test_missing_amount_is_rejected(setup):
    *_, facts, _ = setup
    assert not llm.complete("The bank owes ₹3,993.", facts)


def test_section_45_is_not_paraphrased(setup):
    assert "onus" not in setup[2]


# Saved and fallback
def test_saved_explanations_match_current_facts_and_pass_checks(setup, corpus):
    *_, facts, _ = setup
    saved = llm.saved_explanation(facts, corpus)
    assert saved is not None and saved.source == "saved"
    assert llm.complete(saved.english, facts) and llm.complete(saved.hindi, facts)


def test_changed_facts_do_not_reuse_saved_text(setup, corpus):
    assert llm.saved_explanation(setup[2] + " changed", corpus) is None


def test_live_failure_falls_back_to_saved(setup, corpus, monkeypatch):
    case, outcome, *_ = setup
    monkeypatch.setattr(llm, "generate", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("down")))
    assert llm.explain(case, outcome, SETTINGS, corpus, live=True).source == "saved"


def test_no_saved_text_falls_back_to_template(heir, corpus, monkeypatch):
    monkeypatch.setattr(llm, "load_saved", lambda *a: {})
    item = llm.explain(*heir, SETTINGS, corpus, live=False)
    assert item.source == "template" and "₹3,993" in item.english


class FakeClient:
    """Stands in for genai.Client; `answers` maps model name to a list of replies."""

    def __init__(self, answers):
        self.answers, self.calls, self.models = answers, [], self

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        reply = self.answers[model].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return type("Reply", (), {"text": json.dumps(reply)})()


def use_fake(monkeypatch, answers):
    client = FakeClient(answers)
    monkeypatch.setattr(llm.genai, "Client", lambda **k: client)
    return client


def test_retry_then_fallback_model(monkeypatch):
    client = use_fake(monkeypatch, {"m1": [TimeoutError(), TimeoutError()], "m2": [{"paragraphs": ["ok"]}]})
    answer = llm.generate("p", llm.PolishedLetter, SETTINGS, lambda a: True)
    assert answer.paragraphs == ["ok"] and client.calls == ["m1", "m1", "m2"]


def test_missing_model_is_not_retried(monkeypatch):
    gone = RuntimeError("gone")
    gone.code = 404
    client = use_fake(monkeypatch, {"m1": [gone], "m2": [{"paragraphs": ["ok"]}]})
    llm.generate("p", llm.PolishedLetter, SETTINGS, lambda a: True)
    assert client.calls == ["m1", "m2"]


def test_no_key_raises_clear_error():
    with pytest.raises(llm.LLMError):
        llm.generate("p", llm.PolishedLetter, config.Settings(), lambda a: True)


def test_polish_that_changes_a_number_keeps_the_original(monkeypatch, corpus):
    bad = {"paragraphs": ["The bank owes ₹4,000."]}
    use_fake(monkeypatch, {"m1": [bad, bad], "m2": [bad, bad]})
    original = ["The bank owes ₹3,993."]
    assert llm.polish_paragraphs(original, SETTINGS, corpus) == original


def test_good_polish_is_used(monkeypatch, corpus):
    use_fake(monkeypatch, {"m1": [{"paragraphs": ["The bank is liable to pay ₹3,993."]}]})
    assert llm.polish_paragraphs(["The bank owes ₹3,993."], SETTINGS, corpus) == ["The bank is liable to pay ₹3,993."]


@pytest.mark.parametrize("before,after,ok", [
    ("Submitted on 01 Nov 2026.", "Submitted on 1 Nov 2026.", True),
    ("Pay 0.50 now.", "Pay 0.50 now.", True),
    ("Submitted on 01 Nov 2026.", "Submitted on 10 Nov 2026.", False),
    ("Pay ₹100.", "Pay ₹1000.", False),
    ("₹12,000 is not leviable.", "₹12,000 is leviable.", False),
    ("It is payable only from the estate.", "It is payable from the estate.", False),
    ("Pay ₹12,000 to A and ₹1,68,000 to B.", "Pay ₹1,68,000 to A and ₹12,000 to B.", False),
])
def test_same_content_ignores_only_leading_zeroes(before, after, ok):
    assert llm._same_content(before, after) is ok


def test_polish_rejection_is_logged(caplog):
    llm._same_content("The bank owes ₹3,993.", "The bank owes ₹4,000.")
    assert "lost ['3993'], added ['4000'], or the order changed" in caplog.text


def test_locked_paragraphs_never_reach_the_model(heir, corpus, monkeypatch):
    client = use_fake(monkeypatch, {"m1": []})
    seen = []

    def fake(model, contents, config):
        seen.append(contents)
        sent = json.loads(contents.split("PARAGRAPHS (JSON):\n")[1])
        return type("Reply", (), {"text": json.dumps({"paragraphs": [p + " Thank you." for p in sent]})})()

    client.generate_content = fake
    for letter in drafts.build_letters(*heir, corpus):
        polished = llm.polish_paragraphs(letter.paragraphs, SETTINGS, corpus, letter.locked)
        assert all(new == old for old, new in zip(letter.paragraphs, polished) if old in letter.locked)
    assert len(seen) == 3  # the affidavit is not sent at all
    assert not any("leviable" in s.split("PARAGRAPHS")[1] or "ABCPD4821K" in s for s in seen)


def test_one_bad_paragraph_does_not_lose_the_good_ones(monkeypatch, corpus):
    use_fake(monkeypatch, {"m1": [{"paragraphs": ["Kindly reply in writing.", "It is leviable."]}]})
    result = llm.polish_paragraphs(["Please reply in writing.", "It is not leviable."], SETTINGS, corpus)
    assert result == ["Kindly reply in writing.", "It is not leviable."]


def test_every_legal_result_is_locked(setup, corpus):
    case, outcome, *_ = setup
    for letter in drafts.build_letters(case, outcome, corpus):
        for paragraph in letter.paragraphs:
            if any(w in paragraph for w in ("leviable", "liability", "unlawful", "Compensation", "Ombudsman", "unfair")):
                assert paragraph in letter.locked, paragraph


# Letters
def test_golden_letters(heir, corpus):
    letters = {x.key: x for x in drafts.build_letters(*heir, corpus)}
    assert set(letters) == {"bank", "lender", "insurer", "affidavit"}
    assert letters["bank"].title == letters["lender"].title == "Objection & Grievance by Legal Heir"
    bank, lender = drafts.letter_text(letters["bank"]), drafts.letter_text(letters["lender"])
    assert "at least ₹3,993" in bank and "succession certificate" in bank
    assert "₹0 from own assets, capped at the estate" in lender and "not leviable" in lender
    assert "29 Dec 2026" in lender
    assert "GCPP-992104" in drafts.letter_text(letters["insurer"])
    assert "RAJESH V. DESHMUKH" in drafts.letter_text(letters["affidavit"])


def test_letter_wording(setup, corpus):
    case, outcome, *_ = setup
    for letter in drafts.build_letters(case, outcome, corpus):
        assert llm.wording_ok(drafts.letter_text(letter)), letter.key


def test_co_borrower_letter_concedes_nothing(setup, corpus):
    case, outcome, _, co_borrower = setup
    lender = next(x for x in drafts.build_letters(case, outcome, corpus) if x.key == "lender")
    text = drafts.letter_text(lender)
    assert "personally liable" not in text
    assert ("My liability is ₹0" in text) is not co_borrower
    assert "₹12,000" in text and "₹1,68,000" in text


def test_bank_letter_without_completion_date(heir, corpus):
    case, _ = heir
    account = case.accounts[0]
    claim = account.claim.model_copy(update={"documents_complete_on": None})
    case = case.model_copy(update={"accounts": [account.model_copy(update={"claim": claim}), case.accounts[1]]})
    outcome = engine.run_case(case, RATE)
    assert outcome.get("DEP-06", "A") is not None and outcome.get("TAT-02") is None
    bank = next(x for x in drafts.build_letters(case, outcome, corpus) if x.key == "bank")
    text = drafts.letter_text(bank)
    assert "was submitted for settlement." in text
    assert "compensation" not in text and "None" not in text


def test_lender_letter_asks_for_no_calls_during_bereavement(heir, corpus):
    from datetime import date, time

    case, _ = heir
    event = case.loan.recovery_events[0].model_copy(update={"on": date(2027, 1, 10), "at": time(12, 0)})
    deceased = case.deceased.model_copy(update={"date_of_death": date(2027, 1, 5)})
    loan = case.loan.model_copy(update={"recovery_events": [event]})
    case = case.model_copy(update={"loan": loan, "deceased": deceased})
    lender = next(x for x in drafts.build_letters(case, engine.run_case(case, RATE), corpus) if x.key == "lender")
    paragraph = next(p for p in lender.paragraphs if "bereavement" in p)
    assert "10 Jan 2027" in paragraph and "write to me instead" in paragraph and paragraph in lender.locked
    assert any("Third Amendment Directions, 2026" in r for r in lender.references)


def test_one_letter_per_bank(heir, corpus):
    case, _ = heir
    second = case.accounts[0].model_copy(update={"account_id": "C", "bank_name": "Second Bank", "amount": 100_000})
    third = second.model_copy(update={"account_id": "D"})
    case = case.model_copy(update={"accounts": [*case.accounts, second, third]})
    letters = [x for x in drafts.build_letters(case, engine.run_case(case, RATE), corpus) if x.key.startswith("bank")]
    assert [x.key for x in letters] == ["bank", "bank_2"]
    first, other = map(drafts.letter_text, letters)
    assert "Bharat Commercial Bank" in first and "Second Bank" not in first and "account A of ₹11,50,000" in first
    assert "accounts C, D" in other and "account A " not in other and "these claims" in other
    assert letters[1].label == "Bank grievance: Second Bank"


def test_lender_letter_is_in_the_first_person(setup, corpus):
    case, outcome, *_ = setup
    lender = next(x for x in drafts.build_letters(case, outcome, corpus) if x.key == "lender")
    conduct = next(p for p in lender.paragraphs if "recovery conduct:" in p)
    assert "called Sunita" not in conduct and "from Sunita" not in conduct
    assert "called me at 9:40 PM" in conduct


@pytest.mark.parametrize("text,expected", [
    ("Agent called Sunita at home", "Agent called me at home"),
    ("Agent visited Sunita's office", "Agent visited my office"),
    ("Sunita was threatened", "I was threatened"),
    ("Agent called Sunitabai", "Agent called Sunitabai"),
])
def test_first_person(text, expected):
    assert drafts._first_person(text, "Sunita") == expected


def test_references_are_grouped(heir, corpus):
    refs = drafts.build_letters(*heir, corpus)[0].references
    assert len(refs) == 1 and refs[0].endswith("Para 7(h) and para 10, Para 31, Para 33")


def test_references_only_cite_law_we_hold(heir, corpus):
    blank = {c.instrument for c in corpus.values() if not c.verbatim_text}
    for letter in drafts.build_letters(*heir, corpus):
        assert not any(ref.startswith(tuple(blank)) for ref in letter.references)


def test_handed_off_case_cannot_be_drafted(corpus):
    case = load_case(config.CONTESTED_WILL_PATH)
    with pytest.raises(drafts.DraftingBlocked):
        drafts.build_letters(case, engine.run_case(case, RATE), corpus)


def test_docx_is_valid_and_has_clean_properties(heir, corpus):
    for letter in drafts.build_letters(*heir, corpus):
        with zipfile.ZipFile(io.BytesIO(drafts.to_docx(letter))) as pack:
            everything = " ".join(
                pack.read(n).decode("utf-8", "ignore") for n in pack.namelist() if n.endswith((".xml", ".rels"))
            ).lower()
        assert "python-docx" not in everything and "gemini" not in everything and "claude" not in everything


def test_live_explanation_that_drops_at_least_is_not_used(monkeypatch):
    case = load_case(config.GOLDEN_PATH)
    outcome = engine.run_case(case)
    for words, source in (("For the delay, the bank owes ₹3,993.", "saved"),
                          ("For the delay, the bank owes at least ₹3,993.", "gemini")):
        monkeypatch.setattr(llm, "generate_explanation",
                            lambda *a, words=words: llm.Explanation(english=words, hindi="", source="gemini"))
        assert llm.explain(case, outcome, SETTINGS, load_corpus(), live=True).source == source

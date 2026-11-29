"""Gemini: plain-language explanations and letter polish. It never decides a legal outcome.

Every output is checked (citations, numbers, wording). If a check or a call fails, a saved
explanation or the plain template is used instead.
"""
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from backend.config import DATA_DIR, Settings
from backend.corpus import Citation, text_citations_ok
from backend.schemas import CaseFile, CaseOutcome

logger = logging.getLogger(__name__)

EXPLANATIONS_PATH = DATA_DIR / "explanations.json"
ATTEMPTS_PER_MODEL = 2
_SMALL_NUMBER = 100
_FORBIDDEN = ("void", "legal notice", "cease and desist")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LEADING_ZEROES = re.compile(r"^0+(?=\d)")
_BARE_ZERO = re.compile(r"₹\s*0(?!\d|[.,]\d)")

EXPLAIN_RULES = """You explain settled legal outcomes to a bereaved family in India.
Rules:
- Use ONLY the facts below. Do not add any law, deadline, amount, name or advice that is not there.
- Do not change any outcome. Do not cite section numbers or citation IDs.
- Start with the loan, then the bank deposits, then the heirs' shares. Attach every date and amount to the same thing
  it is attached to in the facts. State only what applies to this family; no general statements about other heirs.
- Say "not leviable", never "void". Say the insurer must be approached, never that the lender cannot contact the family.
- Cover every point: liability, estate-only amount, charge not in the KFS, insurer, recovery breaches, Ombudsman dates,
  account A without extra documents, the bank's delay and compensation, account B, shares. One short sentence each.
- Write every amount exactly as in the facts, with the ₹ sign and commas. Say "at least" for the compensation.
- The Ombudsman dates apply only if there is no satisfactory reply; say so. Estate money is "मृतक की संपत्ति" in Hindi.
- Use ordinary digits (0-9) in both languages. Kind, plain words. One point per sentence, at most 20 words each.
- english: 8 to 10 sentences. hindi: the same points in everyday Hindi, only Devanagari words (names of months too),
  no English words except KFS and RBI. Say "वसूला नहीं जा सकता" for "not leviable". For reading aloud.
"""

ZERO_RULE = """- For the ₹0 liability, write exactly "₹0 from own assets, capped at the estate" in English and
  "अपनी संपत्ति से ₹0, सीमा केवल मृतक की संपत्ति तक" in Hindi.
"""

NO_ZERO_RULE = "- This person signed the loan and is personally liable. Never mention ₹0.\n"

# Section 45 burden of proof is too easily distorted in paraphrase (a live run reversed it), so INS rules stay on
# their cards with the verbatim text. INS-03 and OMB-02 are general paths, not outcomes of this case.
_NOT_EXPLAINED = {"INS-01", "INS-02", "INS-03", "INS-04", "OMB-02"}

POLISH_RULES = """Improve the wording of each paragraph of a letter written by a legal heir (not a lawyer).
Keep the meaning, every number, date, name and reference exactly. Add nothing. Formal, polite, plain English.
Keep the phrase "₹0 from own assets, capped at the estate" and the words "not leviable" word for word.
Keep all dates and times in the exact same numeric format (e.g., 9:40 PM, 01 Nov 2026).
Return the same number of paragraphs, in the same order.
"""


class LLMError(Exception):
    """Raised when no model produced a usable answer."""


class ExplanationText(BaseModel):
    english: str
    hindi: str


class Explanation(ExplanationText):
    """An explanation plus where it came from: gemini, saved or template."""

    source: str


class PolishedLetter(BaseModel):
    paragraphs: list[str]


# --- Calls -------------------------------------------------------------------

def _model_config(model: str, schema: type[BaseModel]) -> types.GenerateContentConfig:
    """JSON output; low thinking on Gemini 3+, temperature 0 on older models."""
    if model.startswith("gemini-2"):
        extra = {"temperature": 0.0, "thinking_config": types.ThinkingConfig(thinking_budget=0)}
    else:
        extra = {"thinking_config": types.ThinkingConfig(thinking_level="low")}
    return types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, **extra)


def _call(client: genai.Client, model: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
    """One call, parsed to the schema."""
    response = client.models.generate_content(model=model, contents=prompt, config=_model_config(model, schema))
    return schema.model_validate_json(response.text or "")


def generate(prompt: str, schema: type[BaseModel], settings: Settings,
             check: Callable[[BaseModel], bool]) -> BaseModel:
    """Try the main model then the fallback (two attempts each); return the first answer that passes `check`."""
    if not settings.gemini_api_key:
        raise LLMError("No Gemini key configured")
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000),
    )
    for model in dict.fromkeys([settings.gemini_model, settings.gemini_fallback_model]):
        for attempt in range(1, ATTEMPTS_PER_MODEL + 1):
            started = time.monotonic()
            try:
                answer = _call(client, model, prompt, schema)
            except (ValidationError, ValueError) as exc:
                logger.warning("%s attempt %d: unreadable answer (%s)", model, attempt, type(exc).__name__)
                continue
            except Exception as exc:  # network, quota and API errors all lead to the fallback
                logger.warning("%s attempt %d failed: %s", model, attempt, type(exc).__name__)
                if getattr(exc, "code", None) == 404:
                    break
                continue
            logger.info("%s answered in %.1fs", model, time.monotonic() - started)
            if check(answer):
                return answer
            logger.warning("%s attempt %d: answer rejected by checks", model, attempt)
    raise LLMError("No model gave a usable answer")


# --- Checks ------------------------------------------------------------------

def _numbers(text: str) -> set[str]:
    """Numbers in the text, without commas or leading zeroes (01 -> 1, 0.50 stays)."""
    return {_LEADING_ZEROES.sub("", n.replace(",", "").rstrip(".")) for n in _NUMBER.findall(text)}


def numbers_ok(text: str, facts: str) -> bool:
    """False if the text has a decimal, or a number of 100 or more, that is not in the facts."""
    allowed = _numbers(facts)
    for number in _numbers(text):
        if ("." in number or float(number) >= _SMALL_NUMBER) and number not in allowed:
            logger.warning("Rejected text with unknown number %s", number)
            return False
    return True


def wording_ok(text: str) -> bool:
    """Project wording rules: no forbidden terms; ₹0 always with its qualifier."""
    lowered = text.lower()
    if any(term in lowered for term in _FORBIDDEN):
        return False
    qualified = ("₹0 from own assets, capped at the estate", "अपनी संपत्ति से ₹0, सीमा केवल मृतक की संपत्ति तक")
    for phrase in qualified:
        lowered = lowered.replace(phrase.lower(), "")
    return not _BARE_ZERO.search(lowered)


def zero_ok(text: str, facts: str) -> bool:
    """₹0 may be mentioned only when the engine itself concluded it."""
    return "₹0 from own assets" in facts or "₹0" not in text


def text_ok(text: str, facts: str, corpus: dict[str, Citation]) -> bool:
    """All checks on one generated text."""
    return (bool(text.strip()) and numbers_ok(text, facts) and wording_ok(text) and zero_ok(text, facts)
            and text_citations_ok(text, corpus))


# --- Explanations ------------------------------------------------------------

def build_facts(case: CaseFile, outcome: CaseOutcome) -> str:
    """The only facts the model may use: names plus the engine's own conclusions."""
    lines = [f"Deceased: {case.deceased.name}, died {case.deceased.date_of_death:%d %b %Y}."]
    lines += [f"Heir: {h.name} ({h.relation})." for h in case.heirs]
    lines += [f"{r.issue} {r.conclusion}" for r in outcome.results if r.rule_id not in _NOT_EXPLAINED]
    return "\n".join(lines)


def facts_key(facts: str) -> str:
    """Short fingerprint; a saved explanation is used only for exactly the same facts."""
    return hashlib.sha256(facts.encode("utf-8")).hexdigest()[:16]


def load_saved(path: Path = EXPLANATIONS_PATH) -> dict[str, dict[str, str]]:
    """Saved explanations by fingerprint; empty if the file is missing or broken."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("No saved explanations: %s", type(exc).__name__)
        return {}


def template_explanation(outcome: CaseOutcome) -> Explanation:
    """Plain fallback built only from the engine's conclusions."""
    return Explanation(english=" ".join(r.conclusion for r in outcome.results), hindi="", source="template")


def saved_explanation(facts: str, corpus: dict[str, Citation], path: Path = EXPLANATIONS_PATH) -> Explanation | None:
    """A saved explanation for these exact facts that still passes every check."""
    row = load_saved(path).get(facts_key(facts))
    if not row or not all(text_ok(row.get(k, ""), facts, corpus) for k in ("english", "hindi")):
        return None
    return Explanation(english=row["english"], hindi=row["hindi"], source="saved")


def required_amounts(facts: str) -> set[str]:
    """Amounts that must appear, taken from the engine's own conclusions."""
    key_lines = ("Yes. ", "liability is", "not leviable", "to be claimed from", "Compensation of at least", "can collect")
    conclusions = [line.rpartition("? ")[2] for line in facts.splitlines() if any(k in line for k in key_lines)]
    return {m for text in conclusions for m in re.findall(r"₹[\d,]*\d", text)} - {"₹0"}


def complete(text: str, facts: str) -> bool:
    """True if every required amount is in the text, written as in the facts."""
    missing = {a for a in required_amounts(facts) if a not in text}
    if missing:
        logger.warning("Explanation left out %s", sorted(missing))
    return not missing


def generate_explanation(facts: str, settings: Settings, corpus: dict[str, Citation]) -> Explanation:
    """Live explanation from Gemini; raises LLMError."""
    answer = generate(
        f"{EXPLAIN_RULES}{ZERO_RULE if '₹0 from own assets' in facts else NO_ZERO_RULE}\nFACTS:\n{facts}", ExplanationText, settings,
        lambda a: all(text_ok(t, facts, corpus) and complete(t, facts) for t in (a.english, a.hindi)),
    )
    return Explanation(**answer.model_dump(), source="gemini")


def explain(case: CaseFile, outcome: CaseOutcome, settings: Settings, corpus: dict[str, Citation],
            live: bool) -> Explanation:
    """Best available explanation: saved first (instant), then live, then the template."""
    facts = build_facts(case, outcome)
    saved = saved_explanation(facts, corpus)
    if saved and not live:
        return saved
    if live:
        try:
            return generate_explanation(facts, settings, corpus)
        except LLMError as exc:
            logger.warning("Live explanation unavailable: %s", exc)
    return saved or template_explanation(outcome)


# --- Letters -----------------------------------------------------------------

def _same_content(original: str, polished: str) -> bool:
    """A polished paragraph must keep exactly the same numbers and the wording rules; rejections say why."""
    before, after = _numbers(original), _numbers(polished)
    if not polished.strip():
        logger.warning("Polish rejected: empty paragraph")
    elif before != after:
        logger.warning("Polish rejected: lost %s, added %s", sorted(before - after), sorted(after - before))
    elif not wording_ok(polished):
        logger.warning("Polish rejected: wording rules")
    else:
        return True
    return False


def polish_paragraphs(paragraphs: list[str], settings: Settings, corpus: dict[str, Citation]) -> list[str]:
    """Polished wording, or the original paragraphs if anything fails a check."""
    def check(answer: PolishedLetter) -> bool:
        pairs = list(zip(paragraphs, answer.paragraphs))
        return len(answer.paragraphs) == len(paragraphs) and all(
            _same_content(a, b) and text_citations_ok(b, corpus) for a, b in pairs
        )

    prompt = f"{POLISH_RULES}\nPARAGRAPHS (JSON):\n{json.dumps(paragraphs, ensure_ascii=False)}"
    try:
        return generate(prompt, PolishedLetter, settings, check).paragraphs
    except LLMError as exc:
        logger.warning("Letter polish unavailable: %s", exc)
        return paragraphs

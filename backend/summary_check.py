"""A second look at AI summaries: is each amount and date used for the thing the engine worked it out for?

Other checks make sure a number exists in the engine's results. This one catches a real number in the wrong place, such
as "the insurer pays" the amount that is not leviable, and a minimum written as the full amount. It is a word check on
English text, so it cannot catch everything; the engine's own key results are always shown next to an AI summary.
"""
import logging
import re

from backend.schemas import CaseOutcome, RuleResult

logger = logging.getLogger(__name__)

_FIGURE = re.compile(r"₹[\d,]*\d|\b\d{1,2} [A-Z][a-z]{2} \d{4}\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|;\s+|\n+")
_CLAUSE = re.compile(r",\s+| and (?=₹)| while | but ")
_TOPICS = {
    "LOAN-01": r"estate|liab",
    "LOAN-02": r"liab|signed|co-borrower",
    "LOAN-03": r"not leviable|cannot be (?:levied|charged|collected)|without explicit consent",
    "LOAN-04": r"insur|credit-life|cover|policy",
    "LOAN-06": r"bereave|mourning",
    "INS": r"insur|policy|investigat|credit-life",
    "TAT-01": r"bank|claim|settle|follow up|documents",
    # "The bank had to settle account A by..." is also the deadline; the bank must be named, as an insurer settles too.
    "TAT-02": r"late\b|delay|overdue|compensat|\bdue\b|\bbank\b.*\b(?:settle|pay|paid|release)",
    "OMB": r"ombudsman",
    "DEP": r"deposit|account|bank|route|claim|nominee|trustee",
    "HEIR": r"inherit|share|heir",
}
_KEY_RULES = ("LOAN-01", "LOAN-02", "LOAN-03", "LOAN-04", "LOAN-05", "LOAN-06", "DEP-06", "TAT-01", "TAT-02", "HEIR-01", "OMB-01")


def _topic(rule_id: str) -> str | None:
    return _TOPICS.get(rule_id) or _TOPICS.get(rule_id.split("-")[0])


def _matches(rule_ids: set[str], text: str) -> bool:
    return any((topic := _topic(r)) and re.search(topic, text, re.IGNORECASE) for r in rule_ids)


def misplaced_figures(text: str, results: list[RuleResult]) -> list[str]:
    """Figures used in a sentence about something else. Empty means nothing suspicious was found."""
    owners: dict[str, set[str]] = {}
    for result in results:
        for figure in _FIGURE.findall(f"{result.conclusion} {result.action_required}"):
            owners.setdefault(figure, set()).add(result.rule_id)
    every_rule = {r.rule_id for r in results}
    wrong = []
    for sentence in _SENTENCE.split(text):
        previous = ""
        for clause in _CLAUSE.split(sentence):
            context, previous = f"{previous}, {clause}", clause
            for figure in _FIGURE.findall(clause):
                rules = owners.get(figure)
                # The clause before counts too: "liable under the contract, up to ₹90,500".
                if not rules or figure == "₹0" or _matches(rules, context):
                    continue
                # A clause with no subject of its own is judged by its whole sentence.
                if _matches(every_rule - rules, clause) or not _matches(rules, sentence):
                    wrong.append(figure)
    if wrong:
        logger.warning("Summary check: %d figure(s) used in the wrong place", len(wrong))
    return wrong


_FLOOR = re.compile(r"\bat least (₹[\d,]*\d)", re.IGNORECASE)
_LEAST = r"\b(?:at least|(?:at )?(?:a )?minimum|(?:no|not) less than)\b"


def minimum_as_exact(text: str, results: list[RuleResult]) -> list[str]:
    """Amounts the engine gives as "at least" that the text never calls a minimum, so they read as the full amount.

    The words must belong to the amount: "at least 13 days late and owes ₹3,993" does not count.
    """
    conclusions = " ".join(r.conclusion for r in results)
    floors = set(_FLOOR.findall(conclusions))
    exact = set(_FIGURE.findall(_FLOOR.sub("", conclusions)))  # the same amount may also be an exact figure elsewhere
    wrong = []
    for figure in sorted(floors - exact):
        amount = rf"[*_]*{re.escape(figure)}(?![\d,]*\d)[*_]*"
        said = rf"{_LEAST}(?:\s+[A-Za-z]+){{0,4}}\s+{amount}|{amount}\s+(?:or more\b|{_LEAST})"
        if re.search(amount, text) and not re.search(said, text, re.IGNORECASE):
            wrong.append(figure)
    if wrong:
        logger.warning("Summary check: %d minimum amount(s) written as exact", len(wrong))
    return wrong


_IMAGINED = re.compile(r"\b(?:if|would|were|had|could)\b", re.IGNORECASE)


def imagined_as_real(text: str, real_facts: str, imagined: list[RuleResult]) -> list[str]:
    """Figures that exist only in a "what if" result but are written as the family's own. The sentence, or the one before
    it, must say "if" or "would"."""
    only_imagined = {f for r in imagined for f in _FIGURE.findall(f"{r.conclusion} {r.action_required}")} - set(
        _FIGURE.findall(real_facts))
    wrong, before = [], ""
    for sentence in _SENTENCE.split(text):
        if not _IMAGINED.search(f"{before} {sentence}"):
            wrong += [f for f in _FIGURE.findall(sentence) if f in only_imagined]
        before = sentence
    if wrong:
        logger.warning("Summary check: %d imagined figure(s) written as real", len(wrong))
    return wrong


def key_results(outcome: CaseOutcome) -> list[str]:
    """The main results in the engine's own words, shown next to every AI summary."""
    several = len({r.facts_used["lender"] for r in outcome.results if "lender" in r.facts_used}) > 1
    lines = []
    for rule_id in _KEY_RULES:
        for result in outcome.results:
            if result.rule_id == rule_id:
                name = result.facts_used.get("lender") if several else None
                lines.append(f"{name}: {result.conclusion}" if name else
                             f"RBI Ombudsman: {result.conclusion}" if rule_id == "OMB-01" else result.conclusion)
    return lines

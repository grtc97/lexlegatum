"""Verbatim legal corpus: load, look up by citation ID, and reject unknown citations."""
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.config import CORPUS_PATH

logger = logging.getLogger(__name__)

PENDING_TEXT = "Text pending verification against the official source."
_CITATION_PATTERN = re.compile(
    r"\b(?:RBIOS[0-9]+|(?:RBI|HSA|CPC|INS|ISA|IRDAI|IOB|BR|SC|CA|DPDP)(?:-[A-Z0-9]+)+)\b"
)


class CorpusError(Exception):
    """Raised when the corpus cannot be loaded."""


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    instrument: str
    para: str = ""
    verbatim_text: str = ""
    plain_summary: str = ""
    source_url: str = ""
    verified: bool = False

    def display_text(self) -> str:
        """Verbatim text, or an honest placeholder. Never generated text."""
        return self.verbatim_text.strip() or PENDING_TEXT


def load_corpus(path: Path = CORPUS_PATH) -> dict[str, Citation]:
    """Load the corpus keyed by citation ID; duplicate IDs are an error."""
    try:
        entries = [Citation.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error("Could not load corpus: %s", exc)
        raise CorpusError("Could not load the legal corpus") from exc
    corpus = {entry.citation_id: entry for entry in entries}
    if len(corpus) != len(entries):
        raise CorpusError("Duplicate citation IDs in the corpus")
    return corpus


def get_rules(citation_ids: Iterable[str], corpus: dict[str, Citation]) -> list[Citation]:
    """Return corpus entries for the IDs, skipping (and logging) unknown ones."""
    wanted = list(citation_ids)
    for missing in unknown_citations(wanted, corpus):
        logger.error("Unknown citation ID: %s", missing)
    return [corpus[c] for c in wanted if c in corpus]


def unknown_citations(citation_ids: Iterable[str], corpus: dict[str, Citation]) -> list[str]:
    """Citation IDs that are not in the corpus."""
    return [c for c in citation_ids if c not in corpus]


def text_citations_ok(text: str, corpus: dict[str, Citation]) -> bool:
    """False if LLM text mentions any citation-like ID that is not in the corpus."""
    unknown = unknown_citations(_CITATION_PATTERN.findall(text), corpus)
    if unknown:
        logger.warning("Rejected text with unknown citations: %s", unknown)
    return not unknown

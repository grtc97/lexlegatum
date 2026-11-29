"""Configuration: environment settings, legal constants, paths and logging."""
import logging
import os
from dataclasses import dataclass, field
from datetime import date, time
from decimal import Decimal, InvalidOperation
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
CORPUS_PATH = DATA_DIR / "corpus.json"
GOLDEN_PATH = DATA_DIR / "golden.json"
CONTESTED_WILL_PATH = DATA_DIR / "edge_contested_will.json"
PI_CLAIMS_PATH = DATA_DIR / "pi_claims.csv"
LEXEVAL_PATH = DATA_DIR / "lexeval20.json"
LEXEVAL_RESULTS_PATH = DATA_DIR / "lexeval_results.json"

# Legal constants used by the rules engine. Each is backed by a corpus citation.
SIMPLIFIED_LIMIT_COMMERCIAL = 1_500_000
SIMPLIFIED_LIMIT_COOPERATIVE = 500_000
SETTLEMENT_DAYS = 15
COMPENSATION_MARGIN = Decimal("4")
LOCKER_PENALTY_PER_DAY = 5_000
OMBUDSMAN_WAIT_DAYS = 30
OMBUDSMAN_FILING_DAYS = 90
SECTION45_YEARS = 3
HEALTH_MORATORIUM_MONTHS = 60
CALL_WINDOW_START = time(8, 0)
CALL_WINDOW_END = time(19, 0)
NEW_RECOVERY_RULES_FROM = date(2027, 1, 1)
NAME_MATCH_THRESHOLD = 75

DEFAULT_BANK_RATE = Decimal("5.75")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """Runtime settings. API keys are hidden from repr so they never reach the logs."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_model: str = "gemini-3.6-flash"
    llm_timeout_s: int = 15
    bank_rate: Decimal = DEFAULT_BANK_RATE
    demo_mode: bool = False
    log_level: str = "INFO"
    elevenlabs_api_key: str = field(default="", repr=False)
    elevenlabs_model_id: str = ""
    elevenlabs_voice_id: str = ""


def _env_decimal(name: str, default: Decimal) -> Decimal:
    """Read a positive decimal from the environment, falling back to the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = Decimal(raw)
    except InvalidOperation:
        value = Decimal("-1")
    if not value.is_finite() or value <= 0:
        logger.warning("%s is not a valid positive number; using %s", name, default)
        return default
    return value


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment, falling back to the default."""
    return int(_env_decimal(name, Decimal(default)))


def get_settings() -> Settings:
    """Load .env and return the settings."""
    load_dotenv(ROOT / ".env")
    defaults = Settings()
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL") or defaults.gemini_model,
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL") or defaults.gemini_fallback_model,
        llm_timeout_s=_env_int("LLM_TIMEOUT_S", defaults.llm_timeout_s),
        bank_rate=_env_decimal("BANK_RATE", DEFAULT_BANK_RATE),
        demo_mode=os.getenv("DEMO_MODE", "false").strip().lower() in {"1", "true", "yes"},
        log_level=(os.getenv("LOG_LEVEL") or defaults.log_level).upper(),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", ""),
        elevenlabs_model_id=os.getenv("ELEVENLABS_MODEL_ID", ""),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", ""),
    )


def setup_logging(level: str = "INFO") -> None:
    """Log to the console and logs/lexlegatum.log; console only if the file is not writable."""
    root = logging.getLogger()
    if root.handlers:
        return
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        LOG_DIR.mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler(LOG_DIR / "lexlegatum.log", maxBytes=1_000_000, backupCount=2))
    except OSError as exc:
        logger.warning("File logging disabled: %s", exc)
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )

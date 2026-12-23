"""Configuration: environment settings, legal constants, paths and logging."""
import logging
import os
from dataclasses import dataclass, field, replace
from datetime import date, time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
CORPUS_PATH = DATA_DIR / "corpus.json"
GOLDEN_PATH = DATA_DIR / "golden.json"
CONTESTED_WILL_PATH = DATA_DIR / "edge_contested_will.json"
BEREAVEMENT_PATH = DATA_DIR / "bereavement_2027.json"
REPORT_URL = "https://github.com/grtc97/lexlegatum/issues/new"
TWO_LOANS_PATH = DATA_DIR / "two_loans_small_estate.json"
PI_CLAIMS_PATH = DATA_DIR / "pi_claims.csv"
LEGAL_VALUES_PATH = DATA_DIR / "legal_values.json"
MODEL_PRICES_PATH = DATA_DIR / "model_prices.json"
LEXEVAL_PATH = DATA_DIR / "lexeval20.json"
LEXEVAL_RESULTS_PATH = DATA_DIR / "lexeval_results.json"
AGENT_GOALS_PATH = DATA_DIR / "agent_goals.json"
AGENT_EVAL_RESULTS_PATH = DATA_DIR / "agent_eval_results.json"

# Legal constants used by the rules engine. Each is backed by a corpus citation.
# RBI limits, the Bank Rate and Ombudsman periods change over time, so they are in data/legal_values.json with dates.
SECTION45_YEARS = 3
HEALTH_MORATORIUM_MONTHS = 60
CALL_WINDOW_START = time(8, 0)
CALL_WINDOW_END = time(19, 0)
KFS_RULE_FROM = date(2024, 10, 1)  # RBI KFS circular, para 11: loans sanctioned on or after this date
NEW_RECOVERY_RULES_FROM = date(2027, 1, 1)
# RBI's para 100Y(6) gives no number of days. This is our own working period, not law; a case can set its own end date.
BEREAVEMENT_DAYS = 30
NAME_MATCH_THRESHOLD = 75

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """Runtime settings. API keys are hidden from repr so they never reach the logs."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_model: str = "gemini-3.6-flash"
    llm_timeout_s: int = 15
    demo_mode: bool = False
    live_ai_enabled: bool = False
    gemini_daily_token_budget: int = 150_000  # all visitors together, per UTC day; 0 = unlimited
    live_agent_runs_per_session: int = 2
    live_calls_per_session: int = 5
    redis_url: str = field(default="", repr=False)
    redis_token: str = field(default="", repr=False)
    log_level: str = "INFO"
    elevenlabs_api_key: str = field(default="", repr=False)
    elevenlabs_model_id: str = ""
    elevenlabs_voice_id: str = ""

    @property
    def live_ai(self) -> bool:
        """The server's decision; nothing a visitor does can change it."""
        return self.live_ai_enabled and bool(self.gemini_api_key.strip())


def _env_flag(name: str) -> bool:
    """True only for 1, true or yes."""
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """Read a whole number from the environment, falling back to the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        logger.warning("%s is not a whole number of %s or more; using %s", name, minimum, default)
        return default
    return value


def get_settings() -> Settings:
    """Load .env and return the settings."""
    load_dotenv(ROOT / ".env")
    defaults = Settings()
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL") or defaults.gemini_model,
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL") or defaults.gemini_fallback_model,
        llm_timeout_s=_env_int("LLM_TIMEOUT_S", defaults.llm_timeout_s),
        demo_mode=_env_flag("DEMO_MODE"),
        live_ai_enabled=_env_flag("LIVE_AI_ENABLED"),
        gemini_daily_token_budget=_env_int("GEMINI_DAILY_TOKEN_BUDGET", defaults.gemini_daily_token_budget, 0),
        live_agent_runs_per_session=_env_int("LIVE_AGENT_RUNS_PER_SESSION", defaults.live_agent_runs_per_session, 0),
        live_calls_per_session=_env_int("LIVE_CALLS_PER_SESSION", defaults.live_calls_per_session, 0),
        redis_url=os.getenv("UPSTASH_REDIS_REST_URL", "").strip(),
        redis_token=os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip(),
        log_level=(os.getenv("LOG_LEVEL") or defaults.log_level).upper(),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", ""),
        elevenlabs_model_id=os.getenv("ELEVENLABS_MODEL_ID", ""),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", ""),
    )


def owner_settings() -> Settings:
    """Settings for the paid scripts that only the project's owner starts: live AI on, no daily budget."""
    return replace(get_settings(), live_ai_enabled=True, gemini_daily_token_budget=0)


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

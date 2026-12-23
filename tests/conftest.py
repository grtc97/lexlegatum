"""Every test runs offline: no real key, live AI off and an empty token counter, whatever the local .env says."""
import pytest

from backend import limits


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("GEMINI_API_KEY", "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "GEMINI_DAILY_TOKEN_BUDGET",
                 "LIVE_AGENT_RUNS_PER_SESSION", "LIVE_CALLS_PER_SESSION", "DEMO_MODE"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("LIVE_AI_ENABLED", "false")
    limits.reset()


@pytest.fixture
def live_ai(monkeypatch):
    """Live AI allowed by the server, with a key that Google does not know."""
    monkeypatch.setenv("LIVE_AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")

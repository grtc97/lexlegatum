"""Spending limits: the server switch, the daily budget and the per-session limits. No network calls."""
import json
import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest
import requests
from streamlit.testing.v1 import AppTest

from backend import agent, config, engine, limits, llm
from backend.corpus import load_corpus
from backend.schemas import load_case
from test_agent import call, text

LIVE = config.Settings(gemini_api_key="x", live_ai_enabled=True, gemini_model="m1", gemini_fallback_model="m2")
CORPUS = load_corpus()
GOLDEN = load_case(config.GOLDEN_PATH)


def limited(budget, **changes):
    return config.replace(LIVE, gemini_daily_token_budget=budget, **changes)


def used(prompt=0, output=0, thinking=0):
    return SimpleNamespace(prompt_token_count=prompt, candidates_token_count=output, thoughts_token_count=thinking)


def today_total():
    return limits._memory.add(limits._today().isoformat(), 0)


def refused(code):
    error = RuntimeError("refused")
    error.code = code
    return error


class Client:
    """Scripted Gemini: each turn is an exception, or text or parts with a token count."""

    def __init__(self, *turns):
        self.turns, self.calls, self.models = list(turns), 0, self

    def generate_content(self, model, contents, config):
        self.calls += 1
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        answer, tokens = turn
        parts = [] if isinstance(answer, str) else answer
        content = agent.types.Content(role="model", parts=parts)
        return SimpleNamespace(text=answer, usage_metadata=tokens, candidates=[SimpleNamespace(content=content)])


def use(monkeypatch, *turns):
    client = Client(*turns)
    monkeypatch.setattr(llm.genai, "Client", lambda **k: client)
    return client


def letter(settings=LIVE, check=lambda a: True):
    return llm.generate("p", llm.PolishedLetter, settings, check)


GOOD = json.dumps({"paragraphs": ["ok"]})


# --- Server switch ------------------------------------------------------------------------

@pytest.mark.parametrize("settings", [config.replace(LIVE, live_ai_enabled=False), config.replace(LIVE, live_ai_enabled=False, demo_mode=False)])
def test_switched_off_means_no_model_call_even_with_a_key(monkeypatch, settings):
    client = use(monkeypatch)
    with pytest.raises(limits.LiveAIOff):
        letter(settings)
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS), settings, client)
    assert run.status == agent.LIMITED and "Live AI is off" in run.blocked and client.calls == 0 and today_total() == 0


@pytest.mark.parametrize("enabled, key, live", [("true", "k", True), ("", "k", False), ("false", "k", False), ("maybe", "k", False),
                                                ("true", "", False), ("true", "  ", False)])
def test_live_ai_needs_the_switch_and_a_key(monkeypatch, enabled, key, live):
    monkeypatch.setenv("LIVE_AI_ENABLED", enabled)
    monkeypatch.setenv("GEMINI_API_KEY", key)
    assert config.get_settings().live_ai is live


def test_settings_have_safe_defaults_and_hide_secrets(monkeypatch):
    found = config.get_settings()
    assert (found.gemini_daily_token_budget, found.live_agent_runs_per_session, found.live_calls_per_session) == (150_000, 2, 5)
    for bad in ("-1", "lots", "1.5"):
        monkeypatch.setenv("GEMINI_DAILY_TOKEN_BUDGET", bad)
        assert config.get_settings().gemini_daily_token_budget == 150_000
    monkeypatch.setenv("GEMINI_DAILY_TOKEN_BUDGET", "0")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "hidden-token")
    assert config.get_settings().gemini_daily_token_budget == 0 and "hidden-token" not in repr(config.get_settings())


def test_the_owners_scripts_are_not_limited():
    assert config.owner_settings().live_ai_enabled and config.owner_settings().gemini_daily_token_budget == 0


# --- Counting -------------------------------------------------------------------------------

def test_input_output_and_thinking_are_counted(monkeypatch):
    use(monkeypatch, (GOOD, used(1_000, 200, 300)))
    letter()
    assert today_total() == 1_500


def test_answers_that_cannot_be_used_are_counted(monkeypatch):
    client = use(monkeypatch, ("not json", used(100, 10)), (GOOD, used(100, 20)), ("{}", used(100, 30)), (GOOD, used(100, 40)))
    with pytest.raises(llm.LLMError):
        letter(check=lambda a: False)
    assert client.calls == 4 and today_total() == 500


def test_a_refused_call_is_free_but_a_timeout_keeps_its_estimate(monkeypatch):
    use(monkeypatch, refused(429), refused(503), (GOOD, used(100)))
    letter()
    assert today_total() == 100
    limits.reset()
    use(monkeypatch, TimeoutError(), refused(504), (GOOD, used(100)))
    letter()
    assert today_total() == 2 * limits.OUTPUT_ALLOWANCE + 100


def test_a_reply_without_a_count_keeps_the_estimate(monkeypatch):
    use(monkeypatch, (GOOD, None))
    letter()
    assert today_total() == limits.OUTPUT_ALLOWANCE


def test_the_agent_counts_every_turn_retry_and_empty_reply():
    client = Client(TimeoutError(), ([], used(500)), ([call("get_case_overview")], used(1_000, 50, 50)), ([text("Done.")], used(2_000, 100)))
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS), LIVE, client)
    size = agent._fixed_size("m1") + len(f"Family's goal: {run.goal}")
    assert run.status == agent.DONE and client.calls == 4
    assert today_total() == size // limits.CHARS_PER_TOKEN + limits.OUTPUT_ALLOWANCE + 500 + 1_100 + 2_100


# --- The daily budget -------------------------------------------------------------------------

def test_a_used_up_budget_stops_the_call_and_the_retry(monkeypatch):
    client = use(monkeypatch, ("not json", used(5_000)))
    with pytest.raises(limits.BudgetReached, match="Today's live AI limit is reached"):
        letter(limited(6_000))  # the first answer is unusable, and there is no room for the retry
    assert client.calls == 1 and today_total() == 5_000
    with pytest.raises(limits.BudgetReached):
        letter(limited(6_000))
    assert client.calls == 1 and today_total() == 5_000


def test_zero_means_unlimited(monkeypatch):
    use(monkeypatch, *[(GOOD, used(10**9))] * 3)
    for _ in range(3):
        letter(limited(0))


def test_explanations_and_letters_pass_the_reason_on(monkeypatch):
    use(monkeypatch)
    with pytest.raises(limits.BudgetReached):
        llm.explain(GOLDEN, engine.run_case(GOLDEN), limited(10), CORPUS, live=True)
    with pytest.raises(limits.BudgetReached):
        llm.polish_paragraphs(["Dear Sir"], limited(10), CORPUS)
    assert llm.explain(GOLDEN, engine.run_case(GOLDEN), limited(10), CORPUS, live=False).source == "saved"


def test_the_budget_stops_an_agent_before_it_starts():
    client = Client()
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS), limited(100), client)
    assert run.status == agent.LIMITED and not run.steps and client.calls == 0 and "Today's live AI limit" in run.blocked


def test_the_budget_stops_an_agent_partway_and_keeps_its_steps():
    client = Client(([call("get_case_overview")], used(5_000)), ([call("heir_shares")], used(9_000)), ([text("Done.")], used(1)))
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS), limited(15_000), client)
    assert run.status == agent.LIMITED and client.calls == 2 and [s.tool for s in run.steps] == ["get_case_overview", "heir_shares"]
    assert not run.final and today_total() == 14_000


def test_the_budget_can_end_while_the_family_is_answering():
    client = Client(([call("ask_family", fact="co_borrower")], used(14_000)))
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS), limited(15_000), client)
    assert run.status == agent.WAITING
    agent.advance(agent.answer(run, "no"), limited(15_000), client)
    assert run.status == agent.LIMITED and client.calls == 1 and run.answers == {"co_borrower": "no"}


def test_a_human_stop_is_kept_when_the_budget_ends():
    contested = load_case(config.CONTESTED_WILL_PATH)
    client = Client(([call("route_account", account_id="W")], used(14_000)))
    run = agent.advance(agent.AgentRun(contested, None, CORPUS), limited(15_000), client)
    assert run.status == agent.HANDED_OFF and client.calls == 1


def test_the_budget_starts_again_on_a_new_utc_day(monkeypatch):
    days = iter([date(2026, 12, 31)])
    monkeypatch.setattr(limits, "_today", lambda: next(days))
    hold = limits.reserve(limited(5_000), "m1", 0)
    hold.settle(used(4_000))
    days = iter([date(2026, 12, 31), date(2027, 1, 1)])
    with pytest.raises(limits.BudgetReached):
        limits.reserve(limited(5_000), "m1", 0)
    over_midnight = limits.reserve(limited(5_000), "m1", 0)
    assert over_midnight.day == "2027-01-01"
    hold.tokens = 4_000
    hold.settle(used(4_500))  # a late correction goes to the day the call was made
    assert limits._memory._used == {"2026-12-31": 4_500, "2027-01-01": limits.OUTPUT_ALLOWANCE}


def test_the_day_is_utc():
    assert limits._today() == limits.datetime.now(limits.UTC).date()


def test_only_two_days_are_kept():
    for day in range(1, 10):
        limits._memory.add(f"2027-01-0{day}", 1)
    assert list(limits._memory._used) == ["2027-01-08", "2027-01-09"]


def test_calls_at_the_same_moment_cannot_pass_the_budget_together():
    def attempt(_):
        try:
            limits.reserve(limited(10 * limits.OUTPUT_ALLOWANCE), "m1", 0)
            return 1
        except limits.BudgetReached:
            return 0

    with ThreadPoolExecutor(40) as pool:
        assert sum(pool.map(attempt, range(400))) == 10
    assert today_total() == 10 * limits.OUTPUT_ALLOWANCE


def test_many_threads_lose_no_tokens(monkeypatch):
    monkeypatch.setattr(llm.genai, "Client", lambda **k: Client((GOOD, used(100, 23))))
    with ThreadPoolExecutor(20) as pool:
        list(pool.map(lambda _: letter(limited(10**9)), range(200)))
    assert today_total() == 200 * 123


def test_each_agent_run_logs_its_tokens_and_nothing_about_the_case(caplog):
    caplog.set_level(logging.INFO)
    client = Client(([call("get_case_overview")], used(1_000, 50)), ([text("Done.")], used(2_000, 100)))
    run = agent.advance(agent.AgentRun(GOLDEN, None, CORPUS, goal="Private goal"), LIVE, client)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Agent run"))
    assert f"{run.run_id} done: 3150 tokens (3000 input, 150 output)" in line
    assert "Live AI today: 3,150 of 150,000 tokens" in caplog.text
    assert "Private goal" not in caplog.text and "Deshmukh" not in caplog.text


# --- Redis ------------------------------------------------------------------------------------

REDIS = {"redis_url": "https://example.upstash.io/", "redis_token": "secret-token"}


@pytest.fixture
def redis(monkeypatch):
    """A tiny Redis behind requests.post."""
    data, lock, sent = {}, limits.threading.Lock(), []

    def post(url, json, timeout, allow_redirects, headers):
        assert url == "https://example.upstash.io/pipeline" and headers == {"Authorization": "Bearer secret-token"}
        assert timeout == limits.REDIS_TIMEOUT_S and allow_redirects is False
        with lock:
            sent.append(json)
            (name, key, tokens), expire = json
            assert name == "INCRBY" and expire == ["EXPIRE", key, str(limits.REDIS_KEEP_S)]
            data[key] = data.get(key, 0) + int(tokens)
            return SimpleNamespace(status_code=200, json=lambda total=data[key]: [{"result": total}, {"result": 1}])

    monkeypatch.setattr(limits.requests, "post", post)
    return data


def test_redis_keeps_the_count_after_a_restart(monkeypatch, redis):
    use(monkeypatch, (GOOD, used(5_000)))
    letter(limited(6_000, **REDIS))
    limits.reset()  # what a restart does to the counter in memory
    with pytest.raises(limits.BudgetReached):
        letter(limited(6_000, **REDIS))
    assert list(redis.values()) == [5_000] and next(iter(redis)).startswith("lexlegatum:gemini_tokens:20")


def test_redis_never_lets_more_through_than_the_budget(redis):
    def attempt(_):
        try:
            return bool(limits.reserve(limited(10 * limits.OUTPUT_ALLOWANCE, **REDIS), "m1", 0))
        except limits.BudgetReached:
            return False

    with ThreadPoolExecutor(20) as pool:
        passed = sum(pool.map(attempt, range(100)))
    assert 1 <= passed <= 10 and list(redis.values()) == [passed * limits.OUTPUT_ALLOWANCE]


@pytest.mark.parametrize("reply", [
    requests.ConnectionError("https://example.upstash.io secret-token"), SimpleNamespace(status_code=401, json=dict),
    SimpleNamespace(status_code=200, json=lambda: [{"error": "ERR"}, {"result": 1}]), SimpleNamespace(status_code=200, json=lambda: {}),
    SimpleNamespace(status_code=200, json=lambda: [{"result": None}, {"result": 1}]), SimpleNamespace(status_code=200, json=lambda: [])])
def test_a_broken_redis_blocks_the_call_and_leaks_nothing(monkeypatch, caplog, reply):
    def post(*args, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(limits.requests, "post", post)
    client = use(monkeypatch)
    with pytest.raises(limits.CounterUnavailable, match="not available right now"):
        letter(limited(150_000, **REDIS))
    assert client.calls == 0 and "secret-token" not in caplog.text and "upstash" not in caplog.text


@pytest.mark.parametrize("changes", [{"redis_token": ""}, {"redis_url": ""}, {"redis_url": "http://example.upstash.io"}])
def test_half_a_redis_setup_blocks_instead_of_not_counting(monkeypatch, changes):
    monkeypatch.setattr(limits.requests, "post", lambda *a, **k: pytest.fail("a request was sent"))
    with pytest.raises(limits.CounterUnavailable):
        limits.reserve(limited(150_000, **{**REDIS, **changes}), "m1", 0)


def test_an_answer_is_still_used_if_redis_fails_after_the_call(monkeypatch, redis):
    working = limits.requests.post

    def answer(*args, **kwargs):
        monkeypatch.setattr(limits.requests, "post", lambda *a, **k: SimpleNamespace(status_code=500))
        return SimpleNamespace(text=GOOD, usage_metadata=used(9_000))

    monkeypatch.setattr(llm.genai, "Client", lambda **k: SimpleNamespace(models=SimpleNamespace(generate_content=answer)))
    assert letter(limited(150_000, **REDIS)).paragraphs == ["ok"]
    monkeypatch.setattr(limits.requests, "post", working)
    assert list(redis.values()) == [limits.OUTPUT_ALLOWANCE]


# --- The app ------------------------------------------------------------------------------------

def open_app():
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    return at


def words(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.info, *at.warning, *at.error])


def live_buttons(at):
    return {b.key for b in at.button if b.key in {"explain_live", "agent_start"} or str(b.key).startswith("polish_")}


@pytest.fixture
def no_model(monkeypatch):
    def client(**kwargs):
        raise AssertionError("a model client was made")

    monkeypatch.setattr(llm.genai, "Client", client)


@pytest.mark.parametrize("enabled, key", [("false", "a-key"), ("true", "")])
def test_a_visitor_cannot_turn_live_ai_on(monkeypatch, no_model, enabled, key):
    monkeypatch.setenv("LIVE_AI_ENABLED", enabled)
    monkeypatch.setenv("GEMINI_API_KEY", key)
    at = open_app()
    for attempt in ({}, {"demo_mode": False}, {"demo_mode": False, "ai_consent": True, "agent_start": True}):
        for name, value in attempt.items():
            at.session_state[name] = value
        at.run()
        assert not at.exception and not live_buttons(at) and not [t for t in at.toggle if t.key == "demo_mode"]
        assert words(at).count("Live AI is off on this site; saved results are shown.") == 1 and at.button(key="agent_play")


def test_demo_mode_makes_no_model_call(live_ai, no_model):
    at = open_app()
    at.toggle(key="demo_mode").set_value(True).run()
    assert not live_buttons(at) and "Saved Gemini explanation" in words(at)
    at.button(key="agent_play").click().run()
    at.button(key="agent_yes").click().run()
    assert not at.exception and today_total() == 0


def test_the_app_says_the_daily_limit_is_reached_and_uses_saved_results(live_ai, no_model, monkeypatch):
    monkeypatch.setattr(llm.genai, "Client", lambda **k: Client())  # it may be made, but every call would fail the test
    monkeypatch.setenv("GEMINI_DAILY_TOKEN_BUDGET", "100")
    at = open_app()
    letters = [t.value for t in at.text]
    for button in ("explain_live", "polish_lender", "agent_start"):
        at.button(key=button).click().run()
        assert not at.exception and "Today's live AI limit is reached" in words(at) and "could not reach the model" not in words(at)
    assert "Saved Gemini explanation" in words(at) and [t.value for t in at.text] == letters
    assert at.session_state["live_calls_used"] == 0 and at.session_state["live_runs_used"] == 0  # nothing was used
    at.button(key="agent_play").click().run()
    at.button(key="agent_yes").click().run()
    assert not at.exception and any("₹1,80,400" in s.value for s in at.success)
    at.button(key="agent_reset").click().run()
    assert at.button(key="agent_start")


def test_an_agent_stopped_partway_shows_its_steps_and_the_recorded_run(live_ai, monkeypatch):
    client = Client(([call("get_case_overview")], used(9_000)), ([call("heir_shares")], used(9_000)))
    monkeypatch.setattr(llm.genai, "Client", lambda **k: client)
    monkeypatch.setenv("GEMINI_DAILY_TOKEN_BUDGET", "18500")
    at = open_app()
    at.button(key="agent_start").click().run()
    assert not at.exception and client.calls == 2 and "Today's live AI limit is reached" in words(at)
    assert sum(m.value.startswith(("**1. ", "**2. ")) for m in at.markdown) == 2
    assert at.button(key="agent_play") and at.button(key="agent_reset") and at.session_state["live_runs_used"] == 1


def test_a_session_gets_two_agent_runs(live_ai, monkeypatch):
    client = Client(*[([text("Hello.")], used(10))] * 8)
    monkeypatch.setattr(llm.genai, "Client", lambda **k: client)
    at = open_app()
    for _ in range(2):
        at.button(key="agent_start").click().run()
        at.button(key="agent_reset").click().run()
    calls = client.calls
    assert not at.exception and "limit of 2 live agent runs is reached" in words(at) and "agent_start" not in live_buttons(at)
    assert at.button(key="agent_play") and "explain_live" in live_buttons(at)
    at.run()
    assert client.calls == calls
    assert "agent_start" in live_buttons(open_app())  # a new session starts again; the daily budget is the real limit


def test_a_session_gets_five_other_live_requests(live_ai, monkeypatch):
    made = []
    monkeypatch.setattr(llm, "polish_paragraphs", lambda paragraphs, *a: made.append(1) or paragraphs)
    at = open_app()
    for _ in range(5):
        at.button(key="polish_lender").click().run()
    at.run()
    assert not at.exception and len(made) == 5 and "limit of 5 live AI requests is reached" in words(at)
    assert live_buttons(at) == {"agent_start"}


def test_deleting_the_family_case_does_not_reset_the_limits(live_ai):
    at = open_app()
    at.session_state["live_runs_used"], at.session_state["live_calls_used"] = 2, 5
    at.button(key="own_start").click().run().run()
    at.button(key="own_delete").click().run()
    assert not at.exception and not live_buttons(at)


# --- The deploy script ------------------------------------------------------------------------------

@pytest.fixture
def deploy(tmp_path):
    """Run the script as a dry run with a stand-in for gcloud."""
    fake = tmp_path / "gcloud"
    fake.write_text('#!/bin/sh\ncase "$1" in meta) echo app.py;; auth) echo someone;; billing) echo True;; *) exit 9;; esac\n')
    fake.chmod(0o755)

    def run(**names):
        env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path), "DRY_RUN": "1", **names}
        return subprocess.run(["bash", str(config.ROOT / "scripts" / "deploy_cloud_run.sh"), "my-project"], env=env, capture_output=True,
                              text=True, timeout=30)

    return run


def test_deploy_is_demo_only_by_default(deploy):
    done = deploy()
    assert done.returncode == 0, done.stderr
    for words_ in ("LIVE_AI_ENABLED=false", "GEMINI_DAILY_TOKEN_BUDGET=150000", "LIVE_AGENT_RUNS_PER_SESSION=2", "LIVE_CALLS_PER_SESSION=5",
                   "--max-instances 1", "--concurrency 80", "--session-affinity", "--clear-secrets", "DEMO_MODE=true"):
        assert words_ in done.stdout.replace("\\", ""), words_
    assert "--set-secrets" not in done.stdout


def test_deploy_with_live_ai_and_redis(deploy):
    done = deploy(LIVE_AI_ENABLED="true", GEMINI_SECRET="my-key", GEMINI_DAILY_TOKEN_BUDGET="90000",
                  UPSTASH_REDIS_REST_URL="https://example.upstash.io", REDIS_TOKEN_SECRET="my-redis")
    shown = done.stdout.replace("\\", "")
    assert done.returncode == 0, done.stderr
    assert "GEMINI_API_KEY=my-key:latest,UPSTASH_REDIS_REST_TOKEN=my-redis:latest" in shown and "--clear-secrets" not in shown
    assert "LIVE_AI_ENABLED=true,GEMINI_DAILY_TOKEN_BUDGET=90000" in shown and "UPSTASH_REDIS_REST_URL=https://example.upstash.io" in shown


@pytest.mark.parametrize("names, reason", [
    ({"LIVE_AI_ENABLED": "true"}, "needs GEMINI_SECRET"), ({"GEMINI_SECRET": "k"}, "live AI is off"), ({"LIVE_AI_ENABLED": "yes"}, "true or false"),
    ({"GEMINI_DAILY_TOKEN_BUDGET": "1,DEMO_MODE=false"}, "whole number"), ({"REDIS_TOKEN_SECRET": "r"}, "Redis needs both"),
    ({"UPSTASH_REDIS_REST_URL": "http://x.io", "REDIS_TOKEN_SECRET": "r"}, "Redis needs both")])
def test_deploy_refuses_settings_that_do_not_fit(deploy, names, reason):
    done = deploy(**names)
    assert done.returncode == 1 and reason in done.stderr and "Would enable" not in done.stdout

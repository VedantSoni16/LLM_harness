import pytest

from src.harness.llm import (
    FakeLLM,
    LLMConfig,
    ManagedClient,
    QuotaExhausted,
    RateLimiter,
    ToolCall,
    UsageLedger,
    Usage,
    assistant_message,
    fake_response,
    is_retryable,
    quota_day,
    to_gemini_schema,
    tool_message,
    user_message,
)


class FakeClock:
    """Time only moves when someone sleeps, so tests never really wait."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


# ---------------------------------------------------------------- rate limiter
def test_rpm_limiter_delays_the_call_that_would_exceed_the_limit():
    clock = FakeClock()
    rl = RateLimiter(rpm=2, tpm=0, clock=clock, sleep=clock.sleep)
    rl.acquire()
    rl.acquire()
    assert clock.slept == []  # two calls fit in the window
    rl.acquire()  # third must wait for the first to leave the 60 s window
    assert clock.now >= 1060.0
    assert len(clock.slept) == 1


def test_tpm_limiter_waits_when_expected_tokens_would_overflow_window():
    clock = FakeClock()
    rl = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)
    rl.acquire()
    rl.record_tokens(900)
    rl.acquire(expected_tokens=50)  # 950 <= 1000: no wait
    assert clock.slept == []
    rl.acquire(expected_tokens=200)  # 900 + 200 > 1000: wait until the 900 tokens expire
    assert clock.now >= 1060.0


def test_tpm_limiter_never_waits_forever_on_an_oversized_first_call():
    clock = FakeClock()
    rl = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)
    rl.acquire(expected_tokens=5000)  # nothing recorded yet, so nothing to wait for
    assert clock.slept == []


# ---------------------------------------------------------------- ledger
def test_ledger_raises_at_limit_and_persists_across_instances(tmp_path):
    path = tmp_path / "ledger.json"
    day = lambda: "2026-12-18"
    a = UsageLedger(path, rpd_limit=3, day_fn=day)
    assert [a.count_attempt() for _ in range(2)] == [1, 2]
    b = UsageLedger(path, rpd_limit=3, day_fn=day)  # new instance, same file (a restart)
    assert b.count_today() == 2
    assert b.count_attempt() == 3
    with pytest.raises(QuotaExhausted):
        b.count_attempt()
    assert UsageLedger(path, rpd_limit=3, day_fn=day).count_today() == 3  # failed attempt not counted


def test_ledger_resets_on_a_new_day_and_refuses_a_corrupt_file(tmp_path):
    path = tmp_path / "ledger.json"
    today = {"d": "2026-12-18"}
    ledger = UsageLedger(path, rpd_limit=1, day_fn=lambda: today["d"])
    ledger.count_attempt()
    with pytest.raises(QuotaExhausted):
        ledger.count_attempt()
    today["d"] = "2026-12-19"
    assert ledger.count_attempt() == 1
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        ledger.count_attempt()


def test_quota_day_is_a_date_string():
    assert len(quota_day()) == 10


# ---------------------------------------------------------------- ManagedClient
class HttpError(Exception):
    def __init__(self, code):
        super().__init__(f"http {code}")
        self.code = code


class ScriptedBackend:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_once(self, system, messages, tools):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_managed(tmp_path, outcomes, rpd=100, max_retries=4):
    clock = FakeClock()
    config = LLMConfig(model="m", rpm_limit=100, tpm_limit=0, rpd_limit=rpd, max_retries=max_retries)
    backend = ScriptedBackend(outcomes)
    client = ManagedClient(
        backend,
        config,
        limiter=RateLimiter(100, 0, clock=clock, sleep=clock.sleep),
        ledger=UsageLedger(tmp_path / "l.json", rpd_limit=rpd, day_fn=lambda: "d"),
        sleep=clock.sleep,
    )
    return client, backend, clock


def test_retries_429_then_succeeds_and_every_attempt_is_counted(tmp_path):
    client, backend, clock = make_managed(tmp_path, [HttpError(429), HttpError(503), fake_response("ok")])
    resp = client.generate("sys", [user_message("hi")], [])
    assert resp.text == "ok"
    assert backend.calls == 3
    assert client.ledger.count_today() == 3  # failures and retries use quota too
    assert clock.slept[:2] == [2.0, 4.0]  # exponential backoff


def test_non_retryable_error_is_raised_immediately(tmp_path):
    client, backend, _ = make_managed(tmp_path, [HttpError(400)])
    with pytest.raises(HttpError):
        client.generate("sys", [user_message("hi")], [])
    assert backend.calls == 1 and client.ledger.count_today() == 1


def test_gives_up_after_max_retries(tmp_path):
    client, backend, _ = make_managed(tmp_path, [HttpError(429)] * 3, max_retries=2)
    with pytest.raises(HttpError):
        client.generate("sys", [], [])
    assert backend.calls == 3  # first try + 2 retries


def test_quota_exhausted_stops_before_calling_the_backend(tmp_path):
    client, backend, _ = make_managed(tmp_path, [fake_response("a"), fake_response("b")], rpd=1)
    client.generate("sys", [], [])
    with pytest.raises(QuotaExhausted):
        client.generate("sys", [], [])
    assert backend.calls == 1


def test_provider_reported_tokens_feed_the_tpm_window(tmp_path):
    client, _, _ = make_managed(tmp_path, [fake_response("a", input_tokens=700, output_tokens=50, thinking_tokens=25)])
    client.generate("sys", [], [])
    assert client.limiter._tokens[-1][1] == 775
    assert client._last_input_tokens == 700


def test_is_retryable_classification():
    assert is_retryable(HttpError(429)) and is_retryable(HttpError(503)) and is_retryable(TimeoutError())
    assert not is_retryable(HttpError(400)) and not is_retryable(ValueError("x"))


# ---------------------------------------------------------------- thinking tokens and FakeLLM
def test_usage_total_includes_thinking_tokens():
    assert Usage(100, 20, 30).total == 150


def test_fake_llm_replays_in_order_records_calls_and_complains_when_exhausted():
    llm = FakeLLM([fake_response(tool_calls=[("list_active_strategies", {})]), fake_response("done")])
    r1 = llm.generate("sys", [user_message("go")], [{"name": "list_active_strategies"}])
    assert r1.tool_calls == [ToolCall("list_active_strategies", {}, "call_0")]
    r2 = llm.generate("sys", [user_message("go"), assistant_message(r1), tool_message("list_active_strategies", {"ok": True})], [])
    assert r2.text == "done"
    assert llm.calls[0]["tool_names"] == ["list_active_strategies"]
    assert len(llm.calls[1]["messages"]) == 3
    with pytest.raises(AssertionError):
        llm.generate("sys", [], [])


# ---------------------------------------------------------------- config and schema conversion
def test_config_from_env(monkeypatch):
    for k, v in {"GEMINI_MODEL": "m1", "LLM_TEMPERATURE": "0", "LLM_THINKING_BUDGET": "none", "LLM_RPM_LIMIT": "7"}.items():
        monkeypatch.setenv(k, v)
    cfg = LLMConfig.from_env()
    assert cfg.model == "m1" and cfg.thinking_budget is None and cfg.rpm_limit == 7
    monkeypatch.setenv("LLM_THINKING_BUDGET", "0")
    assert LLMConfig.from_env().thinking_budget == 0


def test_to_gemini_schema_handles_optional_enum_refs_and_drops_unsupported_keys():
    schema = {
        "title": "args",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "strategy_id": {"type": "string", "pattern": "^[A-Z_]+$", "description": "Strategy id", "title": "S"},
            "symbol": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "description": "Ticker"},
            "side": {"enum": ["BUY", "SELL"], "type": "string"},
            "limit": {"type": "integer", "default": 50, "minimum": 1},
            "kind": {"$ref": "#/$defs/Kind"},
        },
        "required": ["strategy_id"],
        "$defs": {"Kind": {"type": "string", "enum": ["a", "b"], "title": "Kind"}},
    }
    out = to_gemini_schema(schema)
    props = out["properties"]
    assert "title" not in out and "additionalProperties" not in out and "$defs" not in out
    assert props["strategy_id"] == {"type": "string", "description": "Strategy id"}
    assert props["symbol"] == {"type": "string", "nullable": True, "description": "Ticker"}
    assert props["side"]["enum"] == ["BUY", "SELL"]
    assert props["limit"] == {"type": "integer"}
    assert props["kind"] == {"type": "string", "enum": ["a", "b"]}
    assert out["required"] == ["strategy_id"]
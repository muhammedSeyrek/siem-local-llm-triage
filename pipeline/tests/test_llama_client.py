"""Tests for the llama.cpp client, driven through a fake transport."""

import pytest

from soctriage.inference.llama_client import (
    Completion,
    ContextOverflow,
    LlamaClient,
    ServerError,
)

BODY = {
    "content": '{"classification": "attack"}',
    "stop_type": "eos",
    "model": "llama-3.1-8b-instruct",
    "tokens_evaluated": 900,
    "tokens_cached": 850,
    "truncated": False,
    "timings": {
        "cache_n": 850, "prompt_n": 900, "prompt_ms": 400.0,
        "predicted_n": 120, "predicted_ms": 2000.0, "predicted_per_second": 60.0,
    },
}


class Fake:
    """Records calls and replays scripted answers."""

    def __init__(self, posts=None, gets=None):
        self.posts = list(posts or [BODY])
        self.gets = dict(gets or {})
        self.seen: list[tuple[str, dict]] = []

    def post_json(self, path, payload, timeout):
        self.seen.append((path, payload))
        item = self.posts.pop(0) if len(self.posts) > 1 else self.posts[0]
        if isinstance(item, Exception):
            raise item
        return item

    def get_json(self, path, timeout):
        item = self.gets.get(path, {})
        if isinstance(item, Exception):
            raise item
        return item


def client(fake, **kw):
    kw.setdefault("sleep", lambda _s: None)
    return LlamaClient(fake, **kw)


def test_posts_to_completion_with_the_grammar():
    f = Fake()
    client(f).complete("hello", grammar="root ::= \"x\"", seed=7)
    path, payload = f.seen[0]
    assert path == "/completion"
    assert payload["grammar"] == 'root ::= "x"'
    assert payload["seed"] == 7
    assert payload["stream"] is False


def test_grammar_is_omitted_when_not_given():
    f = Fake()
    client(f).complete("hello")
    assert "grammar" not in f.seen[0][1]


def test_defaults_are_deterministic():
    f = Fake()
    client(f).complete("hello")
    payload = f.seen[0][1]
    assert payload["temperature"] == 0.0
    assert payload["seed"] == 0


def test_parses_server_timings():
    out = client(Fake()).complete("hello")
    assert isinstance(out, Completion)
    assert out.prompt_tokens == 900
    assert out.prompt_ms == 400.0
    assert out.predicted_tokens == 120
    assert out.predicted_ms == 2000.0
    assert out.cached_tokens == 850
    assert out.stop_type == "eos"
    assert out.model == "llama-3.1-8b-instruct"


def test_tokens_per_second():
    assert client(Fake()).complete("x").tokens_per_second == pytest.approx(60.0)


def test_wall_clock_is_measured_independently():
    ticks = iter([10.0, 11.5])
    out = LlamaClient(Fake(), sleep=lambda _s: None, clock=lambda: next(ticks)).complete("x")
    assert out.latency_ms == pytest.approx(1500.0)


def test_queue_time_is_wall_clock_minus_server_accounting():
    ticks = iter([0.0, 3.0])  # 3000 ms wall, server accounts for 2400
    out = LlamaClient(Fake(), sleep=lambda _s: None, clock=lambda: next(ticks)).complete("x")
    assert out.queue_ms == pytest.approx(600.0)


def test_queue_time_never_goes_negative():
    ticks = iter([0.0, 1.0])  # 1000 ms wall, server claims 2400
    out = LlamaClient(Fake(), sleep=lambda _s: None, clock=lambda: next(ticks)).complete("x")
    assert out.queue_ms == 0.0


def test_truncation_raises_rather_than_returning_a_result():
    body = dict(BODY, truncated=True)
    with pytest.raises(ContextOverflow, match="context window"):
        client(Fake([body])).complete("x")


def test_retries_then_succeeds():
    f = Fake([ServerError("connection reset"), BODY])
    out = client(f, max_attempts=3).complete("x")
    assert out.attempts == 2
    assert len(f.seen) == 2


def test_gives_up_after_max_attempts():
    f = Fake([ServerError("down")])
    with pytest.raises(ServerError, match="after 2 attempts"):
        client(f, max_attempts=2).complete("x")
    assert len(f.seen) == 2


def test_backoff_grows():
    waits = []
    f = Fake([ServerError("down")])
    c = LlamaClient(f, max_attempts=3, backoff=2.0, sleep=waits.append)
    with pytest.raises(ServerError):
        c.complete("x")
    assert waits == [2.0, 4.0]


def test_health_true_and_false():
    assert client(Fake(gets={"/health": {"status": "ok"}})).health() is True
    assert client(Fake(gets={"/health": {"status": "loading"}})).health() is False
    assert client(Fake(gets={"/health": ServerError("refused")})).health() is False


def test_describe_pulls_the_manifest_fields():
    props = {
        "model_path": "/models/llama-3.1-8b-instruct-Q4_K_M.gguf",
        "build_info": "b12970",
        "total_slots": 1,
        "default_generation_settings": {"n_ctx": 8192},
    }
    info = client(Fake(gets={"/props": props})).describe()
    assert info == {
        "model_path": "/models/llama-3.1-8b-instruct-Q4_K_M.gguf",
        "build_info": "b12970",
        "n_ctx": 8192,
        "total_slots": 1,
    }


def test_missing_timings_do_not_crash():
    out = client(Fake([{"content": "{}", "tokens_evaluated": 5}])).complete("x")
    assert out.prompt_tokens == 5
    assert out.predicted_tokens == 0
    assert out.tokens_per_second == 0.0

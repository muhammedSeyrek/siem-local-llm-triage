"""Client for the llama.cpp HTTP server.

The server is started separately and stays up for the whole run; the harness
never loads or unloads a model. That is why the measurement path targets
llama.cpp directly rather than Ollama, which manages model residency on its own
and would fold load and eviction time into the per-alert latency.

Every request carries the GBNF grammar, so a response that does not match the
triage schema cannot be generated.

Timings come from two places and both are recorded. The server reports prefill
and decode separately, which is what the prompt-length analysis needs; the client
measures wall clock, which is what an operator would experience and what the
deployment comparison in stage C is scored on. They differ by queueing and
transport, and that difference is itself worth seeing.

HTTP access goes through an injected transport so that the retry logic, the
error paths and the timing bookkeeping are testable without a server.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "Transport",
    "HttpxTransport",
    "LlamaClient",
    "Completion",
    "ServerError",
    "ContextOverflow",
]


class ServerError(RuntimeError):
    """The server could not be reached, or answered with an error."""


class ContextOverflow(ServerError):
    """The prompt did not fit the context window.

    Raised rather than recorded as a result: a truncated prompt means the model
    never saw part of the alert, so the answer is not a measurement of the
    configuration under test.
    """


class Transport(Protocol):
    def post_json(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]: ...
    def get_json(self, path: str, timeout: float) -> dict[str, Any]: ...


class HttpxTransport:
    """Default transport. Imports httpx lazily so the module stays importable
    on hosts that only run the corpus and analysis stages."""

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        import httpx

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers)

    def post_json(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        import httpx

        try:
            r = self._client.post(path, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ServerError(f"POST {path}: {exc}") from exc
        if r.status_code != 200:
            raise ServerError(f"POST {path}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def get_json(self, path: str, timeout: float) -> dict[str, Any]:
        import httpx

        try:
            r = self._client.get(path, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ServerError(f"GET {path}: {exc}") from exc
        if r.status_code != 200:
            raise ServerError(f"GET {path}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def close(self) -> None:
        self._client.close()


@dataclass(frozen=True, slots=True)
class Completion:
    """One generation, with everything the manifest and the metrics need."""

    content: str
    # Client-side wall clock, milliseconds. What an operator experiences.
    latency_ms: float
    # Server-side split. prompt_* is prefill, predicted_* is decode.
    prompt_tokens: int
    prompt_ms: float
    predicted_tokens: int
    predicted_ms: float
    cached_tokens: int
    stop_type: str
    model: str
    attempts: int = 1
    raw_timings: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        return (self.predicted_tokens / self.predicted_ms * 1000.0) if self.predicted_ms else 0.0

    @property
    def queue_ms(self) -> float:
        """Wall clock minus the server's own accounting: queueing and transport."""
        return max(0.0, self.latency_ms - self.prompt_ms - self.predicted_ms)


class LlamaClient:
    def __init__(
        self,
        transport: Transport,
        *,
        timeout: float = 300.0,
        max_attempts: int = 3,
        backoff: float = 1.0,
        sleep=time.sleep,
        clock=time.perf_counter,
    ) -> None:
        self._t = transport
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff = backoff
        self._sleep = sleep
        self._clock = clock

    # --- introspection ---------------------------------------------------------

    def health(self) -> bool:
        try:
            return self._t.get_json("/health", 10.0).get("status") == "ok"
        except ServerError:
            return False

    def props(self) -> dict[str, Any]:
        """Build info, model path and context size, recorded in the manifest."""
        return self._t.get_json("/props", 30.0)

    def describe(self) -> dict[str, Any]:
        p = self.props()
        gen = p.get("default_generation_settings") or {}
        return {
            "model_path": p.get("model_path"),
            "build_info": p.get("build_info"),
            "n_ctx": gen.get("n_ctx"),
            "total_slots": p.get("total_slots"),
        }

    # --- generation ------------------------------------------------------------

    def complete(
        self,
        prompt: str,
        *,
        grammar: str | None = None,
        seed: int = 0,
        temperature: float = 0.0,
        n_predict: int = 512,
        stop: list[str] | None = None,
        cache_prompt: bool = True,
    ) -> Completion:
        """One grammar-constrained generation.

        `cache_prompt` is left on: the system prompt and the retrieved technique
        block are identical across alerts in a configuration, so reusing the
        prefill is a large saving. It does not change the output, and the
        per-request cached token count is recorded so the prefill figures can be
        read with the cache in mind.
        """
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "seed": seed,
            "cache_prompt": cache_prompt,
            "stream": False,
            "stop": stop or [],
        }
        if grammar:
            payload["grammar"] = grammar

        last: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            started = self._clock()
            try:
                body = self._t.post_json("/completion", payload, self.timeout)
            except ServerError as exc:
                last = exc
                if attempt < self.max_attempts:
                    self._sleep(self.backoff * attempt)
                    continue
                raise ServerError(
                    f"/completion failed after {self.max_attempts} attempts: {exc}"
                ) from exc
            latency_ms = (self._clock() - started) * 1000.0

            if body.get("truncated"):
                raise ContextOverflow(
                    "the prompt did not fit the context window; the model saw only part "
                    "of the alert, so this is not a valid measurement. Reduce k or raise "
                    "the server's context size."
                )

            timings = body.get("timings") or {}
            return Completion(
                content=body.get("content", ""),
                latency_ms=latency_ms,
                prompt_tokens=int(timings.get("prompt_n") or body.get("tokens_evaluated") or 0),
                prompt_ms=float(timings.get("prompt_ms") or 0.0),
                predicted_tokens=int(timings.get("predicted_n") or 0),
                predicted_ms=float(timings.get("predicted_ms") or 0.0),
                cached_tokens=int(timings.get("cache_n") or body.get("tokens_cached") or 0),
                stop_type=str(body.get("stop_type") or ""),
                model=str(body.get("model") or ""),
                attempts=attempt,
                raw_timings=dict(timings),
            )
        raise ServerError(str(last))



# A ladder of grammars, each adding one GBNF construct to the one before. Posting
# them in order shows exactly which construct a given llama.cpp build rejects,
# instead of leaving "failed to parse grammar" to be guessed at.
GBNF_LADDER: list[tuple[str, str]] = [
    ("literal", r'root ::= "ok"'),
    ("alternation", r'root ::= "a" | "b"'),
    ("char class", r"root ::= [0-9]"),
    ("plus repetition", r"root ::= [0-9]+"),
    ("star repetition", r'root ::= "x" [0-9]*'),
    ("optional", r'root ::= "a" "b"?'),
    ("grouping", r'root ::= ("a" "b")? "c"'),
    ("rule reference", "root ::= digit digit\ndigit ::= [0-9]"),
    ("escaped quote", r'root ::= "\"hello\""'),
    ("newline escape", 'root ::= "a" nl "b"\nnl ::= "\\n"'),
    ("negated class", r'root ::= [^"\\]+'),
    ("hex escape in class", r'root ::= [^"\\\x7F\x00-\x1F]+'),
    ("bounded repetition", r"root ::= [0-9]{1,3}"),
]


def _bisect(base_url: str) -> int:
    """Report which GBNF constructs this server accepts."""
    try:
        from .grammar import TRIAGE_GBNF
    except ImportError:
        import pathlib
        import sys

        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
        from soctriage.inference.grammar import TRIAGE_GBNF

    client = LlamaClient(HttpxTransport(base_url), max_attempts=1, timeout=60.0)
    if not client.health():
        print(f"server at {base_url} is not healthy")
        return 1

    failed = []
    for label, grammar in [*GBNF_LADDER, ("full triage grammar", TRIAGE_GBNF)]:
        try:
            client.complete("Say ok.", grammar=grammar, n_predict=8)
            print(f"  ok      {label}")
        except ServerError as exc:
            detail = str(exc)
            marker = "parse grammar" in detail
            print(f"  FAILED  {label}" + ("  (grammar rejected)" if marker else f"  {detail[:120]}"))
            failed.append(label)

    if failed:
        print("")
        print("rejected: " + ", ".join(failed))
        return 1
    print("")
    print("every construct is accepted")
    return 0


def _probe(base_url: str) -> int:
    """Check a running server end to end: health, props, and one constrained
    generation. Run this before a sweep; it is far cheaper than discovering at
    hour three that the grammar was never applied."""
    try:
        from .grammar import TRIAGE_GBNF, parse_response
    except ImportError:
        # Run as a script rather than as a module: put the package root on the
        # path so the probe works from a plain `python path/to/llama_client.py`.
        import pathlib
        import sys

        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
        from soctriage.inference.grammar import TRIAGE_GBNF, parse_response

    client = LlamaClient(HttpxTransport(base_url))
    if not client.health():
        print(f"server at {base_url} is not healthy")
        return 1
    info = client.describe()
    print(json.dumps(info, indent=2))

    out = client.complete(
        "An SSH login failed four times in ten seconds from 10.0.0.9.\n"
        "Classify this alert as JSON.\n",
        grammar=TRIAGE_GBNF,
        seed=0,
    )
    print(f"\nlatency {out.latency_ms:.0f} ms  "
          f"(prefill {out.prompt_ms:.0f} ms over {out.prompt_tokens} tokens, "
          f"decode {out.predicted_ms:.0f} ms over {out.predicted_tokens} tokens, "
          f"{out.tokens_per_second:.1f} tok/s, queue {out.queue_ms:.0f} ms)")
    print(f"cached prompt tokens: {out.cached_tokens}   stop: {out.stop_type}")
    print(f"\n{out.content}")
    parsed = parse_response(out.content)
    print(f"\nparsed: {parsed.classification} "
          f"(confidence {parsed.confidence}, severity {parsed.severity}, "
          f"techniques {list(parsed.techniques)})")
    print("\ngrammar is being applied and the response validates")
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Probe a running llama.cpp server.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--bisect", action="store_true",
                    help="Report which GBNF constructs this build accepts.")
    args = ap.parse_args()
    raise SystemExit(_bisect(args.url) if args.bisect else _probe(args.url))

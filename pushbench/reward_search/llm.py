"""LLM client for reward generation, with full logging and cost accounting.

Every request is logged (prompt hash, model actually served, stop reason,
token usage incl. cache reads/writes, cost, latency, request id). The long,
fixed system prompt (environment spec + source + interface) is marked for
prompt caching, so later candidates and rounds read it from cache.

Defaults: ``claude-opus-5-5`` with adaptive thinking at ``high`` effort,
streamed. Server-side refusal fallback is enabled (``fallbacks="default"``);
the log records which model served each response.

``StubLLM`` returns fixed template candidates for offline tests and dry runs.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

# USD per million tokens (Anthropic first-party list prices, cached 2026-11-03).
# Cache writes (5-minute TTL) bill at 1.25x input.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
    "claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_read": 0.20},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
}


@dataclass
class LLMResponse:
    text: str
    model: str
    stop_reason: str | None
    usage: dict
    cost_usd: float
    seconds: float
    request_id: str | None = None
    meta: dict = field(default_factory=dict)


def cost_of(model: str, usage: dict) -> float:
    p = PRICES.get(model)
    if p is None:
        return float("nan")
    return (usage.get("input_tokens", 0) * p["input"]
            + usage.get("cache_creation_input_tokens", 0) * p["input"] * 1.25
            + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
            + usage.get("output_tokens", 0) * p["output"]) / 1e6


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if not blocks:
        return None
    for b in reversed(blocks):  # prefer the last block that defines the entry point
        if "def compute_reward" in b:
            return b.strip() + "\n"
    return blocks[-1].strip() + "\n"


class AnthropicLLM:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", max_tokens: int = 32000,
                 log_path: Path | None = None, fallbacks: bool = True):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self.log_path = Path(log_path) if log_path else None

    def complete(self, system: str, user: str, tag: str = "") -> LLMResponse:
        t0 = time.perf_counter()
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if self.fallbacks:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        with self.client.beta.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        usage = {k: int(getattr(u, k, 0) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        served = msg.model
        meta = {}
        if msg.stop_reason == "refusal" and getattr(msg, "stop_details", None):
            meta["refusal_category"] = getattr(msg.stop_details, "category", None)
        resp = LLMResponse(text, served, msg.stop_reason, usage, cost_of(served, usage),
                           time.perf_counter() - t0, getattr(msg, "_request_id", None), meta)
        self._log(system, user, resp, tag)
        return resp

    def sample(self, system: str, user: str, n: int, tag: str = "") -> list[LLMResponse]:
        """n independent samples. The first call writes the cache; the rest run in parallel and read it."""
        first = self.complete(system, user, tag=f"{tag}#0")
        if n == 1:
            return [first]
        with ThreadPoolExecutor(max_workers=min(4, n - 1)) as ex:
            rest = list(ex.map(lambda i: self.complete(system, user, tag=f"{tag}#{i}"), range(1, n)))
        return [first] + rest

    def _log(self, system, user, resp: LLMResponse, tag):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), tag=tag, requested_model=self.model,
                   effort=self.effort, system_sha=hashlib.sha256(system.encode()).hexdigest()[:16],
                   user_sha=hashlib.sha256(user.encode()).hexdigest()[:16], **asdict(resp))
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


class StubLLM(AnthropicLLM):
    """Offline stand-in: cycles through fixed candidate sources (for tests / dry runs)."""

    def __init__(self, candidates: list[str], log_path: Path | None = None):
        self.candidates = candidates
        self.i = 0
        self.model = "stub"
        self.effort = "n/a"
        self.log_path = Path(log_path) if log_path else None

    def complete(self, system, user, tag=""):
        src = self.candidates[self.i % len(self.candidates)]
        self.i += 1
        resp = LLMResponse(f"Stub candidate.\n```python\n{src}```\n", "stub", "end_turn",
                           {"input_tokens": len(system + user) // 4, "output_tokens": len(src) // 4,
                            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}, 0.0, 0.0)
        self._log(system, user, resp, tag)
        return resp

    def sample(self, system, user, n, tag=""):
        return [self.complete(system, user, f"{tag}#{i}") for i in range(n)]

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Generator, Optional

from groq import Groq

from app.config import config

# ---------------------------------------------------------------------------
# Groq token pricing (USD per 1K tokens) — approximate public rates
# ---------------------------------------------------------------------------
_PRICING: Dict[str, Dict[str, float]] = {
    "llama-3.1-8b-instant":                         {"prompt": 0.00005,  "completion": 0.00008},
    "meta-llama/llama-4-scout-17b-16e-instruct":    {"prompt": 0.00011,  "completion": 0.00034},
    "llama-3.3-70b-versatile":                      {"prompt": 0.00059,  "completion": 0.00079},
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = _PRICING.get(model, {"prompt": 0.0, "completion": 0.0})
    return (
        prompt_tokens / 1000 * pricing["prompt"]
        + completion_tokens / 1000 * pricing["completion"]
    )


# ---------------------------------------------------------------------------
# In-memory stats store
# ---------------------------------------------------------------------------

@dataclass
class _TierStats:
    count: int = 0
    total_cost_usd: float = 0.0


class StatsStore:
    def __init__(self) -> None:
        self._tiers: Dict[int, _TierStats] = {1: _TierStats(), 2: _TierStats(), 3: _TierStats()}

    def record(self, tier: int, cost: float) -> None:
        self._tiers[tier].count += 1
        self._tiers[tier].total_cost_usd += cost

    def snapshot(self) -> Dict:
        total = sum(t.count for t in self._tiers.values())
        by_tier = {
            str(k): {"count": v.count, "total_cost_usd": round(v.total_cost_usd, 6)}
            for k, v in self._tiers.items()
        }
        actual_cost = sum(v.total_cost_usd for v in self._tiers.values())
        tier3_model = config.tiers[3].model
        avg_t3_cost = _estimate_cost(tier3_model, 300, 500)
        hypothetical_t3_cost = avg_t3_cost * total
        savings = max(0.0, hypothetical_t3_cost - actual_cost)
        savings_pct = (savings / hypothetical_t3_cost * 100) if hypothetical_t3_cost > 0 else 0.0

        return {
            "total_requests": total,
            "by_tier": by_tier,
            "estimated_savings_usd": round(savings, 4),
            "savings_vs_always_tier3_pct": round(savings_pct, 1),
        }

    def reset(self) -> None:
        for t in self._tiers.values():
            t.count = 0
            t.total_cost_usd = 0.0


stats_store = StatsStore()


# ---------------------------------------------------------------------------
# Dispatch result
# ---------------------------------------------------------------------------

@dataclass
class DispatchResult:
    response: str
    model_used: str
    tier: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: int
    fallback_used: bool = False


# ---------------------------------------------------------------------------
# Core dispatch (non-streaming)
# ---------------------------------------------------------------------------

def dispatch(
    query: str,
    tier: int,
    client: Optional[Groq] = None,
    *,
    _retries: int = 0,
    _fallback_used: bool = False,
) -> DispatchResult:
    if client is None:
        client = Groq(api_key=config.groq_api_key)

    model = config.tiers[tier].model
    start = time.perf_counter()

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}],
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        prompt_tokens = completion.usage.prompt_tokens if completion.usage else 0
        completion_tokens = completion.usage.completion_tokens if completion.usage else 0
        cost = _estimate_cost(model, prompt_tokens, completion_tokens)
        response_text = completion.choices[0].message.content or ""

        stats_store.record(tier, cost)

        return DispatchResult(
            response=response_text,
            model_used=model,
            tier=tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=round(cost, 6),
            latency_ms=latency_ms,
            fallback_used=_fallback_used,
        )

    except Exception as exc:
        max_retries = config.fallback.max_retries
        next_tier = tier + 1

        if _retries < max_retries and next_tier in config.tiers:
            return dispatch(
                query, next_tier, client,
                _retries=_retries + 1,
                _fallback_used=True,
            )
        raise RuntimeError(
            f"All fallback attempts exhausted after {_retries} retries. Last error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Streaming variant
# ---------------------------------------------------------------------------

def dispatch_stream(
    query: str,
    tier: int,
    client: Optional[Groq] = None,
) -> Generator[str, None, None]:
    if client is None:
        client = Groq(api_key=config.groq_api_key)

    model = config.tiers[tier].model
    full_response = ""

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                full_response += delta
                yield delta
    except Exception:
        next_tier = min(tier + 1, 3)
        if next_tier != tier:
            result = dispatch(query, next_tier, client, _fallback_used=True)
            full_response = result.response
            yield result.response
        else:
            raise
    finally:
        # Streaming doesn't return token counts — record tier hit with cost=0
        stats_store.record(tier, 0.0)


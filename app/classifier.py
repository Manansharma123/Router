"""
classifier.py — Two-stage hybrid classifier (Groq backend).

Stage 1: Fast keyword/regex heuristics (~0ms, no LLM call).
Stage 2: Groq LLM classification with confidence gating (ambiguous queries only).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from groq import Groq

from app.config import config

# ---------------------------------------------------------------------------
# Heuristic patterns (Stage 1)
# ---------------------------------------------------------------------------

_TIER1_PATTERNS = [
    r"^(what|who|when|where|which|how many|how much)\s+(is|are|was|were|did|do|does|the)\b",
    r"^(define|definition of|meaning of|spell|translate)\b",
    r"^(yes or no|true or false)\b",
    r"^(capital of|population of|distance from|height of)\b",
]

_TIER3_PATTERNS = [
    r"\b(build|implement|create|develop|architect|design|deploy|write|code|program|engineer)\b",
    r"\b(algorithm|data structure|system design|microservice|api|rest|graphql|database schema)\b",
    r"\b(debug|fix the bug|optimize|refactor|test suite|unit test|integration test)\b",
    r"\b(machine learning|neural network|train a model|fine.?tune)\b",
]

_TIER2_PATTERNS = [
    r"\b(and|also|additionally|furthermore|as well as)\b",
    r"(step.?by.?step|explain|compare|difference between|pros and cons|should i)",
    r"\b(plan|strategy|recommend|suggest|advice|help me|guide me)\b",
    r"\b(analyse|analyze|summarize|summarise|review|evaluate)\b",
]

_TIER1_RE = [re.compile(p, re.IGNORECASE) for p in _TIER1_PATTERNS]
_TIER3_RE = [re.compile(p, re.IGNORECASE) for p in _TIER3_PATTERNS]
_TIER2_RE = [re.compile(p, re.IGNORECASE) for p in _TIER2_PATTERNS]


@dataclass
class ClassificationResult:
    tier: int
    confidence: float
    reason: str
    used_llm: bool
    confidence_bumped: bool


def _heuristic_classify(query: str) -> Optional[int]:
    for pattern in _TIER3_RE:
        if pattern.search(query):
            return 3

    words = query.split()
    if len(words) <= 10:
        for pattern in _TIER1_RE:
            if pattern.match(query.strip()):
                return 1

    for pattern in _TIER2_RE:
        if pattern.search(query):
            return 2

    return None


def _llm_classify(query: str, client: Groq) -> tuple[int, float, str]:
    system_prompt = (
        "You are a query complexity classifier for an LLM routing system. "
        "Classify the user's query into one of three tiers:\n"
        "  Tier 1 (fast): Simple factual lookups, single-hop questions, definitions.\n"
        "  Tier 2 (balanced): Multi-step reasoning, comparisons, planning, personalisation.\n"
        "  Tier 3 (advanced): Code generation, system architecture, deep technical reasoning.\n\n"
        "Respond ONLY with a valid JSON object on a single line:\n"
        '{"tier": <1|2|3>, "confidence": <0.0-1.0>, "reason": "<short explanation>"}'
    )

    response = client.chat.completions.create(
        model=config.classifier.classifier_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        temperature=0,
        max_tokens=80,
    )

    import json as _json
    content = response.choices[0].message.content.strip()
    data = _json.loads(content)
    return int(data["tier"]), float(data["confidence"]), str(data["reason"])


def classify(query: str, client: Optional[Groq] = None) -> ClassificationResult:
    """Classify a query using two-stage hybrid classification."""
    # Stage 1 — heuristics
    heuristic_tier = _heuristic_classify(query)
    if heuristic_tier is not None:
        return ClassificationResult(
            tier=heuristic_tier,
            confidence=1.0,
            reason="heuristic match",
            used_llm=False,
            confidence_bumped=False,
        )

    # Stage 2 — LLM
    if client is None:
        client = Groq(api_key=config.groq_api_key)

    tier, confidence, reason = _llm_classify(query, client)

    bumped = False
    if confidence < config.classifier.confidence_threshold:
        tier = min(tier + 1, 3)
        bumped = True

    return ClassificationResult(
        tier=tier,
        confidence=confidence,
        reason=reason,
        used_llm=True,
        confidence_bumped=bumped,
    )

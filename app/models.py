from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., description="The natural-language query from the user.")
    session_id: Optional[str] = Field(None, description="Optional session identifier.")


class Metadata(BaseModel):
    tier: int
    tier_label: str
    model_used: str
    confidence: float
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    confidence_bumped: bool = False
    fallback_used: bool = False


class ChatResponse(BaseModel):
    response: str
    metadata: Metadata


class TierStats(BaseModel):
    count: int
    total_cost_usd: float


class StatsResponse(BaseModel):
    total_requests: int
    by_tier: dict[str, TierStats]
    estimated_savings_usd: float
    savings_vs_always_tier3_pct: float


class HealthResponse(BaseModel):
    status: str
    tiers_available: list[int]

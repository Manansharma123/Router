from __future__ import annotations

import time
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from groq import Groq

from app.classifier import classify
from app.config import config
from app.logger import log_request
from app.memory import retrieve_context, save_turn
from app.models import ChatRequest, ChatResponse, HealthResponse, Metadata, StatsResponse, TierStats
from app.router import dispatch, dispatch_stream, stats_store

app = FastAPI(
    title="Intelligent LLM Router",
    description=(
        "A cost-optimized API that automatically routes user queries to the right LLM "
        "based on task complexity — balancing response quality against inference cost."
    ),
    version="1.0.0",
)

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=config.groq_api_key)
    return _client


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    stream: bool = Query(False, description="Stream the response back chunk by chunk"),
):
    client = _get_client()

    # --- Build memory-enriched query if session_id is present ---
    enriched_query = request.query
    if request.session_id and config.mem0_api_key:
        context = retrieve_context(request.session_id, request.query)
        if context:
            enriched_query = f"{context}\n\nUser: {request.query}"

    try:
        classification = classify(enriched_query, client)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Classifier error: {exc}") from exc

    if stream:
        async def _generate() -> AsyncGenerator[str, None]:
            for chunk in dispatch_stream(enriched_query, classification.tier, client):
                yield chunk
        return StreamingResponse(_generate(), media_type="text/plain")

    try:
        result = dispatch(enriched_query, classification.tier, client)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # --- Save this turn to Mem0 ---
    if request.session_id and config.mem0_api_key:
        save_turn(request.session_id, request.query, result.response)

    log_request(
        query=request.query,
        tier=result.tier,
        confidence=classification.confidence,
        confidence_bumped=classification.confidence_bumped,
        model_used=result.model_used,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        fallback_used=result.fallback_used,
    )

    tier_label = config.tiers[result.tier].label

    return ChatResponse(
        response=result.response,
        metadata=Metadata(
            tier=result.tier,
            tier_label=tier_label,
            model_used=result.model_used,
            confidence=classification.confidence,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
            confidence_bumped=classification.confidence_bumped,
            fallback_used=result.fallback_used,
        ),
    )


@app.get("/stats", response_model=StatsResponse)
async def stats():
    snapshot = stats_store.snapshot()
    by_tier = {
        k: TierStats(count=v["count"], total_cost_usd=v["total_cost_usd"])
        for k, v in snapshot["by_tier"].items()
    }
    return StatsResponse(
        total_requests=snapshot["total_requests"],
        by_tier=by_tier,
        estimated_savings_usd=snapshot["estimated_savings_usd"],
        savings_vs_always_tier3_pct=snapshot["savings_vs_always_tier3_pct"],
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        tiers_available=sorted(config.tiers.keys()),
    )

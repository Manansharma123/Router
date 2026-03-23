from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.router import StatsStore, _estimate_cost, dispatch, stats_store

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_completion(content: str, prompt_tokens: int = 50, completion_tokens: int = 100) -> MagicMock:
    """Build a minimal mock OpenAI ChatCompletion response."""
    mock = MagicMock()
    mock.choices[0].message.content = content
    mock.usage.prompt_tokens = prompt_tokens
    mock.usage.completion_tokens = completion_tokens
    return mock


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

class TestCostEstimation:
    def test_gpt4o_mini_cost(self):
        cost = _estimate_cost("gpt-4o-mini", prompt_tokens=1000, completion_tokens=1000)
        expected = 0.00015 + 0.00060
        assert abs(cost - expected) < 1e-8

    def test_gpt4o_cost(self):
        cost = _estimate_cost("gpt-4o", prompt_tokens=1000, completion_tokens=1000)
        expected = 0.005 + 0.015
        assert abs(cost - expected) < 1e-8

    def test_unknown_model_zero_cost(self):
        cost = _estimate_cost("unknown-model", prompt_tokens=1000, completion_tokens=1000)
        assert cost == 0.0


# ---------------------------------------------------------------------------
# Routing — model selection per tier
# ---------------------------------------------------------------------------

class TestModelSelection:
    def test_tier1_uses_gpt4o_mini(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion("Hello!")
        result = dispatch("What is 2+2?", tier=1, client=mock_client)
        assert result.model_used == "gpt-4o-mini"
        assert result.tier == 1

    def test_tier2_uses_gpt4o(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion("Here is a plan...")
        result = dispatch("Plan a 5-day trip to Paris", tier=2, client=mock_client)
        assert result.model_used == "gpt-4o"
        assert result.tier == 2

    def test_tier3_uses_o3_mini(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion("Here is the code...")
        result = dispatch("Build a REST API", tier=3, client=mock_client)
        assert result.model_used == "o3-mini"
        assert result.tier == 3


# ---------------------------------------------------------------------------
# Fallback logic
# ---------------------------------------------------------------------------

class TestFallbackLogic:
    def test_fallback_on_api_error(self):
        """When Tier 1 fails, should automatically retry with Tier 2."""
        mock_client = MagicMock()
        # First call (tier 1) raises; second call (tier 2) succeeds
        mock_client.chat.completions.create.side_effect = [
            Exception("API error"),
            _make_completion("Fallback response"),
        ]
        result = dispatch("What is 2+2?", tier=1, client=mock_client)
        assert result.fallback_used is True
        assert result.tier == 2
        assert result.model_used == "gpt-4o"

    def test_fallback_max_retries_exhausted(self):
        """After max retries are exhausted, should raise RuntimeError."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        with pytest.raises(RuntimeError, match="All fallback attempts exhausted"):
            dispatch("What is 2+2?", tier=1, client=mock_client)

    def test_no_fallback_on_success(self):
        """Successful first call should have fallback_used=False."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion("OK")
        result = dispatch("Hello", tier=1, client=mock_client)
        assert result.fallback_used is False


# ---------------------------------------------------------------------------
# Stats store
# ---------------------------------------------------------------------------

class TestStatsStore:
    def test_initial_counts_zero(self):
        store = StatsStore()
        snap = store.snapshot()
        assert snap["total_requests"] == 0
        assert snap["by_tier"]["1"]["count"] == 0

    def test_record_increments_count(self):
        store = StatsStore()
        store.record(tier=1, cost=0.001)
        store.record(tier=1, cost=0.002)
        store.record(tier=2, cost=0.05)
        snap = store.snapshot()
        assert snap["total_requests"] == 3
        assert snap["by_tier"]["1"]["count"] == 2
        assert snap["by_tier"]["2"]["count"] == 1

    def test_cost_accumulates(self):
        store = StatsStore()
        store.record(tier=1, cost=0.001)
        store.record(tier=1, cost=0.002)
        snap = store.snapshot()
        assert abs(snap["by_tier"]["1"]["total_cost_usd"] - 0.003) < 1e-9

    def test_reset_clears_all(self):
        store = StatsStore()
        store.record(tier=1, cost=9.99)
        store.reset()
        snap = store.snapshot()
        assert snap["total_requests"] == 0


# ---------------------------------------------------------------------------
# /stats endpoint
# ---------------------------------------------------------------------------

class TestStatsEndpoint:
    def test_stats_returns_correct_structure(self):
        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_requests" in data
        assert "by_tier" in data
        assert "estimated_savings_usd" in data
        assert "savings_vs_always_tier3_pct" in data
        # All three tiers should be present
        assert "1" in data["by_tier"]
        assert "2" in data["by_tier"]
        assert "3" in data["by_tier"]


# ---------------------------------------------------------------------------
# /health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert sorted(data["tiers_available"]) == [1, 2, 3]

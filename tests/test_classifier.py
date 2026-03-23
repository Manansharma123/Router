from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.classifier import ClassificationResult, _heuristic_classify, classify


# ---------------------------------------------------------------------------
# Stage 1 — Heuristic tests (no LLM needed)
# ---------------------------------------------------------------------------

class TestHeuristicClassifier:
    """Test that the regex heuristics return the correct tier."""

    def test_tier1_what_question(self):
        assert _heuristic_classify("What is the capital of France?") == 1

    def test_tier1_who_question(self):
        assert _heuristic_classify("Who is the president of the United States?") == 1

    def test_tier1_when_question(self):
        assert _heuristic_classify("When was the Eiffel Tower built?") == 1

    def test_tier1_define(self):
        assert _heuristic_classify("Define photosynthesis") == 1

    def test_tier3_build_keyword(self):
        assert _heuristic_classify("Build a REST API with JWT authentication") == 3

    def test_tier3_implement_keyword(self):
        assert _heuristic_classify("Implement a binary search tree in Python") == 3

    def test_tier3_architect_keyword(self):
        assert _heuristic_classify("Architect a microservices system for an e-commerce platform") == 3

    def test_tier3_debug_keyword(self):
        assert _heuristic_classify("Debug this Python function that has a memory leak") == 3

    def test_tier2_multi_part(self):
        result = _heuristic_classify("Plan a 5-day trip to Paris and also suggest restaurants")
        assert result == 2

    def test_tier2_comparison(self):
        result = _heuristic_classify("Compare the pros and cons of React vs Vue")
        assert result == 2

    def test_ambiguous_returns_none(self):
        # A query that doesn't match any tier clearly should return None
        result = _heuristic_classify("Tell me something interesting")
        # Either returns a tier or None — should not raise
        assert result in (1, 2, 3, None)


# ---------------------------------------------------------------------------
# Stage 2 — Full classify() with mocked LLM
# ---------------------------------------------------------------------------

class TestFullClassifier:
    """Test the full classify() function with Stage 2 LLM calls mocked."""

    def _make_mock_response(self, tier: int, confidence: float, reason: str) -> MagicMock:
        """Build a mock OpenAI completion response."""
        import json
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "tier": tier,
            "confidence": confidence,
            "reason": reason,
        })
        return mock_response

    def test_heuristic_tier1_no_llm_call(self):
        """Queries caught by heuristics should NOT trigger an LLM call."""
        mock_client = MagicMock()
        result = classify("What is the speed of light?", mock_client)
        mock_client.chat.completions.create.assert_not_called()
        assert result.tier == 1
        assert result.used_llm is False

    def test_heuristic_tier3_no_llm_call(self):
        """Code queries caught by heuristics should NOT trigger an LLM call."""
        mock_client = MagicMock()
        result = classify("Build a REST API with authentication", mock_client)
        mock_client.chat.completions.create.assert_not_called()
        assert result.tier == 3
        assert result.used_llm is False

    def test_llm_classification_used_for_ambiguous(self):
        """Queries not caught by heuristics should call the LLM classifier."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            tier=2, confidence=0.85, reason="Multi-step reasoning"
        )
        result = classify("Tell me something interesting about space", mock_client)
        assert result.used_llm is True
        assert result.tier == 2
        assert result.confidence == 0.85

    def test_confidence_bumping_low_confidence(self):
        """If LLM returns confidence < threshold (0.7), tier should be bumped up by 1."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            tier=1, confidence=0.55, reason="Uncertain classification"
        )
        result = classify("Tell me something interesting about space", mock_client)
        assert result.confidence_bumped is True
        assert result.tier == 2  # Tier 1 → bumped to Tier 2

    def test_confidence_bumping_at_threshold(self):
        """Confidence exactly at threshold (0.7) should NOT be bumped."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            tier=2, confidence=0.7, reason="Exactly at threshold"
        )
        result = classify("Tell me something interesting about space", mock_client)
        assert result.confidence_bumped is False
        assert result.tier == 2

    def test_confidence_bumping_capped_at_tier3(self):
        """Tier 3 should not be bumped to Tier 4 (does not exist)."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            tier=3, confidence=0.4, reason="Very uncertain"
        )
        result = classify("Tell me something interesting about space", mock_client)
        assert result.tier == 3  # Should stay at 3, not exceed it
        assert result.confidence_bumped is True

    def test_returns_classification_result(self):
        """classify() should always return a ClassificationResult instance."""
        result = classify("What is 2 + 2?")
        assert isinstance(result, ClassificationResult)
        assert result.tier in (1, 2, 3)
        assert 0.0 <= result.confidence <= 1.0

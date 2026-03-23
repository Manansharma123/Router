from __future__ import annotations
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict


class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        # Merge any extra fields passed via `extra=` kwarg
        for key, value in record.__dict__.items():
            if key not in (
                "args",
                "asctime",
                "created",
                "exc_info",
                "exc_text",
                "filename",
                "funcName",
                "levelname",
                "levelno",
                "lineno",
                "message",
                "module",
                "msecs",
                "msg",
                "name",
                "pathname",
                "process",
                "processName",
                "relativeCreated",
                "stack_info",
                "thread",
                "threadName",
                "taskName",
            ):
                log_data[key] = value
        return json.dumps(log_data)


def get_logger(name: str = "llm-router") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_request(
    query: str,
    tier: int,
    confidence: float,
    confidence_bumped: bool,
    model_used: str,
    latency_ms: int,
    prompt_tokens: int,
    completion_tokens: int,
    estimated_cost_usd: float,
    fallback_used: bool = False,
) -> None:
    """Log a completed LLM request as a structured JSON record."""
    logger = get_logger()
    logger.info(
        "request_complete",
        extra={
            "query": query,
            "tier": tier,
            "confidence": confidence,
            "confidence_bumped": confidence_bumped,
            "model_used": model_used,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "fallback_used": fallback_used,
        },
    )

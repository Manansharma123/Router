from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import yaml
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")


@dataclass
class TierConfig:
    label: str
    model: str
    provider: str


@dataclass
class ClassifierConfig:
    confidence_threshold: float
    classifier_model: str


@dataclass
class FallbackConfig:
    strategy: str
    max_retries: int


@dataclass
class Config:
    tiers: Dict[int, TierConfig]
    classifier: ClassifierConfig
    fallback: FallbackConfig
    groq_api_key: str = field(default="")
    mem0_api_key: str = field(default="")


def load_config() -> Config:
    config_path = _ROOT / "config.yaml"
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    tiers: Dict[int, TierConfig] = {}
    for tier_num, tier_data in raw["tiers"].items():
        tiers[int(tier_num)] = TierConfig(
            label=tier_data["label"],
            model=tier_data["model"],
            provider=tier_data["provider"],
        )

    classifier = ClassifierConfig(
        confidence_threshold=raw["classifier"]["confidence_threshold"],
        classifier_model=raw["classifier"]["classifier_model"],
    )

    fallback = FallbackConfig(
        strategy=raw["fallback"]["strategy"],
        max_retries=raw["fallback"]["max_retries"],
    )

    return Config(
        tiers=tiers,
        classifier=classifier,
        fallback=fallback,
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        mem0_api_key=os.getenv("MEM0_API_KEY", ""),
    )


config: Config = load_config()

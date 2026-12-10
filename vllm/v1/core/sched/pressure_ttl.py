# SPDX-License-Identifier: Apache-2.0
"""Pressure-scaled Continuum TTL, a linear time-to-reuse score, and pin tiers."""

import math
from typing import Literal

PinTier = Literal["hot", "warm", "cold"]

ALPHA = 0.1
BETA = 1.0
GAMMA = 1.0
EWMA_DECAY = 0.5
AIMD_MULT = 0.5
AIMD_ADD = 0.1
SCALE_MIN = 0.25
SCALE_MAX = 2.0
QUIET_STEPS = 8
HOT_MAX = 0.4
WARM_MAX = 0.7
PINNED_BLOCK_FRACTION = 0.5
# bias, turn index, prompt tokens / 1000, last tool gap seconds, ewma gap seconds
HAND_TTR_WEIGHTS = (0.0, 0.05, 0.3, 0.8, 0.5)


def ewma(previous: float, sample: float, decay: float) -> float:
    return decay * previous + (1.0 - decay) * sample


def pressure_ttl(
    base_ttl: float,
    avg_turns: float,
    p_mem: float,
    p_queue: float,
    alpha: float,
    beta: float,
    gamma: float,
    ttl_scale: float,
) -> float:
    denom = 1.0 + beta * p_mem + gamma * p_queue
    return base_ttl * ttl_scale * (1.0 + alpha * avg_turns) / denom


def scale_after_pressure(scale: float, mult: float, scale_min: float) -> float:
    return max(scale_min, scale * mult)


def scale_after_quiet(
    scale: float, quiet_steps: int, window: int, add: float, scale_max: float
) -> tuple[float, int]:
    steps = quiet_steps + 1
    if steps < window:
        return scale, steps
    return min(scale_max, scale + add), 0


def sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def ttr_features(
    turn: float, prompt_tokens: float, last_gap_s: float, ewma_gap_s: float
) -> tuple[float, float, float, float, float]:
    return (1.0, turn, prompt_tokens / 1000.0, last_gap_s, ewma_gap_s)


def ttr_probability(features: tuple[float, ...], weights: tuple[float, ...]) -> float:
    if len(features) != len(weights):
        raise ValueError(
            f"ttr features {len(features)} != weights {len(weights)}"
        )
    score = sum(feature * weight for feature, weight in zip(features, weights))
    return sigmoid(score)


def tier_of(ttr: float, hot_max: float, warm_max: float) -> PinTier:
    if ttr < hot_max:
        return "hot"
    if ttr < warm_max:
        return "warm"
    return "cold"


def choose_victim(pins: list[tuple[str, str, float]]) -> str:
    """Warm before hot. Higher predicted TTR first. Session id breaks ties."""
    if not pins:
        raise ValueError("choose_victim requires at least one pin")

    def rank(pin: tuple[str, str, float]) -> tuple[int, float, str]:
        session, tier, ttr = pin
        tier_rank = {"cold": 0, "warm": 1, "hot": 2}[tier]
        return (tier_rank, -ttr, session)

    return min(pins, key=rank)[0]

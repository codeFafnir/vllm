# SPDX-License-Identifier: Apache-2.0
"""Four-action cache choice: keep, quantize-and-keep, move, or evict.

Durations are the per-tool sample Continuum uses. Costs are seconds added
to the system and are updated with an EWMA after each tool.
"""

from dataclasses import dataclass
from typing import Literal

Action = Literal["keep", "quant_keep", "move", "evict"]
GapObs = tuple[float, bool]
CAP_S = 8.0
FALLBACK_COUNT = 100
EWMA_DECAY = 0.5
QUANT_FACTOR = 2.0


@dataclass(frozen=True)
class CacheChoice:
    action: Action
    tau_s: float
    probability: float
    expected_s: float


def update_ewma(previous: float, sample: float, decay: float) -> float:
    return decay * previous + (1.0 - decay) * sample


def usable_samples(samples: list[GapObs], global_samples: list[GapObs]) -> list[GapObs]:
    exact = [obs for obs in samples if not obs[1]]
    if len(exact) >= FALLBACK_COUNT:
        return samples
    return samples + global_samples


def probability_le(samples: list[GapObs], tau_s: float) -> float:
    known: list[bool] = []
    for gap_s, censored in samples:
        if not censored:
            known.append(gap_s <= tau_s)
        elif gap_s >= tau_s:
            known.append(False)
    if not known:
        return 0.0
    return sum(1 for hit in known if hit) / len(known)


def candidate_taus(samples: list[GapObs]) -> list[float]:
    taus = {min(CAP_S, gap_s) for gap_s, censored in samples if not censored and gap_s > 0.0}
    if not taus:
        return [min(CAP_S, 2.0)]
    return sorted(taus)


def _hold_cost(mem_blocks: float, average_blocks: float, tau_s: float, probability: float, prefill_s: float) -> float:
    return (mem_blocks / average_blocks) * tau_s + (1.0 - probability) * prefill_s


class CacheStoreError(RuntimeError):
    def __init__(self, session: str, blocks: int, state: str) -> None:
        super().__init__(f"cache store session={session} blocks={blocks} state={state}")
        self.session = session
        self.blocks = blocks
        self.state = state


def release_after_store(state: str) -> bool:
    if state == "stored":
        return True
    if state == "pending":
        return False
    raise ValueError(f"cache store state={state}")


def choose_action(
    samples: list[GapObs],
    global_samples: list[GapObs],
    mem_blocks: float,
    free_blocks: float,
    average_blocks: float,
    prefill_s: float,
    copy_out_s: float,
    copy_back_s: float,
    quant_factor: float,
    quant_overhead_s: float,
    min_move_s: float,
) -> CacheChoice:
    if mem_blocks <= 0.0 or average_blocks <= 0.0 or quant_factor <= 1.0:
        raise ValueError("mem_blocks, average_blocks, and quant_factor must be positive and quant_factor > 1")
    pool = usable_samples(samples, global_samples)
    taus = candidate_taus(pool)
    if mem_blocks <= free_blocks:
        best_keep: CacheChoice | None = None
        for tau_s in taus:
            probability = probability_le(pool, tau_s)
            choice = CacheChoice(
                "keep",
                tau_s,
                probability,
                _hold_cost(mem_blocks, average_blocks, tau_s, probability, prefill_s),
            )
            if best_keep is None or choice.expected_s < best_keep.expected_s:
                best_keep = choice
        if best_keep is None:
            raise ValueError("choose_action produced no keep candidate")
        return best_keep
    best: CacheChoice | None = None
    for tau_s in taus:
        probability = probability_le(pool, tau_s)
        options: list[tuple[Action, float]] = []
        quant_blocks = mem_blocks / quant_factor
        if quant_blocks <= free_blocks:
            options.append(
                (
                    "quant_keep",
                    _hold_cost(quant_blocks, average_blocks, tau_s, probability, prefill_s) + quant_overhead_s,
                )
            )
        if tau_s >= min_move_s:
            options.append(("move", copy_out_s + probability * copy_back_s))
        options.append(("evict", prefill_s))
        for action, expected_s in options:
            choice = CacheChoice(action, tau_s, probability, expected_s)
            if best is None or choice.expected_s < best.expected_s:
                best = choice
    if best is None:
        raise ValueError("choose_action produced no candidate")
    return best


def observe_gap(samples: list[GapObs], gap_s: float, censored: bool) -> list[GapObs]:
    return samples + [(gap_s, censored)]


def note_late_reload(min_move_s: float, gap_s: float) -> float:
    return max(min_move_s, gap_s)

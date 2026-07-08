from abc import ABC, abstractmethod

from pydantic import BaseModel


class NLIScorer(ABC):
    @abstractmethod
    def score(self, premise: str, hypothesis: str) -> float: ...


class RewardWeights(BaseModel):
    """Per-layer weights used by the reward's weighted-sum combination.

    `l1_weight + l2_faithfulness_weight + l2_coverage_weight` is expected to
    sum to 1.0 by convention of the defaults below; `guard_weight` is purely
    subtractive on top (see compute_reward), so it isn't part of that sum.
    """

    l1_weight: float = 0.3
    l1_grounding: float = 0.4
    l1_atomicity: float = 0.2
    l1_consistency: float = 0.2
    l1_dedup: float = 0.2

    l2_faithfulness_weight: float = 0.5
    l2_coverage_weight: float = 0.2

    guard_weight: float = 0.3

    faithfulness_accept_threshold: float = 0.5
    coverage_target_triples: int = 3
    length_cap: int = 20
    dedup_penalty_threshold: float = 0.2

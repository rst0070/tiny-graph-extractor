from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, model_validator


class NLIScorer(ABC):
    @abstractmethod
    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        """(yes, no) class probabilities as the model reports them.

        Both come from the model's own output head; `no` is not derived
        as 1 - yes, so a multi-label or miscalibrated head stays visible.
        """

    @abstractmethod
    def score(self, premise: str, hypothesis: str) -> float:
        """Consistency score: the yes-class probability."""


@dataclass(frozen=True, slots=True)
class RewardScore:
    """The per-component breakdown and final value returned by compute_reward.

    Each component is a float in [0, 1] on the success path, or None when the
    structure gate blocked scoring (see `sentinel`). `total_score` is always a
    float; -1.0 is reserved for the sentinel.
    """

    structure: float | None
    entity_dedup: float | None
    relation_dedup: float | None
    entity_grounding: float | None
    relation_grounding: float | None
    relation_correctness: float | None
    relation_coverage: float | None
    total_score: float

    @classmethod
    def sentinel(cls) -> "RewardScore":
        """The score for output that fails the structure gate."""
        return cls(None, None, None, None, None, None, None, total_score=-1.0)


class RewardWeights(BaseModel):
    """Per-component weights used by compute_reward's weighted sum.

    The `w_*` weights sum to 1.0 by convention of the defaults below, so the
    reward lives in [0, 1]; -1.0 is reserved as the structure-gate sentinel.
    `extra="forbid"` makes a stale config using pre-refactor field names
    (l1_*, l2_*, guard_weight, ...) fail loudly instead of being silently
    ignored.
    """

    model_config = ConfigDict(extra="forbid")

    w_structure: float = 0.10
    w_entity_dedup: float = 0.10
    w_relation_dedup: float = 0.10
    w_entity_grounding: float = 0.10
    w_relation_grounding: float = 0.10
    w_relation_correctness: float = 0.35
    w_relation_coverage: float = 0.15

    # NLI acceptance-ramp edges (see reward.ramp_score), sited in the measured
    # gap between gold and clearly-false triplet scores -- a hard cut at 0.5
    # sat inside the gold mass and rejected 35% of gold relations
    # (docs/plan/26.07.16-grpo-3-reward-changes.md).
    accept_ramp_lo: float = 0.15
    accept_ramp_hi: float = 0.5

    @model_validator(mode="after")
    def _ramp_edges_ordered(self) -> "RewardWeights":
        if not self.accept_ramp_lo < self.accept_ramp_hi:
            raise ValueError(
                "accept_ramp_lo must be strictly below accept_ramp_hi, got "
                f"[{self.accept_ramp_lo}, {self.accept_ramp_hi}]"
            )
        return self

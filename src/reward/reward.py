"""
Layered reward for GRPO training (issue #11 / docs/plan/26.07.02-reward-eval-redesign.md).

L0 schema gate -> L1 deterministic penalties -> L2 NLI faithfulness + coverage ->
anti-gaming guards, combined as a weighted sum. No REBEL/gold-relation-F1 term.
Each layer is independently callable so `src/eval/*` can reuse them (Step 2, separate PR).
"""

import re

from src.reward.type import NLIScorer, RewardWeights
from src.type import Graph, Triplet


def verbalize_triplet(t: Triplet) -> str:
    return f"{t.head} {t.relation} {t.tail}"


def l0_schema_gate(pred_text: str) -> Graph | None:
    return Graph.from_json(pred_text)


def _normalize(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _grounding_score(pred: Graph, source_text: str) -> float:
    if not pred.relations:
        return 1.0
    source_norm = _normalize(source_text)
    grounded = sum(
        1
        for r in pred.relations
        if _normalize(r.head) in source_norm and _normalize(r.tail) in source_norm
    )
    return grounded / len(pred.relations)


_CONJUNCTION_PATTERN = re.compile(r"\s+(and|or)\s+")
_ATOMICITY_MAX_TOKENS = 6


def _atomicity_score(pred: Graph) -> float:
    if not pred.relations:
        return 1.0
    atomic = 0
    for r in pred.relations:
        relation = r.relation.strip()
        if _CONJUNCTION_PATTERN.search(relation.lower()):
            continue
        if relation.count(",") > 1:
            continue
        if len(relation.split()) > _ATOMICITY_MAX_TOKENS:
            continue
        atomic += 1
    return atomic / len(pred.relations)


def _consistency_score(pred: Graph) -> float:
    if not pred.relations:
        return 1.0
    consistent = sum(
        1
        for r in pred.relations
        if r.head.strip()
        and r.relation.strip()
        and r.tail.strip()
        and r.head.strip() != r.tail.strip()
    )
    return consistent / len(pred.relations)


def _dedup_score(pred: Graph) -> float:
    if not pred.relations:
        return 1.0
    normalized = [
        (_normalize(r.head), _normalize(r.relation), _normalize(r.tail))
        for r in pred.relations
    ]
    duplicate_count = len(normalized) - len(set(normalized))
    return 1.0 - (duplicate_count / len(normalized))


def l1_penalties(pred: Graph, source_text: str) -> dict[str, float]:
    return {
        "grounding": _grounding_score(pred, source_text),
        "atomicity": _atomicity_score(pred),
        "consistency": _consistency_score(pred),
        "dedup": _dedup_score(pred),
    }


def l2_faithfulness(pred: Graph, source_text: str, nli: NLIScorer) -> float:
    if not pred.relations:
        return 0.0
    scores = [nli.score(source_text, verbalize_triplet(r)) for r in pred.relations]
    return sum(scores) / len(scores)


def l2_coverage(
    pred: Graph, source_text: str, nli: NLIScorer, weights: RewardWeights
) -> float:
    if not pred.relations:
        return 0.0
    n_accepted = sum(
        1
        for r in pred.relations
        if nli.score(source_text, verbalize_triplet(r))
        > weights.faithfulness_accept_threshold
    )
    return min(n_accepted / weights.coverage_target_triples, 1.0)


def anti_gaming_guards(pred: Graph, weights: RewardWeights) -> float:
    over_cap = max(0, len(pred.relations) - weights.length_cap)
    if over_cap <= 0:
        length_penalty = 0.0
    elif weights.length_cap > 0:
        length_penalty = min(over_cap / weights.length_cap, 1.0)
    else:
        length_penalty = 1.0

    dup_ratio = 1.0 - _dedup_score(pred)
    dedup_penalty = max(0.0, dup_ratio - weights.dedup_penalty_threshold)

    return length_penalty + dedup_penalty


def compute_reward(
    pred_text: str,
    source_text: str,
    *,
    nli: NLIScorer,
    weights: RewardWeights | None = None,
) -> float:
    """
    Score a model output string against the source text it was extracted from.

    Returns -1.0 on schema-gate failure (sentinel reward). Otherwise: weighted
    sum of L1 deterministic penalties + L2 NLI faithfulness/coverage, minus
    subtractive anti-gaming guards.
    """
    pred = l0_schema_gate(pred_text)
    if pred is None:
        return -1.0

    w = weights or RewardWeights()

    l1 = l1_penalties(pred, source_text)
    l2_faith = l2_faithfulness(pred, source_text, nli)
    l2_cov = l2_coverage(pred, source_text, nli, w)
    guard_penalty = anti_gaming_guards(pred, w)

    l1_score = (
        w.l1_grounding * l1["grounding"]
        + w.l1_atomicity * l1["atomicity"]
        + w.l1_consistency * l1["consistency"]
        + w.l1_dedup * l1["dedup"]
    )

    return (
        w.l1_weight * l1_score
        + w.l2_faithfulness_weight * l2_faith
        + w.l2_coverage_weight * l2_cov
        - w.guard_weight * guard_penalty
    )


class AlignScoreScorer:
    """Wraps the `alignscore` package behind the `NLIScorer` protocol so nothing
    else in the codebase imports `alignscore` directly (see design doc 2.1)."""

    def __init__(
        self,
        ckpt_path: str,
        model: str = "roberta-large",
        device: str = "cpu",
    ) -> None:
        from alignscore import AlignScore  # lazy: heavy optional dependency

        self._scorer = AlignScore(
            model=model,
            batch_size=1,
            device=device,
            ckpt_path=ckpt_path,
            evaluation_mode="nli_sp",
        )

    def score(self, premise: str, hypothesis: str) -> float:
        return self._scorer.score(contexts=[premise], claims=[hypothesis])[0]

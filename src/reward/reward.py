import re

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.reward.type import NLIScorer, RewardWeights
from src.type import Graph, Triplet


class DeBERTaNLIScorer(NLIScorer):
    """
    A 2-class classifier (positive/consistent vs negative/inconsistent).
    the score is the positive-class probability (softmax index 1).

    Both texts go into a single FLAN-style prompt, matching the inference design by FactCG.
    Reference:
    - https://github.com/derenlei/FactCG/blob/main/factcg/utils.py
    - https://github.com/google-research/FLAN/blob/main/flan/templates.py
    """

    MODEL_ID = "yaxili96/FactCG-DeBERTa-v3-Large"

    _INSTRUCTION_TEMPLATE = (
        "{text_a}\n\nChoose your answer: based on the paragraph above can we "
        'conclude that "{text_b}"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is '
    )

    def __init__(self, device: str | None = None, max_length: int = 2048) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        config = AutoConfig.from_pretrained(
            self.MODEL_ID, num_labels=2, finetuning_task="text-classification"
        )
        config.problem_type = "single_label_classification"

        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID, use_fast=True)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.MODEL_ID, config=config
            )
            .to(self.device)
            .eval()
        )

    def score(self, premise: str, hypothesis: str) -> float:
        prompt = self._INSTRUCTION_TEMPLATE.format(text_a=premise, text_b=hypothesis)
        inputs = self._tokenizer(
            prompt,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
        # Index 1 == "Yes" == consistent. Index 0 would give the opposite score.
        return torch.softmax(logits, dim=-1)[0, 1].item()


def verbalize_triplet(t: Triplet) -> str:
    return f"{t.head} {t.relation} {t.tail}"


def l0_schema_gate(pred_text: str) -> tuple[Graph | None, float]:
    """Reject predictions that aren't valid Graph JSON before any scoring runs."""
    pred = Graph.from_json(pred_text)
    if pred is None:
        return None, -1.0
    return pred, 0.0


def _normalize(s: str) -> str:
    return " ".join(s.strip().lower().split())


def l1_grounding(pred: Graph, source_text: str) -> float:
    """Reward relations whose head/tail entities are traceable to the source text."""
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


def l1_atomicity(pred: Graph) -> float:
    """Reward relations that express a single atomic fact rather than a compound claim."""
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


def l1_consistency(pred: Graph) -> float:
    """Reward relations that are well-formed and non-trivial."""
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


def l1_dedup(pred: Graph) -> float:
    """Penalize relations extracted more than once."""
    if not pred.relations:
        return 1.0
    normalized = [
        (_normalize(r.head), _normalize(r.relation), _normalize(r.tail))
        for r in pred.relations
    ]
    duplicate_count = len(normalized) - len(set(normalized))
    return 1.0 - (duplicate_count / len(normalized))


def l2_faithfulness(pred: Graph, source_text: str, nli: NLIScorer) -> float:
    """Score how well each relation is entailed by the source text via NLI."""
    if not pred.relations:
        return 0.0
    scores = [nli.score(source_text, verbalize_triplet(r)) for r in pred.relations]
    return sum(scores) / len(scores)


def l2_coverage(
    pred: Graph, source_text: str, nli: NLIScorer, weights: RewardWeights
) -> float:
    """Reward extracting enough distinct, faithful facts, up to a target count."""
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

    dup_ratio = 1.0 - l1_dedup(pred)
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
    Score a model output string against the source text it was extracted from:
    L0 schema gate -> L1 deterministic penalties -> L2 NLI faithfulness/coverage
    -> anti-gaming guards, combined as a weighted sum.

    Returns -1.0 on schema-gate failure (sentinel reward).
    """
    pred, l0_score = l0_schema_gate(pred_text)
    if pred is None:
        return l0_score

    w = weights or RewardWeights()

    l1_score = (
        w.l1_grounding * l1_grounding(pred, source_text)
        + w.l1_atomicity * l1_atomicity(pred)
        + w.l1_consistency * l1_consistency(pred)
        + w.l1_dedup * l1_dedup(pred)
    )
    l2_faith = l2_faithfulness(pred, source_text, nli)
    l2_cov = l2_coverage(pred, source_text, nli, w)
    guard_penalty = anti_gaming_guards(pred, w)

    return (
        w.l1_weight * l1_score
        + w.l2_faithfulness_weight * l2_faith
        + w.l2_coverage_weight * l2_cov
        - w.guard_weight * guard_penalty
    )

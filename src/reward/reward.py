from collections import defaultdict
from dataclasses import replace

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.reward.type import NLIScorer, RewardScore, RewardWeights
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

    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        prompt = self._INSTRUCTION_TEMPLATE.format(text_a=premise, text_b=hypothesis)
        inputs = self._tokenizer(
            prompt,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        # Index 1 == "Yes" == consistent, index 0 == "No" == inconsistent.
        return probs[0, 1].item(), probs[0, 0].item()

    def score(self, premise: str, hypothesis: str) -> float:
        return self.score_yes_no(premise, hypothesis)[0]


def verbalize_triplet(t: Triplet) -> str:
    return f"{t.head} {t.relation} {t.tail}"


def ramp_score(s: float, weights: RewardWeights) -> float:
    """Acceptance credit in [0, 1] for an NLI score: a clipped linear ramp
    over [accept_ramp_lo, accept_ramp_hi].

    Saturating at the upper edge leaves no gradient toward inflating an
    already-confident NLI score.
    """
    lo, hi = weights.accept_ramp_lo, weights.accept_ramp_hi
    return min(max((s - lo) / (hi - lo), 0.0), 1.0)


def _normalize(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _dedup_score(items: list) -> float:
    if not items:
        return 1.0
    return len(set(items)) / len(items)


def r_structure(pred_text: str) -> tuple[Graph | None, float]:
    """Is the output structured well?

    Gate: invalid JSON/schema -> (None, -1.0) sentinel, no further scoring.
    Score: fraction of relations that are well-formed -- non-empty
    head/relation/tail and head != tail after stripping whitespace.
    """
    pred = Graph.from_json(pred_text)
    if pred is None:
        return None, -1.0
    if not pred.relations:
        return pred, 1.0
    well_formed = sum(
        1
        for r in pred.relations
        if r.head.strip()
        and r.relation.strip()
        and r.tail.strip()
        and r.head.strip() != r.tail.strip()
    )
    return pred, well_formed / len(pred.relations)


def r_entity_dedup(pred: Graph) -> float:
    """Are entities not duplicated? 1 - duplicate ratio over normalized entities."""
    return _dedup_score([_normalize(e) for e in pred.entities])


def r_relation_dedup(pred: Graph) -> float:
    """Are relations not duplicated? 1 - duplicate ratio over normalized triples."""
    return _dedup_score(
        [
            (_normalize(r.head), _normalize(r.relation), _normalize(r.tail))
            for r in pred.relations
        ]
    )


def r_entity_grounding(pred: Graph, source_text: str) -> float:
    """Do the entities exist in the source text? Normalized substring match.

    Vacuously 1.0 for an empty entity list -- an empty list emitted alongside
    relations is punished by r_relation_grounding instead.
    """
    if not pred.entities:
        return 1.0
    source_norm = _normalize(source_text)
    grounded = sum(1 for e in pred.entities if _normalize(e) in source_norm)
    return grounded / len(pred.entities)


def r_relation_grounding(pred: Graph) -> float:
    """Are relation endpoints grounded in the entity list?

    Exact string equality, no normalization: both sides are the model's own
    output in the same response, so this rewards self-consistency. Combined
    with r_entity_grounding, endpoints are transitively tied to the source.
    """
    if not pred.relations:
        return 1.0
    entities = set(pred.entities)
    grounded = sum(
        1 for r in pred.relations if r.head in entities and r.tail in entities
    )
    return grounded / len(pred.relations)


def _coordinate(entities: list[str]) -> str:
    if len(entities) == 2:
        return f"{entities[0]} and {entities[1]}"
    return ", ".join(entities[:-1]) + f", and {entities[-1]}"


def _first_appearance_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        key = _normalize(v)
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def apply_confidence_score(pred: Graph, source_text: str, nli: NLIScorer) -> Graph:
    """Graph whose relations carry their NLI entailment probability as
    `confidence`; the input graph is not mutated.

    Conjunction-split triplets (data/README.md rule 3, detected as relations
    sharing a normalized (relation, tail) or (head, relation)) verbalize to
    ungrammatical fragments the NLI rejects ("Chloe Kelly are up against Luke
    Littler"), so each group is also scored as the coordinated sentence the
    source actually asserts ("Chloe Kelly and Hannah Hampton are up against
    ...") and members are lifted to max(individual, group). The max fails
    safe both ways: gold splits inherit the grammatical coordinated score,
    while a hallucinated member makes the coordinated sentence false and
    gains nothing over its own score.
    """
    group_by_rel_tail: dict[tuple[str, str], list[int]] = defaultdict(list)
    group_by_head_rel: dict[tuple[str, str], list[int]] = defaultdict(list)

    confidences: list[float] = []
    for i, r in enumerate(pred.relations):
        confidences.append(nli.score(source_text, verbalize_triplet(r)))
        group_by_rel_tail[(_normalize(r.relation), _normalize(r.tail))].append(i)
        group_by_head_rel[(_normalize(r.head), _normalize(r.relation))].append(i)

    for indices in group_by_rel_tail.values():
        heads = _first_appearance_unique([pred.relations[i].head for i in indices])
        if len(heads) < 2:
            continue
        first = pred.relations[indices[0]]
        hypothesis = f"{_coordinate(heads)} {first.relation} {first.tail}"
        group_confidence = nli.score(source_text, hypothesis)
        for i in indices:
            confidences[i] = max(confidences[i], group_confidence)

    for indices in group_by_head_rel.values():
        tails = _first_appearance_unique([pred.relations[i].tail for i in indices])
        if len(tails) < 2:
            continue
        first = pred.relations[indices[0]]
        hypothesis = f"{first.head} {first.relation} {_coordinate(tails)}"
        group_confidence = nli.score(source_text, hypothesis)
        for i in indices:
            confidences[i] = max(confidences[i], group_confidence)

    relations = [replace(r, confidence=c) for r, c in zip(pred.relations, confidences)]
    return Graph(entities=pred.entities, relations=relations)


def _confidence_of(t: Triplet) -> float:
    """None means the scoring pass was skipped -- a programming error, not a
    zero score; fail loudly instead of silently zeroing the reward."""
    if t.confidence is None:
        raise ValueError(
            "relation has no confidence; run apply_confidence_score first: "
            f"{t.head} -- {t.relation} -> {t.tail}"
        )
    return t.confidence


def r_relation_correctness(pred: Graph, weights: RewardWeights) -> float:
    """Are the relations right? Mean acceptance credit of relation
    confidences; empty -> 0.0, not vacuous 1.0. Ramped rather than
    hard-thresholded so borderline triplets earn a gradient instead of a
    per-rollout coin flip."""
    if not pred.relations:
        return 0.0
    return sum(ramp_score(_confidence_of(r), weights) for r in pred.relations) / len(
        pred.relations
    )


def r_relation_coverage(
    pred: Graph,
    n_expected_relations: int,
    weights: RewardWeights,
) -> float:
    """Did the model find enough relations? Anti-collapse counterweight to
    r_relation_correctness's precision: acceptance credit of unique triplets
    against the expected count, saturating at 1.0 (the target is a minimum,
    not exact; duplicates cannot fill it). Zero expected relations is
    vacuously 1.0; junk emitted anyway is charged by correctness."""
    if n_expected_relations <= 0:
        return 1.0
    best: dict[tuple[str, str, str], float] = {}
    for r in pred.relations:
        key = (_normalize(r.head), _normalize(r.relation), _normalize(r.tail))
        best[key] = max(best.get(key, 0.0), ramp_score(_confidence_of(r), weights))
    return min(sum(best.values()) / n_expected_relations, 1.0)


def compute_reward(
    pred_text: str,
    source_text: str,
    *,
    nli: NLIScorer,
    weights: RewardWeights | None = None,
    n_expected_relations: int | None = None,
) -> RewardScore:
    """Score a model output string against the source text it was extracted from.

    `n_expected_relations` anchors the coverage target; pass the gold relation
    count so the model cannot shrink its own target. When None, falls back to
    a spanning-tree heuristic over the model's own entity list -- gameable,
    acceptable only for reference-free scoring.

    Returns RewardScore.sentinel() when the output fails the structure gate
    (total_score -1.0); otherwise a fully-populated RewardScore in [0, 1].
    """
    pred, structure = r_structure(pred_text)
    if pred is None:
        return RewardScore.sentinel()

    w = weights or RewardWeights()
    if n_expected_relations is None:
        n_expected_relations = max(len(pred.entities) - 1, 1)
    pred = apply_confidence_score(pred, source_text, nli)

    entity_dedup = r_entity_dedup(pred)
    relation_dedup = r_relation_dedup(pred)
    entity_grounding = r_entity_grounding(pred, source_text)
    relation_grounding = r_relation_grounding(pred)
    relation_correctness = r_relation_correctness(pred, w)
    relation_coverage = r_relation_coverage(pred, n_expected_relations, w)

    total = (
        w.w_structure * structure
        + w.w_entity_dedup * entity_dedup
        + w.w_relation_dedup * relation_dedup
        + w.w_entity_grounding * entity_grounding
        + w.w_relation_grounding * relation_grounding
        + w.w_relation_correctness * relation_correctness
        + w.w_relation_coverage * relation_coverage
    )

    return RewardScore(
        structure=structure,
        entity_dedup=entity_dedup,
        relation_dedup=relation_dedup,
        entity_grounding=entity_grounding,
        relation_grounding=relation_grounding,
        relation_correctness=relation_correctness,
        relation_coverage=relation_coverage,
        total_score=total,
    )

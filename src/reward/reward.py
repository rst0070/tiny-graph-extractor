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


def per_triplet_nli_scores(
    pred: Graph, source_text: str, nli: NLIScorer
) -> list[float]:
    """NLI entailment probability per relation; each triple is scored once and
    the result list is shared by r_relation_correctness and r_relation_coverage."""
    return [nli.score(source_text, verbalize_triplet(r)) for r in pred.relations]


def r_relation_correctness(nli_scores: list[float], weights: RewardWeights) -> float:
    """Are the relations right? Fraction of relations clearing accept_threshold
    -- precision over the thresholded NLI judgment, the counterpart to
    r_relation_coverage's recall. Empty -> 0.0, not vacuous 1.0, because an
    empty extraction is uninformative, not correct.

    Thresholded 0/1 per relation rather than mean raw score: a mean gives the
    policy a gradient toward phrasing that inflates the NLI model's softmax on
    already-plausible relations; with a threshold only crossing the line pays."""
    if not nli_scores:
        return 0.0
    n_accepted = sum(1 for s in nli_scores if s > weights.accept_threshold)
    return n_accepted / len(nli_scores)


def r_relation_coverage(
    pred: Graph,
    nli_scores: list[float],
    n_expected_relations: int,
    weights: RewardWeights,
) -> float:
    """Anti-collapse counterweight: without it every other component is a mean
    or a gate, maximized by extracting a single safe triple. Recall over the
    thresholded NLI judgment: unique normalized triplets clearing
    accept_threshold, against the expected relation count, saturating at 1.0
    so over-generation past the target pays nothing -- the target is a
    minimum, not an exact count.

    Unique so duplicating one safe relation cannot fill the target (dedup only
    charges a flat 0.10 for that). Zero expected relations is vacuously 1.0:
    nothing is required, and junk emitted anyway is charged by correctness."""
    if n_expected_relations <= 0:
        return 1.0
    accepted = {
        (_normalize(r.head), _normalize(r.relation), _normalize(r.tail))
        for r, s in zip(pred.relations, nli_scores)
        if s > weights.accept_threshold
    }
    return min(len(accepted) / n_expected_relations, 1.0)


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
    count (testset `answer.relations`, REBEL triplets) so the model cannot
    shrink its own target by under-extracting. When None, falls back to a
    spanning-tree heuristic over the model's own entity list (a connected
    graph over n entities needs n - 1 relations) -- gameable, acceptable only
    for reference-free scoring.

    Returns RewardScore.sentinel() when the output fails the structure gate
    (total_score -1.0); otherwise a fully-populated RewardScore in [0, 1].
    """
    pred, structure = r_structure(pred_text)
    if pred is None:
        return RewardScore.sentinel()

    w = weights or RewardWeights()
    if n_expected_relations is None:
        n_expected_relations = max(len(pred.entities) - 1, 1)
    nli_scores = per_triplet_nli_scores(pred, source_text, nli)

    entity_dedup = r_entity_dedup(pred)
    relation_dedup = r_relation_dedup(pred)
    entity_grounding = r_entity_grounding(pred, source_text)
    relation_grounding = r_relation_grounding(pred)
    relation_correctness = r_relation_correctness(nli_scores, w)
    relation_coverage = r_relation_coverage(pred, nli_scores, n_expected_relations, w)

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

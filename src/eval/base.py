import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.reward.reward import compute_reward
from src.reward.type import NLIScorer, RewardScore, RewardWeights
from src.type import Graph, Triplet


@dataclass(slots=True)
class ExtractionResult:
    graph: Graph | None  # None = parse failure
    raw_output: str  # for debugging


@dataclass(slots=True)
class EvalItem:
    text: str
    extraction: ExtractionResult
    reward: RewardScore


# RewardScore's per-component fields, in declaration order, excluding
# total_score (aggregated separately as mean_reward).
REWARD_COMPONENTS: tuple[str, ...] = (
    "structure",
    "entity_dedup",
    "relation_dedup",
    "entity_grounding",
    "relation_grounding",
    "relation_correctness",
    "relation_coverage",
)


@dataclass(slots=True)
class EvalReport:
    method: str
    mean_reward: float  # mean total_score across items (sentinels included)
    # Per-component mean over items where the component was scored (None values
    # from the structure gate are skipped); None when no item scored it.
    component_means: dict[str, float | None]
    n_examples: int
    n_parse_failures: int
    items: list[EvalItem] = field(default_factory=list)


class Extractor(ABC):
    @abstractmethod
    def extract_batch(self, texts: list[str]) -> list[ExtractionResult]:
        """Extract graphs for a batch of texts, one result per input in order."""

    def extract(self, text: str) -> ExtractionResult:
        return self.extract_batch([text])[0]


# Persisted to JSONL so the expensive model pass runs once while reference-free
# scoring re-runs many times; no gold graph is carried.
InferenceResult = tuple[str, ExtractionResult]


# --- phase 1: inference ----------------------------------------------------- #
def run_inference(
    extractor: Extractor,
    test_set: list[str],
    *,
    batch_size: int = 8,
) -> list[InferenceResult]:
    """Run the (expensive) model over the test set in batches. No scoring.

    `batch_size` prompts are generated per `extract_batch` call; larger values
    trade GPU memory for throughput. Output order matches `test_set`."""
    results: list[InferenceResult] = []
    for start in range(0, len(test_set), batch_size):
        chunk = test_set[start : start + batch_size]
        results.extend(zip(chunk, extractor.extract_batch(chunk)))
    return results


# --- inference persistence -------------------------------------------------- #
def _graph_to_dict(g: Graph) -> dict:
    return {
        "entities": g.entities,
        "relations": [
            {"head": t.head, "relation": t.relation, "tail": t.tail}
            for t in g.relations
        ],
    }


def _graph_from_dict(d: dict) -> Graph:
    return Graph(
        entities=d["entities"],
        relations=[Triplet(**r) for r in d["relations"]],
    )


def save_inference(results: list[InferenceResult], path: str) -> None:
    with open(path, "w") as f:
        for text, extraction in results:
            record = {
                "text": text,
                "predicted_raw": extraction.raw_output,
                "predicted_parsed": (
                    _graph_to_dict(extraction.graph)
                    if extraction.graph is not None
                    else None
                ),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_inference(path: str) -> list[InferenceResult]:
    results: list[InferenceResult] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            parsed = record["predicted_parsed"]
            extraction = ExtractionResult(
                graph=_graph_from_dict(parsed) if parsed is not None else None,
                raw_output=record["predicted_raw"],
            )
            results.append((record["text"], extraction))
    return results


# --- phase 2: scoring ------------------------------------------------------- #
def score_inference(
    results: list[InferenceResult],
    *,
    nli: NLIScorer,
    weights: RewardWeights | None = None,
    method: str = "extractor",
    expected_relation_counts: dict[str, int] | None = None,
) -> EvalReport:
    """Score each extraction with the reference-free reward. `nli` is injected
    (never constructed here) so scoring stays testable and model loading stays
    out of this module.

    `expected_relation_counts` maps source text (the only join key the
    inference JSONL carries) to gold relation count, anchoring coverage;
    missing texts fall back to the reference-free heuristic."""
    items: list[EvalItem] = []
    n_parse_failures = 0
    counts = expected_relation_counts or {}

    for text, extraction in results:
        # Feed the canonical JSON of the already-parsed graph, not raw_output:
        # compute_reward re-parses with a bare Graph.from_json that would
        # spuriously fail on the code fences the extractor stripped.
        if extraction.graph is None:
            n_parse_failures += 1
            pred_text = extraction.raw_output
        else:
            pred_text = extraction.graph.to_json()

        reward = compute_reward(
            pred_text,
            text,
            nli=nli,
            weights=weights,
            n_expected_relations=counts.get(text),
        )
        items.append(EvalItem(text=text, extraction=extraction, reward=reward))

    n = len(items)
    mean_reward = sum(it.reward.total_score for it in items) / n if n else 0.0

    component_means: dict[str, float | None] = {}
    for name in REWARD_COMPONENTS:
        values = [v for it in items if (v := getattr(it.reward, name)) is not None]
        component_means[name] = sum(values) / len(values) if values else None

    return EvalReport(
        method=method,
        mean_reward=mean_reward,
        component_means=component_means,
        n_examples=n,
        n_parse_failures=n_parse_failures,
        items=items,
    )

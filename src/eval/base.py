import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.type import F1Metrics, Graph, Triplet
from src.util import compute_f1


@dataclass(slots=True)
class ExtractionResult:
    graph: Graph | None  # None = parse failure
    latency_ms: float
    raw_output: str  # for debugging


@dataclass(slots=True)
class EvalItem:
    text: str
    gold: Graph
    extraction: ExtractionResult
    entity_f1: F1Metrics
    relation_f1: F1Metrics


@dataclass(slots=True)
class EvalReport:
    method: str
    entity_f1: float  # mean across items
    relation_f1: float  # mean across items
    avg_latency_ms: float
    p95_latency_ms: float
    n_examples: int
    n_parse_failures: int
    items: list[EvalItem] = field(default_factory=list)


class Extractor(ABC):
    @abstractmethod
    def extract(self, text: str) -> ExtractionResult: ...


# One inference output: (text, gold, extraction). Saved to JSONL so inference
# can run once and scoring run many times.
InferenceResult = tuple[str, Graph, ExtractionResult]

_EMPTY_GRAPH = Graph(entities=[], relations=[])


# --- phase 1: inference ----------------------------------------------------- #
def run_inference(
    extractor: Extractor,
    test_set: list[tuple[str, Graph]],
) -> list[InferenceResult]:
    """Run the (expensive) model over the test set. No scoring."""
    return [(text, gold, extractor.extract(text)) for text, gold in test_set]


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
        for text, gold, extraction in results:
            record = {
                "text": text,
                "gold": _graph_to_dict(gold),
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
            results.append(
                (record["text"], _graph_from_dict(record["gold"]), extraction)
            )
    return results


# --- phase 2: scoring ------------------------------------------------------- #
def score_inference(
    results: list[InferenceResult],
    method: str = "extractor",
) -> EvalReport:
    items: list[EvalItem] = []
    n_parse_failures = 0

    for text, gold, extraction in results:
        if extraction.graph is None:
            n_parse_failures += 1
            graph_for_f1 = _EMPTY_GRAPH
        else:
            graph_for_f1 = extraction.graph

        ent_f1, rel_f1 = compute_f1(graph_for_f1, gold)

        items.append(
            EvalItem(
                text=text,
                gold=gold,
                extraction=extraction,
                entity_f1=ent_f1,
                relation_f1=rel_f1,
            )
        )

    n = len(items)
    if n == 0:
        return EvalReport(
            method=method,
            entity_f1=0.0,
            relation_f1=0.0,
            n_examples=0,
            n_parse_failures=0,
            items=[],
        )

    entity_f1_avg = sum(it.entity_f1["f1"] for it in items) / n
    relation_f1_avg = sum(it.relation_f1["f1"] for it in items) / n

    return EvalReport(
        method=method,
        entity_f1=entity_f1_avg,
        relation_f1=relation_f1_avg,
        n_examples=n,
        n_parse_failures=n_parse_failures,
        items=items,
    )

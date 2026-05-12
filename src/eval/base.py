from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.type import F1Metrics, Graph
from src.util import compute_f1


@dataclass(slots=True)
class ExtractionResult:
    graph: Graph | None     # None = parse failure
    latency_ms: float
    raw_output: str         # for debugging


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
    entity_f1: float          # mean across items
    relation_f1: float        # mean across items
    avg_latency_ms: float
    p95_latency_ms: float
    n_examples: int
    n_parse_failures: int
    items: list[EvalItem] = field(default_factory=list)


class Extractor(ABC):
    @abstractmethod
    def extract(self, text: str) -> ExtractionResult: ...


_EMPTY_GRAPH = Graph(entities=[], relations=[])


def run_evaluation(
    extractor: Extractor,
    test_set: list[tuple[str, Graph]],
    method: str = "extractor",
) -> EvalReport:
    items: list[EvalItem] = []
    n_parse_failures = 0

    for text, gold in test_set:
        result = extractor.extract(text)
        if result.graph is None:
            n_parse_failures += 1
            graph_for_f1 = _EMPTY_GRAPH
        else:
            graph_for_f1 = result.graph

        ent_f1, rel_f1 = compute_f1(graph_for_f1, gold)

        items.append(
            EvalItem(
                text=text,
                gold=gold,
                extraction=result,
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
            avg_latency_ms=0.0,
            p95_latency_ms=0.0,
            n_examples=0,
            n_parse_failures=0,
            items=[],
        )

    entity_f1_avg = sum(it.entity_f1["f1"] for it in items) / n
    relation_f1_avg = sum(it.relation_f1["f1"] for it in items) / n

    latencies = sorted(it.extraction.latency_ms for it in items)
    avg_latency = sum(latencies) / n
    p95_latency = latencies[min(int(n * 0.95), n - 1)]

    return EvalReport(
        method=method,
        entity_f1=entity_f1_avg,
        relation_f1=relation_f1_avg,
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        n_examples=n,
        n_parse_failures=n_parse_failures,
        items=items,
    )

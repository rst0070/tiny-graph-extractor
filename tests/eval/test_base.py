from src.eval.base import Extractor, ExtractionResult, run_evaluation
from src.type import Graph, Triplet


class FakeExtractor(Extractor):
    """Returns canned ExtractionResults, in order."""

    def __init__(self, results: list[ExtractionResult]):
        self.results = results
        self.idx = 0

    def extract(self, text: str) -> ExtractionResult:
        r = self.results[self.idx]
        self.idx += 1
        return r


def test_run_evaluation_aggregates_f1_and_latency():
    gold1 = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )
    gold2 = Graph(entities=["Microsoft"], relations=[])

    test_set = [("text 1", gold1), ("text 2", gold2)]

    fake = FakeExtractor(
        [
            # Item 1: perfect match → entity F1 = 1.0, relation F1 = 1.0
            ExtractionResult(graph=gold1, latency_ms=100.0, raw_output="..."),
            # Item 2: wrong entity, no relations on either side
            #   entity F1 = 0.0 (no overlap)
            #   relation F1 = 1.0 (both empty)
            ExtractionResult(
                graph=Graph(entities=["Wrong"], relations=[]),
                latency_ms=200.0,
                raw_output="...",
            ),
        ]
    )

    report = run_evaluation(fake, test_set, method="fake")

    assert report.method == "fake"
    assert report.n_examples == 2
    assert report.n_parse_failures == 0
    assert report.entity_f1 == 0.5  # avg of 1.0 and 0.0
    assert report.relation_f1 == 1.0  # avg of 1.0 and 1.0
    assert report.avg_latency_ms == 150.0
    assert len(report.items) == 2


def test_run_evaluation_counts_parse_failures():
    gold = Graph(entities=["Apple"], relations=[])
    test_set = [("text", gold)]

    fake = FakeExtractor(
        [
            ExtractionResult(graph=None, latency_ms=100.0, raw_output="garbage"),
        ]
    )

    report = run_evaluation(fake, test_set)

    assert report.n_parse_failures == 1
    # Parse failure treated as empty graph → entity F1 = 0.0 against non-empty gold
    assert report.entity_f1 == 0.0
    # Both relations empty (gold has none, parse failure treated as empty) → 1.0
    assert report.relation_f1 == 1.0

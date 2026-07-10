from src.eval.base import (
    Extractor,
    ExtractionResult,
    load_inference,
    run_inference,
    save_inference,
    score_inference,
)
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


def test_score_inference_aggregates_f1():
    gold1 = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )
    gold2 = Graph(entities=["Microsoft"], relations=[])

    test_set = [("text 1", gold1), ("text 2", gold2)]

    fake = FakeExtractor(
        [
            # Item 1: perfect match → entity F1 = 1.0, relation F1 = 1.0
            ExtractionResult(graph=gold1, raw_output="..."),
            # Item 2: wrong entity, no relations on either side
            #   entity F1 = 0.0 (no overlap)
            #   relation F1 = 1.0 (both empty)
            ExtractionResult(
                graph=Graph(entities=["Wrong"], relations=[]),
                raw_output="...",
            ),
        ]
    )

    results = run_inference(fake, test_set)
    report = score_inference(results, method="fake")

    assert report.method == "fake"
    assert report.n_examples == 2
    assert report.n_parse_failures == 0
    assert report.entity_f1 == 0.5  # avg of 1.0 and 0.0
    assert report.relation_f1 == 1.0  # avg of 1.0 and 1.0
    assert len(report.items) == 2


def test_score_inference_counts_parse_failures():
    gold = Graph(entities=["Apple"], relations=[])
    test_set = [("text", gold)]

    fake = FakeExtractor([ExtractionResult(graph=None, raw_output="garbage")])

    results = run_inference(fake, test_set)
    report = score_inference(results)

    assert report.n_parse_failures == 1
    # Parse failure treated as empty graph → entity F1 = 0.0 against non-empty gold
    assert report.entity_f1 == 0.0
    # Both relations empty (gold has none, parse failure treated as empty) → 1.0
    assert report.relation_f1 == 1.0


def test_inference_save_load_roundtrip(tmp_path):
    gold = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Steve Jobs", relation="founded", tail="Apple")],
    )
    pred = Graph(
        entities=["Apple"],
        relations=[Triplet(head="Apple", relation="was founded by", tail="Steve Jobs")],
    )
    test_set = [("text 1", gold), ("text 2", Graph(entities=["X"], relations=[]))]

    fake = FakeExtractor(
        [
            ExtractionResult(graph=pred, raw_output="```json ...```"),
            ExtractionResult(graph=None, raw_output="garbage"),  # parse failure
        ]
    )
    results = run_inference(fake, test_set)

    path = tmp_path / "preds.jsonl"
    save_inference(results, str(path))
    loaded = load_inference(str(path))

    assert loaded == results
    # Scoring the reloaded predictions reproduces the original report.
    assert score_inference(loaded).relation_f1 == score_inference(results).relation_f1

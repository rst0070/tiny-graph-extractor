from src.eval.base import (
    Extractor,
    ExtractionResult,
    load_inference,
    run_inference,
    save_inference,
    score_inference,
)
from src.reward.type import NLIScorer
from src.type import Graph, Triplet


class FakeExtractor(Extractor):
    """Returns canned ExtractionResults, in order, recording batch sizes."""

    def __init__(self, results: list[ExtractionResult]):
        self.results = results
        self.idx = 0
        self.batch_sizes: list[int] = []

    def extract_batch(self, texts: list[str]) -> list[ExtractionResult]:
        self.batch_sizes.append(len(texts))
        out = self.results[self.idx : self.idx + len(texts)]
        self.idx += len(texts)
        return out


class FakeNLIScorer(NLIScorer):
    """Fixed-return-value fake; records calls."""

    def __init__(self, default: float = 1.0):
        self._default = default
        self.calls: list[tuple[str, str]] = []

    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        self.calls.append((premise, hypothesis))
        return self._default, 1.0 - self._default

    def score(self, premise: str, hypothesis: str) -> float:
        return self.score_yes_no(premise, hypothesis)[0]


def test_run_inference_batches_and_preserves_order():
    n = 5
    canned = [
        ExtractionResult(
            graph=Graph(entities=[str(i)], relations=[]), raw_output=str(i)
        )
        for i in range(n)
    ]
    test_set = [f"text {i}" for i in range(n)]
    fake = FakeExtractor(canned)

    results = run_inference(fake, test_set, batch_size=2)

    assert [text for text, _ in results] == test_set
    assert [extraction for _, extraction in results] == canned
    # 5 items at batch_size=2 -> chunks of 2, 2, 1.
    assert fake.batch_sizes == [2, 2, 1]


def test_extract_delegates_to_extract_batch():
    canned = ExtractionResult(graph=Graph(entities=["x"], relations=[]), raw_output="x")
    fake = FakeExtractor([canned])

    assert fake.extract("text") is canned
    assert fake.batch_sizes == [1]


def test_score_inference_populates_reward_per_item():
    pred1 = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )
    pred2 = Graph(entities=["Microsoft"], relations=[])
    test_set = ["Apple was founded by Steve Jobs.", "Microsoft exists."]

    fake = FakeExtractor(
        [
            ExtractionResult(graph=pred1, raw_output="..."),
            ExtractionResult(graph=pred2, raw_output="..."),
        ]
    )

    results = run_inference(fake, test_set)
    report = score_inference(results, nli=FakeNLIScorer(default=1.0), method="fake")

    assert report.method == "fake"
    assert report.n_examples == 2
    assert report.n_parse_failures == 0
    assert len(report.items) == 2
    for it in report.items:
        assert it.reward.total_score != -1.0
        assert it.reward.structure is not None
    # Component means are populated where at least one item scored them.
    assert report.component_means["structure"] is not None


def test_score_inference_counts_parse_failures_as_sentinel():
    test_set = ["some text"]
    fake = FakeExtractor([ExtractionResult(graph=None, raw_output="garbage")])

    results = run_inference(fake, test_set)
    report = score_inference(results, nli=FakeNLIScorer())

    assert report.n_parse_failures == 1
    # A parse failure is the reward sentinel: total -1.0, components None.
    (item,) = report.items
    assert item.reward.total_score == -1.0
    assert item.reward.structure is None
    # No item scored any component, so every component mean is None.
    assert all(v is None for v in report.component_means.values())


def test_score_inference_empty_results():
    report = score_inference([], nli=FakeNLIScorer())
    assert report.n_examples == 0
    assert all(v is None for v in report.component_means.values())


def test_inference_save_load_roundtrip(tmp_path):
    pred = Graph(
        entities=["Apple"],
        relations=[Triplet(head="Apple", relation="was founded by", tail="Steve Jobs")],
    )
    test_set = ["text 1", "text 2"]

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
    nli = FakeNLIScorer()
    assert (
        score_inference(loaded, nli=nli).component_means
        == score_inference(results, nli=nli).component_means
    )

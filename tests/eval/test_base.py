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
    """Returns canned ExtractionResults, in order."""

    def __init__(self, results: list[ExtractionResult]):
        self.results = results
        self.idx = 0

    def extract(self, text: str) -> ExtractionResult:
        r = self.results[self.idx]
        self.idx += 1
        return r


class FakeNLIScorer(NLIScorer):
    """Fixed-return-value fake; records calls."""

    def __init__(self, default: float = 1.0):
        self._default = default
        self.calls: list[tuple[str, str]] = []

    def score(self, premise: str, hypothesis: str) -> float:
        self.calls.append((premise, hypothesis))
        return self._default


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
    # mean_reward is the mean of the per-item total scores.
    expected = sum(it.reward.total_score for it in report.items) / 2
    assert report.mean_reward == expected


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
    assert report.mean_reward == -1.0


def test_score_inference_empty_results():
    report = score_inference([], nli=FakeNLIScorer())
    assert report.n_examples == 0
    assert report.mean_reward == 0.0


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
        score_inference(loaded, nli=nli).mean_reward
        == score_inference(results, nli=nli).mean_reward
    )

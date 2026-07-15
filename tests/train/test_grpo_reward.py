import pytest

from src.reward.reward import compute_reward
from src.reward.type import NLIScorer
from src.train.grpo import score_completion
from src.type import Graph, Triplet


class FakeNLIScorer(NLIScorer):
    def __init__(self, default: float = 1.0):
        self._default = default

    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        return self._default, 1.0 - self._default

    def score(self, premise: str, hypothesis: str) -> float:
        return self.score_yes_no(premise, hypothesis)[0]


def _pred() -> Graph:
    return Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )


SOURCE = "Apple was founded by Steve Jobs."


def test_score_completion_forgives_code_fences_like_eval_does():
    """A fenced completion (the SFT target format) must score identically to
    its bare-JSON equivalent -- the structure gate is for broken JSON, not
    for formatting the eval extractors would have stripped."""
    nli = FakeNLIScorer()

    fenced = score_completion(_pred().to_response(), SOURCE, nli=nli)
    bare = compute_reward(_pred().to_json(), SOURCE, nli=nli)

    assert fenced.total_score == pytest.approx(bare.total_score)
    assert fenced.structure == bare.structure


def test_score_completion_garbage_output_hits_the_sentinel():
    score = score_completion(
        "I found no relations, sorry!", SOURCE, nli=FakeNLIScorer()
    )

    assert score.total_score == -1.0
    assert score.structure is None


def test_score_completion_anchors_coverage_on_injected_relation_count():
    """The gold relation count must reach compute_reward so the model cannot
    shrink its own coverage target by under-extracting."""
    nli = FakeNLIScorer(default=1.0)

    heuristic = score_completion(_pred().to_response(), SOURCE, nli=nli)
    anchored = score_completion(
        _pred().to_response(), SOURCE, nli=nli, n_expected_relations=4
    )

    assert heuristic.relation_coverage == 1.0
    assert anchored.relation_coverage == pytest.approx(0.25)

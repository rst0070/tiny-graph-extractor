import pytest

from src.reward.reward import (
    compute_reward,
    per_triplet_nli_scores,
    r_entity_dedup,
    r_entity_grounding,
    r_relation_correctness,
    r_relation_coverage,
    r_relation_dedup,
    r_relation_grounding,
    r_structure,
    verbalize_triplet,
)
from src.reward.type import NLIScorer, RewardWeights
from src.type import Graph, Triplet


class FakeNLIScorer(NLIScorer):
    """Fixed-return-value fake keyed by (premise, hypothesis); records calls."""

    def __init__(self, scores=None, default: float = 1.0):
        self._scores = scores or {}
        self._default = default
        self.calls: list[tuple[str, str]] = []

    def score(self, premise: str, hypothesis: str) -> float:
        self.calls.append((premise, hypothesis))
        return self._scores.get((premise, hypothesis), self._default)


# --- r_structure ---


def test_structure_valid_json_returns_graph_and_full_score():
    graph = Graph(entities=["A", "B"], relations=[Triplet("A", "r", "B")])
    assert r_structure(graph.to_json()) == (graph, 1.0)


def test_structure_malformed_or_missing_field_json_returns_sentinel():
    assert r_structure("not json at all") == (None, -1.0)
    assert r_structure("{broken") == (None, -1.0)
    assert r_structure("") == (None, -1.0)
    assert r_structure('{"entities": "not a list", "relations": []}') == (None, -1.0)
    assert r_structure('{"entities": [], "relations": [{"head": "A"}]}') == (
        None,
        -1.0,
    )


def test_structure_scores_fraction_of_well_formed_relations():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "relates_to", "A"),  # head == tail
            Triplet("A", "", "B"),  # empty relation
            Triplet("C", "relates_to", "D"),  # well-formed
        ],
    )
    graph, score = r_structure(pred.to_json())
    assert graph == pred
    assert score == pytest.approx(1 / 3)


def test_structure_empty_relations_is_vacuous_full_score():
    pred = Graph(entities=["A"], relations=[])
    assert r_structure(pred.to_json()) == (pred, 1.0)


# --- r_entity_dedup ---


def test_entity_dedup_detects_normalized_duplicates():
    pred = Graph(entities=["Apple", " apple ", "Google"], relations=[])
    assert r_entity_dedup(pred) == pytest.approx(2 / 3)


def test_entity_dedup_no_duplicates_scores_one():
    pred = Graph(entities=["Apple", "Google"], relations=[])
    assert r_entity_dedup(pred) == 1.0


def test_entity_dedup_vacuous_on_empty_entities():
    assert r_entity_dedup(Graph(entities=[], relations=[])) == 1.0


# --- r_relation_dedup ---


def test_relation_dedup_detects_exact_normalized_duplicates():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "relates_to", "B"),
            Triplet("a", "  relates_to", "b "),  # duplicate after normalization
            Triplet("C", "relates_to", "D"),
        ],
    )
    assert r_relation_dedup(pred) == pytest.approx(2 / 3)


def test_relation_dedup_no_duplicates_scores_one():
    pred = Graph(
        entities=[],
        relations=[Triplet("A", "r", "B"), Triplet("C", "r", "D")],
    )
    assert r_relation_dedup(pred) == 1.0


def test_relation_dedup_vacuous_on_empty_relations():
    assert r_relation_dedup(Graph(entities=[], relations=[])) == 1.0


# --- r_entity_grounding ---


def test_entity_grounding_full_when_all_entities_in_source():
    pred = Graph(entities=["Apple", "Steve Jobs"], relations=[])
    source = "Apple was founded by Steve Jobs in 1976."
    assert r_entity_grounding(pred, source) == 1.0


def test_entity_grounding_partial_when_one_entity_not_in_source():
    pred = Graph(entities=["Apple", "Google"], relations=[])
    source = "Apple was founded by Steve Jobs."
    assert r_entity_grounding(pred, source) == 0.5


def test_entity_grounding_is_case_and_whitespace_insensitive():
    pred = Graph(entities=["apple", "steve   jobs"], relations=[])
    source = "APPLE was founded by Steve Jobs."
    assert r_entity_grounding(pred, source) == 1.0


def test_entity_grounding_vacuous_on_empty_entities():
    assert r_entity_grounding(Graph(entities=[], relations=[]), "some text") == 1.0


# --- r_relation_grounding ---


def test_relation_grounding_full_when_endpoints_in_entities():
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )
    assert r_relation_grounding(pred) == 1.0


def test_relation_grounding_partial_when_endpoint_missing_from_entities():
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[
            Triplet("Apple", "founded_by", "Steve Jobs"),
            Triplet("Google", "founded_by", "Larry Page"),
        ],
    )
    assert r_relation_grounding(pred) == 0.5


def test_relation_grounding_requires_exact_string_equality():
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("apple", "founded_by", "Steve Jobs")],  # case differs
    )
    assert r_relation_grounding(pred) == 0.0


def test_relation_grounding_zero_when_entities_empty_but_relations_exist():
    """Closes the empty-entities dodge: relations cannot be grounded in an
    empty entity list, so emitting no entities does not ace the entity checks."""
    pred = Graph(entities=[], relations=[Triplet("A", "r", "B")])
    assert r_relation_grounding(pred) == 0.0


def test_relation_grounding_vacuous_on_empty_relations():
    assert r_relation_grounding(Graph(entities=["A"], relations=[])) == 1.0


# --- per_triplet_nli_scores / r_relation_correctness ---


def test_nli_scores_pass_verbalized_triplet_as_hypothesis():
    triplet = Triplet("Apple", "founded_by", "Steve Jobs")
    pred = Graph(entities=[], relations=[triplet])
    nli = FakeNLIScorer(default=0.8)

    scores = per_triplet_nli_scores(pred, "source text", nli)

    assert scores == [0.8]
    assert nli.calls == [("source text", verbalize_triplet(triplet))]


def test_correctness_is_fraction_clearing_threshold():
    t1, t2 = Triplet("A", "r", "B"), Triplet("C", "r", "D")
    pred = Graph(entities=[], relations=[t1, t2])
    nli = FakeNLIScorer(
        scores={
            ("source", verbalize_triplet(t1)): 0.9,
            ("source", verbalize_triplet(t2)): 0.1,
        }
    )
    weights = RewardWeights(accept_threshold=0.5)
    scores = per_triplet_nli_scores(pred, "source", nli)
    assert r_relation_correctness(scores, weights) == 0.5


def test_correctness_is_binary_per_relation_not_a_mean():
    """No gradient toward inflating the NLI score: 0.6 and 0.99 count the
    same, 0.45 and 0.49 count the same."""
    weights = RewardWeights(accept_threshold=0.5)
    assert r_relation_correctness([0.6, 0.99], weights) == 1.0
    assert r_relation_correctness([0.45, 0.49], weights) == 0.0


def test_correctness_empty_is_zero_not_vacuous_one():
    assert r_relation_correctness([], RewardWeights()) == 0.0


# --- r_relation_coverage ---


def _graph_of(n: int) -> Graph:
    """n distinct well-formed relations."""
    return Graph(
        entities=[],
        relations=[Triplet(f"H{i}", "r", f"T{i}") for i in range(n)],
    )


def test_coverage_is_accepted_over_expected():
    weights = RewardWeights(accept_threshold=0.5)
    assert r_relation_coverage(_graph_of(2), [0.9, 0.9], 4, weights) == 0.5


def test_coverage_saturates_at_expected_count():
    weights = RewardWeights(accept_threshold=0.5)
    # Expected is a minimum, not an exact target: extras pay nothing but
    # cost nothing.
    assert r_relation_coverage(_graph_of(3), [0.9, 0.9, 0.9], 2, weights) == 1.0


def test_coverage_excludes_below_threshold_scores():
    weights = RewardWeights(accept_threshold=0.5)
    assert r_relation_coverage(_graph_of(2), [0.9, 0.1], 2, weights) == 0.5


def test_coverage_counts_unique_triplets_so_duplicates_cannot_fill_target():
    weights = RewardWeights(accept_threshold=0.5)
    dup = Graph(
        entities=[],
        relations=[
            Triplet("A", "r", "B"),
            Triplet(" a", "R", "b "),  # duplicate after normalization
            Triplet("A", "r", "B"),
        ],
    )
    assert r_relation_coverage(dup, [0.9, 0.9, 0.9], 3, weights) == pytest.approx(1 / 3)


def test_coverage_zero_expected_is_vacuous_one():
    # Some sources genuinely contain no relations (e.g. bare headlines);
    # junk emitted anyway is charged by correctness, not coverage.
    weights = RewardWeights(accept_threshold=0.5)
    assert r_relation_coverage(_graph_of(0), [], 0, weights) == 1.0
    assert r_relation_coverage(_graph_of(2), [0.9, 0.9], 0, weights) == 1.0


def test_coverage_empty_prediction_is_zero_when_relations_expected():
    assert r_relation_coverage(_graph_of(0), [], 3, RewardWeights()) == 0.0


# --- compute_reward: end-to-end ---


def test_compute_reward_returns_sentinel_on_malformed_json():
    nli = FakeNLIScorer()
    for text in ("not json at all", "{broken", ""):
        score = compute_reward(text, "source", nli=nli)
        assert score.total_score == -1.0
        # No component is computed once the structure gate blocks.
        assert score.structure is None
        assert score.entity_dedup is None
        assert score.relation_dedup is None
        assert score.entity_grounding is None
        assert score.relation_grounding is None
        assert score.relation_correctness is None
        assert score.relation_coverage is None


def test_compute_reward_populates_every_component_on_success():
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )
    nli = FakeNLIScorer(default=0.9)

    score = compute_reward(pred.to_json(), "Apple founded_by Steve Jobs", nli=nli)

    for component in (
        score.structure,
        score.entity_dedup,
        score.relation_dedup,
        score.entity_grounding,
        score.relation_grounding,
        score.relation_correctness,
        score.relation_coverage,
    ):
        assert component is not None
        assert 0.0 <= component <= 1.0


def test_compute_reward_full_weighted_sum_with_known_components():
    weights = RewardWeights(
        w_structure=0.10,
        w_entity_dedup=0.10,
        w_relation_dedup=0.10,
        w_entity_grounding=0.10,
        w_relation_grounding=0.10,
        w_relation_correctness=0.35,
        w_relation_coverage=0.15,
        accept_threshold=0.5,
    )
    # 2 predicted entities -> coverage target clamps to 1, met by the one relation.
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )
    source = "Apple was founded by Steve Jobs."
    nli = FakeNLIScorer(default=1.0)

    score = compute_reward(pred.to_json(), source, nli=nli, weights=weights)

    # Every component is 1.0, so the reward is the sum of the weights.
    assert score.total_score == pytest.approx(1.0)


def test_compute_reward_scores_nli_once_per_triple():
    """Correctness and coverage share one NLI pass -- no duplicate model calls."""
    pred = Graph(
        entities=["A", "B", "C"],
        relations=[Triplet("A", "r", "B"), Triplet("B", "r", "C")],
    )
    nli = FakeNLIScorer(default=0.9)

    compute_reward(pred.to_json(), "source", nli=nli)

    assert len(nli.calls) == 2


def test_compute_reward_stays_in_unit_range_for_valid_output():
    """Guards are gone: worst valid output bottoms out at 0.0, not negative."""
    pred = Graph(
        entities=[],
        relations=[Triplet("X", "", "X"), Triplet("X", "", "X")],
    )
    nli = FakeNLIScorer(default=0.0)

    score = compute_reward(pred.to_json(), "unrelated source", nli=nli)

    assert 0.0 <= score.total_score <= 1.0


def test_compute_reward_penalizes_single_triple_collapse():
    """A one-safe-triple extraction must score below a multi-triple one that is
    equally clean -- coverage is the anti-collapse counterweight. The target is
    the gold relation count, so shrinking the output does not shrink the
    target."""
    source = "Apple was founded by Steve Jobs. Apple is headquartered in Cupertino."
    one = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded by", "Steve Jobs")],
    )
    three = Graph(
        entities=["Apple", "Steve Jobs", "Cupertino"],
        relations=[
            Triplet("Apple", "founded by", "Steve Jobs"),
            Triplet("Apple", "headquartered in", "Cupertino"),
            Triplet("Steve Jobs", "founded", "Apple"),
        ],
    )
    nli = FakeNLIScorer(default=1.0)

    one_score = compute_reward(one.to_json(), source, nli=nli, n_expected_relations=3)
    three_score = compute_reward(
        three.to_json(), source, nli=nli, n_expected_relations=3
    )
    assert one_score.total_score < three_score.total_score


def test_compute_reward_injected_relation_count_blocks_under_extraction():
    """Without injection an entity heuristic sets the target, so a coherently
    shrunk graph aces coverage; the gold relation count blocks that."""
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )
    source = "Apple was founded by Steve Jobs."
    nli = FakeNLIScorer(default=1.0)

    fallback = compute_reward(pred.to_json(), source, nli=nli)
    anchored = compute_reward(pred.to_json(), source, nli=nli, n_expected_relations=4)

    assert fallback.relation_coverage == 1.0  # heuristic: target = max(2-1, 1) = 1
    assert anchored.relation_coverage == 0.25  # injected gold count: target = 4


def test_reward_weights_reject_legacy_field_names():
    """A stale config from before the reward simplification must fail loudly,
    not silently keep new defaults while ignoring the old fields."""
    with pytest.raises(Exception, match="l1_weight"):
        RewardWeights(l1_weight=0.5)
    # Retired when the target became entity-count-derived (issue #18).
    with pytest.raises(Exception, match="coverage_target"):
        RewardWeights(coverage_target=3)

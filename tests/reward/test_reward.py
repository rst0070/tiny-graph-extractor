import pytest

from src.reward.reward import (
    anti_gaming_guards,
    compute_reward,
    l0_schema_gate,
    l1_penalties,
    l2_coverage,
    l2_faithfulness,
    verbalize_triplet,
)
from src.reward.type import RewardWeights
from src.type import Graph, Triplet


class FakeNLIScorer:
    """Fixed-return-value fake keyed by (premise, hypothesis); records calls."""

    def __init__(self, scores=None, default: float = 1.0):
        self._scores = scores or {}
        self._default = default
        self.calls: list[tuple[str, str]] = []

    def score(self, premise: str, hypothesis: str) -> float:
        self.calls.append((premise, hypothesis))
        return self._scores.get((premise, hypothesis), self._default)


# --- L0: schema gate ---


def test_l0_schema_gate_valid_json_returns_graph():
    graph = Graph(entities=["A"], relations=[])
    assert l0_schema_gate(graph.to_json()) == graph


def test_l0_schema_gate_malformed_or_missing_field_json_returns_none():
    assert l0_schema_gate("not json at all") is None
    assert l0_schema_gate("{broken") is None
    assert l0_schema_gate("") is None
    assert l0_schema_gate('{"entities": "not a list", "relations": []}') is None
    assert l0_schema_gate('{"entities": [], "relations": [{"head": "A"}]}') is None


# --- L1: grounding ---


def test_grounding_full_when_head_and_tail_in_source():
    pred = Graph(entities=[], relations=[Triplet("Apple", "founded_by", "Steve Jobs")])
    source = "Apple was founded by Steve Jobs in 1976."
    assert l1_penalties(pred, source)["grounding"] == 1.0


def test_grounding_partial_when_one_relation_not_grounded():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("Apple", "founded_by", "Steve Jobs"),
            Triplet("Google", "founded_by", "Larry Page"),
        ],
    )
    source = "Apple was founded by Steve Jobs."
    assert l1_penalties(pred, source)["grounding"] == 0.5


def test_grounding_is_case_and_whitespace_insensitive():
    pred = Graph(
        entities=[], relations=[Triplet("apple", "founded_by", "steve   jobs")]
    )
    source = "APPLE was founded by Steve Jobs."
    assert l1_penalties(pred, source)["grounding"] == 1.0


def test_grounding_vacuous_true_on_empty_graph():
    pred = Graph(entities=[], relations=[])
    assert l1_penalties(pred, "some text")["grounding"] == 1.0


# --- L1: atomicity ---


def test_atomicity_flags_conjunction_relations():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "founded and led", "B"),
            Triplet("C", "founded_by", "D"),
        ],
    )
    assert l1_penalties(pred, "text")["atomicity"] == 0.5


def test_atomicity_flags_overlong_relation_strings():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "is the founder chief executive chairman president of", "B")
        ],
    )
    assert l1_penalties(pred, "text")["atomicity"] == 0.0


def test_atomicity_vacuous_true_on_empty_graph():
    pred = Graph(entities=[], relations=[])
    assert l1_penalties(pred, "text")["atomicity"] == 1.0


# --- L1: consistency ---


def test_consistency_flags_empty_and_self_referential_fields():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "relates_to", "A"),  # head == tail
            Triplet("A", "", "B"),  # empty relation
            Triplet("C", "relates_to", "D"),  # consistent
        ],
    )
    assert l1_penalties(pred, "text")["consistency"] == pytest.approx(1 / 3)


# --- L1: dedup ---


def test_dedup_detects_exact_normalized_duplicates():
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "relates_to", "B"),
            Triplet("a", "  relates_to", "b "),  # duplicate after normalization
            Triplet("C", "relates_to", "D"),
        ],
    )
    assert l1_penalties(pred, "text")["dedup"] == pytest.approx(2 / 3)


def test_dedup_no_duplicates_scores_one():
    pred = Graph(
        entities=[],
        relations=[Triplet("A", "r", "B"), Triplet("C", "r", "D")],
    )
    assert l1_penalties(pred, "text")["dedup"] == 1.0


# --- L2: faithfulness ---


def test_l2_faithfulness_passes_verbalized_triplet_as_hypothesis():
    triplet = Triplet("Apple", "founded_by", "Steve Jobs")
    pred = Graph(entities=[], relations=[triplet])
    nli = FakeNLIScorer(default=0.8)

    score = l2_faithfulness(pred, "source text", nli)

    assert score == 0.8
    assert nli.calls == [("source text", verbalize_triplet(triplet))]


def test_l2_faithfulness_averages_across_relations():
    t1, t2 = Triplet("A", "r", "B"), Triplet("C", "r", "D")
    pred = Graph(entities=[], relations=[t1, t2])
    nli = FakeNLIScorer(
        scores={
            ("source", verbalize_triplet(t1)): 1.0,
            ("source", verbalize_triplet(t2)): 0.0,
        }
    )
    assert l2_faithfulness(pred, "source", nli) == 0.5


def test_l2_faithfulness_empty_graph_is_zero_not_vacuous_one():
    pred = Graph(entities=[], relations=[])
    assert l2_faithfulness(pred, "source", FakeNLIScorer()) == 0.0


# --- L2: coverage ---


def test_l2_coverage_saturates_at_target():
    weights = RewardWeights(
        coverage_target_triples=2, faithfulness_accept_threshold=0.5
    )
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "r", "B"),
            Triplet("C", "r", "D"),
            Triplet("E", "r", "F"),
        ],
    )
    nli = FakeNLIScorer(default=0.9)

    assert l2_coverage(pred, "source", nli, weights) == 1.0


def test_l2_coverage_excludes_below_threshold_triples():
    weights = RewardWeights(
        coverage_target_triples=2, faithfulness_accept_threshold=0.5
    )
    t1, t2 = Triplet("A", "r", "B"), Triplet("C", "r", "D")
    pred = Graph(entities=[], relations=[t1, t2])
    nli = FakeNLIScorer(
        scores={
            ("source", verbalize_triplet(t1)): 0.9,
            ("source", verbalize_triplet(t2)): 0.1,
        }
    )
    assert l2_coverage(pred, "source", nli, weights) == 0.5


def test_l2_coverage_empty_graph_is_zero():
    pred = Graph(entities=[], relations=[])
    weights = RewardWeights()
    assert l2_coverage(pred, "source", FakeNLIScorer(), weights) == 0.0


# --- Guards: anti-gaming ---


def test_anti_gaming_guards_length_cap_triggers_above_cap():
    weights = RewardWeights(length_cap=2, dedup_penalty_threshold=1.0)
    pred = Graph(
        entities=[], relations=[Triplet(str(i), "r", str(i + 1)) for i in range(4)]
    )
    assert anti_gaming_guards(pred, weights) == pytest.approx(1.0)


def test_anti_gaming_guards_no_penalty_within_limits():
    weights = RewardWeights(length_cap=10, dedup_penalty_threshold=1.0)
    pred = Graph(entities=[], relations=[Triplet("A", "r", "B")])
    assert anti_gaming_guards(pred, weights) == 0.0


def test_anti_gaming_guards_dedup_threshold_triggers():
    weights = RewardWeights(length_cap=10, dedup_penalty_threshold=0.2)
    pred = Graph(
        entities=[],
        relations=[
            Triplet("A", "r", "B"),
            Triplet("a", "r", "b"),  # duplicate
            Triplet("C", "r", "D"),
        ],
    )
    # dup_ratio = 1/3; guard penalty is the excess over the 0.2 threshold
    assert anti_gaming_guards(pred, weights) == pytest.approx(1 / 3 - 0.2)


# --- compute_reward: end-to-end ---


def test_compute_reward_returns_sentinel_on_malformed_json():
    nli = FakeNLIScorer()
    assert compute_reward("not json at all", "source", nli=nli) == -1.0
    assert compute_reward("{broken", "source", nli=nli) == -1.0
    assert compute_reward("", "source", nli=nli) == -1.0


def test_compute_reward_full_weighted_sum_with_known_components():
    weights = RewardWeights(
        l1_weight=0.3,
        l1_grounding=1.0,
        l1_atomicity=0.0,
        l1_consistency=0.0,
        l1_dedup=0.0,
        l2_faithfulness_weight=0.5,
        l2_coverage_weight=0.2,
        guard_weight=0.0,
        coverage_target_triples=1,
        faithfulness_accept_threshold=0.5,
    )
    pred = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet("Apple", "founded_by", "Steve Jobs")],
    )
    source = "Apple was founded by Steve Jobs."
    nli = FakeNLIScorer(default=1.0)

    score = compute_reward(pred.to_json(), source, nli=nli, weights=weights)

    # l1_score = 1.0 (only grounding weighted in), l2_faith = 1.0, l2_cov = 1.0, no guard
    assert score == pytest.approx(0.3 * 1.0 + 0.5 * 1.0 + 0.2 * 1.0)


def test_compute_reward_subtracts_guard_penalty():
    weights = RewardWeights(
        l1_weight=0.0,
        l2_faithfulness_weight=0.0,
        l2_coverage_weight=0.0,
        guard_weight=1.0,
        length_cap=0,
        dedup_penalty_threshold=1.0,
    )
    pred = Graph(entities=[], relations=[Triplet("A", "r", "B")])
    nli = FakeNLIScorer(default=1.0)

    # length_cap=0 -> over_cap = 1 relation, guard_weight=1.0 fully subtracted
    score = compute_reward(pred.to_json(), "source", nli=nli, weights=weights)

    assert score == pytest.approx(-1.0)

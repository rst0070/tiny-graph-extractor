import pytest

from src.reward.reward import (
    apply_confidence_score,
    compute_reward,
    r_entity_dedup,
    r_entity_grounding,
    r_relation_correctness,
    r_relation_coverage,
    r_relation_dedup,
    r_relation_grounding,
    r_structure,
    ramp_score,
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

    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        self.calls.append((premise, hypothesis))
        yes = self._scores.get((premise, hypothesis), self._default)
        return yes, 1.0 - yes

    def score(self, premise: str, hypothesis: str) -> float:
        return self.score_yes_no(premise, hypothesis)[0]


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


# --- ramp_score ---


def test_ramp_score_is_exactly_zero_and_one_at_the_edges():
    w = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert ramp_score(0.0, w) == 0.0
    assert ramp_score(0.15, w) == 0.0
    assert ramp_score(0.5, w) == 1.0
    assert ramp_score(0.97, w) == 1.0


def test_ramp_score_is_linear_between_the_edges():
    w = RewardWeights(accept_ramp_lo=0.2, accept_ramp_hi=0.6)
    assert ramp_score(0.3, w) == pytest.approx(0.25)
    assert ramp_score(0.4, w) == pytest.approx(0.5)
    assert ramp_score(0.5, w) == pytest.approx(0.75)


def test_ramp_edges_must_be_strictly_ordered():
    with pytest.raises(Exception, match="accept_ramp_lo"):
        RewardWeights(accept_ramp_lo=0.5, accept_ramp_hi=0.5)
    with pytest.raises(Exception, match="accept_ramp_lo"):
        RewardWeights(accept_ramp_lo=0.6, accept_ramp_hi=0.3)


# --- apply_confidence_score / r_relation_correctness ---


def _scored_graph(confidences: list[float]) -> Graph:
    """Distinct well-formed relations carrying pre-set confidences."""
    return Graph(
        entities=[],
        relations=[
            Triplet(f"H{i}", "r", f"T{i}", confidence=c)
            for i, c in enumerate(confidences)
        ],
    )


def test_confidence_is_nli_score_of_verbalized_triplet():
    triplet = Triplet("Apple", "founded_by", "Steve Jobs")
    pred = Graph(entities=[], relations=[triplet])
    nli = FakeNLIScorer(default=0.8)

    scored = apply_confidence_score(pred, "source text", nli)

    assert [r.confidence for r in scored.relations] == [0.8]
    assert nli.calls == [("source text", verbalize_triplet(triplet))]


def test_apply_confidence_returns_new_graph_and_does_not_mutate_input():
    pred = Graph(entities=["A"], relations=[Triplet("A", "r", "B")])

    scored = apply_confidence_score(pred, "src", FakeNLIScorer(default=0.7))

    assert pred.relations[0].confidence is None
    assert scored.relations[0].confidence == 0.7


def test_relation_components_reject_unscored_relations():
    """A missing confidence is a programming error (the scoring pass was
    skipped), not a zero score."""
    pred = Graph(entities=[], relations=[Triplet("A", "r", "B")])
    with pytest.raises(ValueError, match="confidence"):
        r_relation_correctness(pred, RewardWeights())
    with pytest.raises(ValueError, match="confidence"):
        r_relation_coverage(pred, 2, RewardWeights())


def test_correctness_is_mean_of_ramped_confidences():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    # 0.1 -> 0.0, 0.325 -> 0.5, 0.9 -> 1.0
    assert r_relation_correctness(
        _scored_graph([0.1, 0.325, 0.9]), weights
    ) == pytest.approx(0.5)


def test_correctness_saturates_above_the_upper_edge():
    """No gradient toward inflating an already-confident NLI score: everything
    at or above accept_ramp_hi earns exactly 1."""
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_correctness(_scored_graph([0.5, 0.99]), weights) == 1.0
    assert r_relation_correctness(_scored_graph([0.6, 0.7]), weights) == 1.0


def test_correctness_is_zero_at_or_below_the_lower_edge():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_correctness(_scored_graph([0.05, 0.15]), weights) == 0.0


def test_correctness_empty_is_zero_not_vacuous_one():
    assert r_relation_correctness(_scored_graph([]), RewardWeights()) == 0.0


# --- apply_confidence_score: conjunction-split group scoring ---


def _confidences(scored: Graph) -> list[float]:
    return [r.confidence for r in scored.relations]


def test_shared_relation_tail_group_scores_coordinated_heads():
    """Style-rule-3 head splits are re-verbalized as one coordinated sentence
    and members inherit it via max(individual, group)."""
    source = "Chloe Kelly and Hannah Hampton are up against Luke Littler."
    t1 = Triplet("Chloe Kelly", "are up against", "Luke Littler")
    t2 = Triplet("Hannah Hampton", "are up against", "Luke Littler")
    pred = Graph(entities=[], relations=[t1, t2])
    coordinated = "Chloe Kelly and Hannah Hampton are up against Luke Littler"
    nli = FakeNLIScorer(
        scores={
            (source, verbalize_triplet(t1)): 0.08,
            (source, verbalize_triplet(t2)): 0.10,
            (source, coordinated): 0.9,
        },
        default=0.0,  # a mis-built coordinated hypothesis would score 0 and fail
    )

    scored = apply_confidence_score(pred, source, nli)

    assert _confidences(scored) == [0.9, 0.9]
    assert (source, coordinated) in nli.calls


def test_shared_head_relation_group_scores_coordinated_tails():
    """Apposition splits (same head and relation, different tails) coordinate
    the tail slot."""
    source = "The first flight took place in Kitty Hawk, North Carolina."
    t1 = Triplet("first flight", "took place in", "Kitty Hawk")
    t2 = Triplet("first flight", "took place in", "North Carolina")
    pred = Graph(entities=[], relations=[t1, t2])
    coordinated = "first flight took place in Kitty Hawk and North Carolina"
    nli = FakeNLIScorer(
        scores={
            (source, verbalize_triplet(t1)): 0.09,
            (source, verbalize_triplet(t2)): 0.11,
            (source, coordinated): 0.85,
        },
        default=0.0,
    )

    assert _confidences(apply_confidence_score(pred, source, nli)) == [0.85, 0.85]


def test_group_of_three_coordinates_with_oxford_comma():
    relations = [Triplet(h, "are up against", "T") for h in ("A", "B", "C")]
    pred = Graph(entities=[], relations=relations)
    coordinated = "A, B, and C are up against T"
    nli = FakeNLIScorer(scores={("src", coordinated): 0.9}, default=0.1)

    assert _confidences(apply_confidence_score(pred, "src", nli)) == [0.9, 0.9, 0.9]


def test_low_group_score_never_lowers_an_individual_score():
    """A hallucinated member makes the coordinated sentence false; the group
    score drops and everyone keeps their own individual score -- the
    hallucination cannot piggyback, the true member is not dragged down."""
    source = "Chloe Kelly is up against Luke Littler."
    true_t = Triplet("Chloe Kelly", "is up against", "Luke Littler")
    fake_t = Triplet("Bogus Person", "is up against", "Luke Littler")
    pred = Graph(entities=[], relations=[true_t, fake_t])
    coordinated = "Chloe Kelly and Bogus Person is up against Luke Littler"
    nli = FakeNLIScorer(
        scores={
            (source, verbalize_triplet(true_t)): 0.9,
            (source, verbalize_triplet(fake_t)): 0.05,
            (source, coordinated): 0.1,
        },
        default=0.0,
    )

    assert _confidences(apply_confidence_score(pred, source, nli)) == [0.9, 0.1]


def test_triplet_in_both_group_kinds_takes_the_best_group_score():
    ab = Triplet("A", "r", "T")  # in a head group with bt and a tail group with au
    bt = Triplet("B", "r", "T")
    au = Triplet("A", "r", "U")
    pred = Graph(entities=[], relations=[ab, bt, au])
    nli = FakeNLIScorer(
        scores={
            ("src", "A and B r T"): 0.4,  # head group
            ("src", "A r T and U"): 0.7,  # tail group
        },
        default=0.1,
    )

    scores = _confidences(apply_confidence_score(pred, "src", nli))

    assert scores[0] == 0.7  # max over both groups
    assert scores[1] == 0.4
    assert scores[2] == 0.7


def test_duplicate_varying_entities_do_not_form_a_group():
    """Two normalized-identical triplets are a dedup problem, not a split."""
    pred = Graph(
        entities=[],
        relations=[Triplet("A", "r", "B"), Triplet(" a ", "r", "b")],
    )
    nli = FakeNLIScorer(default=0.3)

    scored = apply_confidence_score(pred, "src", nli)

    assert _confidences(scored) == [0.3, 0.3]
    assert len(nli.calls) == 2  # no group call


def test_unrelated_triplets_score_identically_to_individual_scoring():
    """Regression guard: predictions with no split groups are byte-identical
    to the pre-grouping behavior, one NLI call per triplet."""
    pred = Graph(
        entities=[],
        relations=[Triplet("A", "r1", "B"), Triplet("C", "r2", "D")],
    )
    nli = FakeNLIScorer(default=0.6)

    scored = apply_confidence_score(pred, "src", nli)

    assert _confidences(scored) == [0.6, 0.6]
    assert nli.calls == [
        ("src", "A r1 B"),
        ("src", "C r2 D"),
    ]


# --- r_relation_coverage ---


def test_coverage_is_ramped_credit_over_expected():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_coverage(_scored_graph([0.9, 0.9]), 4, weights) == 0.5


def test_coverage_saturates_at_expected_count():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_coverage(_scored_graph([0.9, 0.9, 0.9]), 2, weights) == 1.0


def test_coverage_gives_zero_credit_at_or_below_the_lower_edge():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_coverage(_scored_graph([0.9, 0.1]), 2, weights) == 0.5


def test_coverage_gives_fractional_credit_for_borderline_scores():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    # 0.325 ramps to 0.5, 0.9 to 1.0 -> (0.5 + 1.0) / 2
    assert r_relation_coverage(
        _scored_graph([0.325, 0.9]), 2, weights
    ) == pytest.approx(0.75)


def test_coverage_counts_unique_triplets_so_duplicates_cannot_fill_target():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    dup = Graph(
        entities=[],
        relations=[
            Triplet("A", "r", "B", confidence=0.9),
            Triplet(" a", "R", "b ", confidence=0.9),  # duplicate after normalization
            Triplet("A", "r", "B", confidence=0.9),
        ],
    )
    assert r_relation_coverage(dup, 3, weights) == pytest.approx(1 / 3)


def test_coverage_duplicates_count_once_at_their_best_score():
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    dup = Graph(
        entities=[],
        relations=[
            Triplet("A", "r", "B", confidence=0.2),
            Triplet("a", "r", "b", confidence=0.9),
        ],
    )
    # Best of ramp(0.2) and ramp(0.9) = 1.0, counted once against target 2.
    assert r_relation_coverage(dup, 2, weights) == 0.5


def test_coverage_zero_expected_is_vacuous_one():
    # Some sources genuinely contain no relations (e.g. bare headlines).
    weights = RewardWeights(accept_ramp_lo=0.15, accept_ramp_hi=0.5)
    assert r_relation_coverage(_scored_graph([]), 0, weights) == 1.0
    assert r_relation_coverage(_scored_graph([0.9, 0.9]), 0, weights) == 1.0


def test_coverage_empty_prediction_is_zero_when_relations_expected():
    assert r_relation_coverage(_scored_graph([]), 3, RewardWeights()) == 0.0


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
        accept_ramp_lo=0.15,
        accept_ramp_hi=0.5,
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
    # Retired for the run-3 acceptance ramp (26.07.16 plan item 1).
    with pytest.raises(Exception, match="accept_threshold"):
        RewardWeights(accept_threshold=0.5)

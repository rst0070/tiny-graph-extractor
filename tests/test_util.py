import pytest

from src.type import Graph, Triplet
from src.util import compute_f1, extract_json, ramp


def _graph(entities, relations):
    """Tiny helper for readable test setup."""
    return Graph(
        entities=list(entities),
        relations=[Triplet(head=h, relation=r, tail=t) for (h, r, t) in relations],
    )


def test_compute_f1_full_match_returns_one():
    g = _graph(
        entities=["Apple", "Steve Jobs"],
        relations=[("Apple", "founded_by", "Steve Jobs")],
    )

    ent_f1, rel_f1 = compute_f1(g, g)

    assert ent_f1 == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert rel_f1 == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_compute_f1_no_overlap_returns_zero():
    pred = _graph(
        entities=["Apple"],
        relations=[("Apple", "founded_by", "Steve Jobs")],
    )
    gold = _graph(
        entities=["Microsoft"],
        relations=[("Microsoft", "founded_by", "Bill Gates")],
    )

    ent_f1, rel_f1 = compute_f1(pred, gold)

    assert ent_f1 == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert rel_f1 == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_compute_f1_partial_overlap_computes_correctly():
    pred = _graph(
        entities=["Apple", "Steve Jobs", "Hallucinated"],
        relations=[
            ("Apple", "founded_by", "Steve Jobs"),
            ("Apple", "ceo", "Tim Cook"),
        ],
    )
    gold = _graph(
        entities=["Apple", "Steve Jobs"],
        relations=[("Apple", "founded_by", "Steve Jobs")],
    )

    ent_f1, rel_f1 = compute_f1(pred, gold)

    # entities: 2 of 3 predicted correct, both 2 gold found
    assert ent_f1["precision"] == pytest.approx(2 / 3)
    assert ent_f1["recall"] == 1.0
    assert ent_f1["f1"] == pytest.approx(2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0))

    # relations: 1 of 2 predicted correct, 1 of 1 gold found
    assert rel_f1["precision"] == 0.5
    assert rel_f1["recall"] == 1.0
    assert rel_f1["f1"] == pytest.approx(2 / 3)


def test_compute_f1_empty_predicted_and_empty_gold_is_one():
    empty = _graph(entities=[], relations=[])

    ent_f1, rel_f1 = compute_f1(empty, empty)

    assert ent_f1 == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert rel_f1 == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_extract_json_plain_passes_through_unchanged():
    raw = '{"entities": ["Apple"], "relations": []}'

    assert extract_json(raw) == raw


def test_extract_json_strips_json_tagged_markdown_fence():
    raw = '```json\n{"entities": ["Apple"], "relations": []}\n```'

    assert extract_json(raw) == '{"entities": ["Apple"], "relations": []}'


def test_extract_json_strips_untagged_markdown_fence():
    raw = '```\n{"entities": ["Apple"], "relations": []}\n```'

    assert extract_json(raw) == '{"entities": ["Apple"], "relations": []}'


def test_extract_json_ignores_chatter_around_fence():
    raw = (
        "Sure! Here is the extracted graph:\n\n"
        "```json\n"
        '{"entities": ["Apple"], "relations": []}\n'
        "```\n\n"
        "Let me know if you need anything else."
    )

    assert extract_json(raw) == '{"entities": ["Apple"], "relations": []}'


def test_ramp_is_exactly_zero_and_one_at_the_edges():
    assert ramp(0.0, 0.15, 0.5) == 0.0
    assert ramp(0.15, 0.15, 0.5) == 0.0
    assert ramp(0.5, 0.15, 0.5) == 1.0
    assert ramp(0.97, 0.15, 0.5) == 1.0


def test_ramp_is_linear_between_the_edges():
    assert ramp(0.3, 0.2, 0.6) == pytest.approx(0.25)
    assert ramp(0.4, 0.2, 0.6) == pytest.approx(0.5)
    assert ramp(0.5, 0.2, 0.6) == pytest.approx(0.75)

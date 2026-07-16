import pytest

from src.type import Graph, Triplet
from src.util import extract_json


def test_triplet_is_value_equal_and_hashable():
    a = Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")
    b = Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")
    c = Triplet(head="Microsoft", relation="founded_by", tail="Bill Gates")

    assert a == b
    s = {a, b, c}
    assert len(s) == 2


def test_triplet_confidence_score_returns_value_or_raises_when_unscored():
    scored = Triplet(head="A", relation="r", tail="B", confidence=0.9)
    assert scored.confidence_score == 0.9

    with pytest.raises(ValueError, match="confidence"):
        _ = Triplet(head="A", relation="r", tail="B").confidence_score


def test_triplet_confidence_is_excluded_from_equality_and_hash():
    """Set-based matching (F1, dedup) must treat a scored triplet and its
    unscored twin as the same triplet."""
    scored = Triplet(head="A", relation="r", tail="B", confidence=0.9)
    unscored = Triplet(head="A", relation="r", tail="B")

    assert scored == unscored
    assert scored in {unscored}
    assert len({scored, unscored}) == 1


def test_triplet_confidence_is_never_serialized():
    g = Graph(
        entities=["A", "B"],
        relations=[Triplet(head="A", relation="r", tail="B", confidence=0.9)],
    )
    assert "confidence" not in g.to_json()
    assert "confidence" not in g.to_response()


def test_graph_from_rebel_parses_single_triplet():
    rebel = "<triplet> Apple <subj> Steve Jobs <obj> founded by"
    g = Graph.from_rebel(rebel)

    assert g.relations == [
        Triplet(head="Apple", relation="founded by", tail="Steve Jobs")
    ]
    assert g.entities == ["Apple", "Steve Jobs"]  # sorted, deduped


def test_graph_from_json_parses_valid_payload():
    payload = (
        '{"entities": ["Apple", "Steve Jobs"], '
        '"relations": [{"head": "Apple", "relation": "founded_by", "tail": "Steve Jobs"}]}'
    )
    g = Graph.from_json(payload)

    assert g is not None
    assert g.entities == ["Apple", "Steve Jobs"]
    assert g.relations == [
        Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")
    ]


def test_graph_from_json_returns_none_on_malformed_json():
    assert Graph.from_json("not json at all") is None
    assert Graph.from_json("{broken") is None
    assert Graph.from_json("") is None


def test_graph_from_json_returns_none_on_missing_keys():
    assert Graph.from_json('{"entities": ["Apple"]}') is None  # missing relations
    assert Graph.from_json('{"relations": []}') is None  # missing entities
    assert Graph.from_json("{}") is None


def test_graph_from_json_returns_none_on_wrong_types():
    # entities not a list
    assert Graph.from_json('{"entities": "Apple", "relations": []}') is None
    # relation item missing a key
    assert (
        Graph.from_json('{"entities": [], "relations": [{"head": "A", "tail": "B"}]}')
        is None
    )
    # relations not iterable of dicts
    assert Graph.from_json('{"entities": [], "relations": "nope"}') is None


def test_graph_to_json_roundtrips_through_from_json():
    original = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )

    parsed = Graph.from_json(original.to_json())

    assert parsed == original


def test_graph_to_response_format():
    """to_response wraps indented JSON in a ```json fenced code block and
    round-trips through extract_json + Graph.from_json without loss.
    """
    original = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )

    rendered = original.to_response()

    assert rendered.startswith("```json\n")
    assert rendered.endswith("\n```")
    # Indented form (the design pinned indent=4)
    assert '\n    "entities":' in rendered
    # Entities-first key order
    assert rendered.index('"entities"') < rendered.index('"relations"')

    parsed = Graph.from_json(extract_json(rendered))
    assert parsed == original

from src.type import Graph, Triplet


def test_triplet_is_value_equal_and_hashable():
    a = Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")
    b = Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")
    c = Triplet(head="Microsoft", relation="founded_by", tail="Bill Gates")

    assert a == b
    s = {a, b, c}
    assert len(s) == 2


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
    assert (
        Graph.from_json('{"relations": []}') is None
    )  # missing entities
    assert Graph.from_json("{}") is None


def test_graph_from_json_returns_none_on_wrong_types():
    # entities not a list
    assert Graph.from_json('{"entities": "Apple", "relations": []}') is None
    # relation item missing a key
    assert (
        Graph.from_json(
            '{"entities": [], "relations": [{"head": "A", "tail": "B"}]}'
        )
        is None
    )
    # relations not iterable of dicts
    assert (
        Graph.from_json('{"entities": [], "relations": "nope"}') is None
    )


def test_graph_to_json_roundtrips_through_from_json():
    original = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )

    parsed = Graph.from_json(original.to_json())

    assert parsed == original

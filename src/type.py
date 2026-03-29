from typing import TypedDict, List

class Triplet(TypedDict):
    """
    Triplet shows
    """
    head: str
    relation: str
    tail: str

class Graph(TypedDict):
    entities: List[str]
    triplets: List[Triplet]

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


class RebelDatasetItem(TypedDict):
    """
    Example:
    {
      "id": "123",
      "title": "The Playtones",
      "context": (
        "The Playtones is a Swedish 1950s "rock n roll"
        "band formed in 2008 in Kallinge ."
      ),
      "triplets": (
        "<triplet> The Playtones <subj> Swedish "
        "<obj> country of origin <subj> rock n roll "
        "<obj> genre <subj> 2008 <obj> inception "
        "<subj> Kallinge <obj> location of formation "
        "<triplet> rock n roll <subj> 1950 <obj> start time"
      ),
    }
    """
    id: str
    title: str
    context: str
    triplets: str

    def parse_triplets(self) -> List[Triplet]:
        parsed = []
        head, tail, relation = "", "", ""
        current = "x"

        for token in self.triplets.strip().split():
            if token == "<triplet>":
                if relation != "":
                    parsed.append(Triplet(
                        head=head.strip(),
                        relation=relation.strip(),
                        tail=tail.strip(),
                    ))
                current, head, relation, tail = "t", "", "", ""
            elif token == "<subj>":
                if relation != "":
                    parsed.append(Triplet(
                        head=head.strip(),
                        relation=relation.strip(),
                        tail=tail.strip(),
                    ))
                current, tail = "s", ""
            elif token == "<obj>":
                current, relation = "o", ""
            else:
                if current == "t":
                    head += " " + token
                elif current == "s":
                    tail += " " + token
                elif current == "o":
                    relation += " " + token

        if head and relation and tail:
            parsed.append(Triplet(
                head=head.strip(),
                relation=relation.strip(),
                tail=tail.strip(),
            ))
        return parsed
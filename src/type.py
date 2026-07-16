import json
from dataclasses import dataclass, field
from typing import TypedDict


@dataclass(frozen=True, slots=True)
class Triplet:
    head: str
    relation: str
    tail: str

    # NLI entailment probability against the source text, set by
    # reward.apply_confidence_score; compare=False keeps equality/hashing
    # purely structural so scored and unscored triplets match in set-based
    # F1 and dedup. Never serialized.
    confidence: float | None = field(default=None, compare=False)

    @property
    def confidence_score(self) -> float:
        """Confidence with the unscored case rejected: None means the scoring
        pass was skipped -- a programming error, not a zero score."""
        if self.confidence is None:
            raise ValueError(
                f"relation has no confidence: {self.head} -- {self.relation} -> {self.tail}"
            )
        return self.confidence


@dataclass(slots=True)
class Graph:
    entities: list[str]
    relations: list[Triplet]

    @classmethod
    def from_rebel(cls, rebel_str: str) -> "Graph":
        relations: list[Triplet] = []
        head, tail, relation = "", "", ""
        current = "x"

        for token in rebel_str.strip().split():
            if token == "<triplet>":
                if relation != "":
                    relations.append(
                        Triplet(
                            head=head.strip(),
                            relation=relation.strip(),
                            tail=tail.strip(),
                        )
                    )
                current, head, relation, tail = "t", "", "", ""
            elif token == "<subj>":
                if relation != "":
                    relations.append(
                        Triplet(
                            head=head.strip(),
                            relation=relation.strip(),
                            tail=tail.strip(),
                        )
                    )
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
            relations.append(
                Triplet(
                    head=head.strip(),
                    relation=relation.strip(),
                    tail=tail.strip(),
                )
            )

        entities = sorted(
            set([t.head for t in relations] + [t.tail for t in relations])
        )
        return cls(entities=entities, relations=relations)

    def to_dict(self) -> dict:
        return {
            "entities": self.entities,
            "relations": [
                {"head": t.head, "relation": t.relation, "tail": t.tail}
                for t in self.relations
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def to_response(self) -> str:
        body = json.dumps(
            {
                "entities": self.entities,
                "relations": [
                    {"head": t.head, "relation": t.relation, "tail": t.tail}
                    for t in self.relations
                ],
            },
            ensure_ascii=False,
            indent=4,
        )
        return f"```json\n{body}\n```"

    @classmethod
    def from_json(cls, text: str) -> "Graph | None":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        entities = data.get("entities")
        raw_relations = data.get("relations")
        if not isinstance(entities, list) or not isinstance(raw_relations, list):
            return None
        if not all(isinstance(e, str) for e in entities):
            return None
        relations: list[Triplet] = []
        for r in raw_relations:
            if not isinstance(r, dict):
                return None
            head, relation, tail = r.get("head"), r.get("relation"), r.get("tail")
            if not (
                isinstance(head, str)
                and isinstance(relation, str)
                and isinstance(tail, str)
            ):
                return None
            relations.append(Triplet(head=head, relation=relation, tail=tail))
        return cls(entities=entities, relations=relations)


class F1Metrics(TypedDict):
    precision: float
    recall: float
    f1: float

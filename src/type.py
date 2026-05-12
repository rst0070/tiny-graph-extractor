import json
from dataclasses import dataclass
from typing import TypedDict, Optional


@dataclass(frozen=True, slots=True)
class Triplet:
    head: str
    relation: str
    tail: str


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

    def to_json(self) -> str:
        return json.dumps(
            {
                "entities": self.entities,
                "relations": [
                    {"head": t.head, "relation": t.relation, "tail": t.tail}
                    for t in self.relations
                ],
            },
            ensure_ascii=False,
        )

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
        try:
            relations = [
                Triplet(head=r["head"], relation=r["relation"], tail=r["tail"])
                for r in raw_relations
            ]
        except (KeyError, TypeError):
            return None
        return cls(entities=entities, relations=relations)


class F1Metrics(TypedDict):
    precision: float
    recall: float
    f1: float


class GRPOConfig(TypedDict, total=False):
    # Model & architecture
    model_name: str
    max_seq_length: int
    lora_rank: int
    lora_alpha: int

    # Training loop
    num_train_samples: int
    num_epochs: int
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    warmup_steps: int  # default: 50
    log_every: int  # default: 10
    save_every: int  # default: 200
    output_dir: str  # default: "./model_output"
    wandb_project: Optional[str]

    # Reward weights
    ent_precision_weight: float  # default: 0.3
    ent_recall_weight: float  # default: 0.7
    rel_precision_weight: float  # default: 0.3
    rel_recall_weight: float  # default: 0.7
    ent_score_weight: float  # default: 0.4
    rel_score_weight: float  # default: 0.6

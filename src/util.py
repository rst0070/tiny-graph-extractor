from typing import Any
from src.type import F1Metrics
import json


def compute_f1(predicted: set, gold: set) -> F1Metrics:
    """
    Compute precision, recall, F1 between predicted and gold sets.

    This is the core metric for entity/relation extraction.
    - Precision: Of what the model predicted, how much was correct?
    - Recall: Of what should have been predicted, how much did the model find?
    - F1: Harmonic mean of precision and recall
    """
    result = None
    if not predicted and not gold:
        result = F1Metrics(precision=1.0, recall=1.0, f1=1.0)
    elif not predicted or not gold:
        result = F1Metrics(precision=0.0, recall=0.0, f1=0.0)
    else:
        true_positives = predicted & gold
        precision = len(true_positives) / len(predicted) if predicted else 0
        recall = len(true_positives) / len(gold) if gold else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        result = F1Metrics(precision=precision, recall=recall, f1=f1)

    return result


def parse_model_output(output_text: str):
    """
    Parse model output JSON into entity set and relation set.
    Handles cases where the model outputs malformed JSON.
    """
    try:
        data = json.loads(output_text)
    except json.JSONDecodeError:
        # Try to extract JSON from the output (model might add extra text)
        import re

        json_match = re.search(r"\{.*\}", output_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                return set(), set()
        else:
            return set(), set()

    entities = set(data.get("entities", []))

    relations = set()
    for r in data.get("relations", []):
        if isinstance(r, dict) and all(k in r for k in ["head", "relation", "tail"]):
            relations.add((r["head"], r["relation"], r["tail"]))

    return entities, relations


def validate_graph(value: Any) -> bool:
    """
    Validate the graph structure.
    """
    try:
        assert isinstance(value, dict)
        assert "entities" in value
        assert "triplets" in value
        assert isinstance(value["entities"], list)
        assert all(isinstance(e, str) for e in value["entities"])
        assert isinstance(value["triplets"], list)
        assert all(
            isinstance(t, dict) and {"head", "relation", "tail"} <= t.keys()
            for t in value["triplets"]
        )
        return True
    except (AssertionError, TypeError):
        return False

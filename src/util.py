from src.type import F1Metrics, Graph


def _set_f1(predicted: set, gold: set) -> F1Metrics:
    """
    Precision / recall / F1 between two sets.

    - Both empty -> 1.0 (vacuously correct).
    - One empty, the other not -> 0.0 (no overlap possible).
    """
    if not predicted and not gold:
        return F1Metrics(precision=1.0, recall=1.0, f1=1.0)
    if not predicted or not gold:
        return F1Metrics(precision=0.0, recall=0.0, f1=0.0)

    true_positives = predicted & gold
    precision = len(true_positives) / len(predicted)
    recall = len(true_positives) / len(gold)
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )
    return F1Metrics(precision=precision, recall=recall, f1=f1)


def compute_f1(predicted: Graph, gold: Graph) -> tuple[F1Metrics, F1Metrics]:
    """
    Returns (entity F1, relation F1) between predicted and gold Graphs.
    """
    ent_f1 = _set_f1(set(predicted.entities), set(gold.entities))
    rel_f1 = _set_f1(set(predicted.relations), set(gold.relations))
    return ent_f1, rel_f1

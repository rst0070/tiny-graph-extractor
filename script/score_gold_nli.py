"""CLI: score every gold graph in the test set through the reward's
confidence pipeline (individual NLI + conjunction-group scoring).

Every gold relation is true by construction, so it should earn full credit
on the reward's acceptance ramp. Any gold relation whose grouped confidence
falls inside or below the ramp band [accept_ramp_lo, accept_ramp_hi] loses
r_relation_correctness and r_relation_coverage credit despite being gold.
This script reports that distribution against the run-3 joint validation
gate (docs/plan/26.07.16-grpo-3-reward-changes.md): gold mean ramped
relation_correctness >= ~0.86 and zero all-rejected items.

Output mirrors the input test set, with "yes-possibility"/"no-possibility"
(individual scores) and "grouped-confidence"/"ramped-credit" added to each
relation, and "relation-correctness" added to each item. Loads the reward's
NLI model, so run it where the model can be downloaded.
"""

import argparse
import json
import os
import statistics

from src.reward.reward import (
    DeBERTaNLIScorer,
    apply_confidence_score,
    verbalize_triplet,
)
from src.reward.type import NLIScorer, RewardWeights
from src.type import Graph, Triplet
from src.util import ramp

_DEFAULT_WEIGHTS = RewardWeights()


class CachingNLI(NLIScorer):
    """Memoizes (premise, hypothesis) pairs so the individual pass inside
    apply_confidence_score reuses the explicit score_yes_no pre-pass instead
    of paying for every NLI call twice."""

    def __init__(self, inner: NLIScorer):
        self.inner = inner
        self.cache: dict[tuple[str, str], tuple[float, float]] = {}

    def score_yes_no(self, premise: str, hypothesis: str) -> tuple[float, float]:
        key = (premise, hypothesis)
        if key not in self.cache:
            self.cache[key] = self.inner.score_yes_no(premise, hypothesis)
        return self.cache[key]

    def score(self, premise: str, hypothesis: str) -> float:
        return self.score_yes_no(premise, hypothesis)[0]


def print_summary(
    grouped: list[float],
    lifts: list[float],
    per_item: list[float],
    ramp_lo: float,
    ramp_hi: float,
) -> None:
    print(f"\n--- grouped NLI confidence over {len(grouped)} gold relations ---")
    print(f"min:    {min(grouped):.4f}")
    print(f"mean:   {statistics.mean(grouped):.4f}")
    print(f"median: {statistics.median(grouped):.4f}")
    print(f"max:    {max(grouped):.4f}")

    print("\nhistogram:")
    n_bins = 10
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        count = sum(
            1 for s in grouped if lo <= s < hi or (i == n_bins - 1 and s == 1.0)
        )
        bar = "#" * round(50 * count / len(grouped))
        print(f"  [{lo:.1f}, {hi:.1f}) {count:4d} {bar}")

    lifted = [d for d in lifts if d > 1e-6]
    if lifted:
        print(
            f"\ngrouping lifted {len(lifted)}/{len(grouped)} relations "
            f"(mean lift {statistics.mean(lifted):.4f}, max {max(lifted):.4f})"
        )
    else:
        print("\ngrouping lifted no relations above their individual score")

    credits = [ramp(s, ramp_lo, ramp_hi) for s in grouped]
    n_zero = sum(1 for c in credits if c == 0.0)
    n_full = sum(1 for c in credits if c == 1.0)
    n_partial = len(credits) - n_zero - n_full
    print(f"\nramped credit over [{ramp_lo}, {ramp_hi}]:")
    print(f"  mean:      {statistics.mean(credits):.4f}")
    print(f"  zero    (<= {ramp_lo}): {n_zero}/{len(credits)}")
    print(f"  partial (in band):  {n_partial}/{len(credits)}")
    print(f"  full    (>= {ramp_hi}):  {n_full}/{len(credits)}")

    n_all_rejected = sum(1 for c in per_item if c == 0.0)
    print(
        f"\ngold mean relation_correctness: {statistics.mean(per_item):.4f} "
        f"(gate: >= ~0.86)"
    )
    print(
        f"items with all relations rejected: {n_all_rejected}/{len(per_item)} (gate: 0)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/testset.json",
        help="Test set with gold `answer` graphs.",
    )
    parser.add_argument("--output", default="data/testset_nli_scores.json")
    parser.add_argument(
        "--device",
        default=None,
        help="Device for the NLI model (defaults to cuda if available; "
        "pass `mps` on Apple Silicon).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=4096,
        help="Max token length for the NLI model; raise it if longer source "
        "texts are being truncated.",
    )
    parser.add_argument(
        "--ramp-lo",
        type=float,
        default=_DEFAULT_WEIGHTS.accept_ramp_lo,
        help="Lower edge of the reward's acceptance ramp "
        "(RewardWeights.accept_ramp_lo).",
    )
    parser.add_argument(
        "--ramp-hi",
        type=float,
        default=_DEFAULT_WEIGHTS.accept_ramp_hi,
        help="Upper edge of the reward's acceptance ramp "
        "(RewardWeights.accept_ramp_hi).",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    n_relations = sum(len(item["answer"]["relations"]) for item in data)
    print(f"Loaded {len(data)} items / {n_relations} gold relations from {args.input}")

    nli = CachingNLI(DeBERTaNLIScorer(device=args.device, max_length=args.max_length))

    grouped_scores: list[float] = []
    lifts: list[float] = []
    per_item: list[float] = []
    rejected: list[tuple[float, float, str, str]] = []
    for i, item in enumerate(data):
        text = item["text"]
        triplets = [
            Triplet(head=rel["head"], relation=rel["relation"], tail=rel["tail"])
            for rel in item["answer"]["relations"]
        ]
        for rel, triplet in zip(item["answer"]["relations"], triplets):
            yes, no = nli.score_yes_no(text, verbalize_triplet(triplet))
            rel["yes-possibility"] = yes
            rel["no-possibility"] = no

        scored = apply_confidence_score(
            Graph(entities=item["answer"]["entities"], relations=triplets), text, nli
        )
        credits: list[float] = []
        for rel, scored_rel in zip(item["answer"]["relations"], scored.relations):
            confidence = scored_rel.confidence_score
            credit = ramp(confidence, args.ramp_lo, args.ramp_hi)
            rel["grouped-confidence"] = confidence
            rel["ramped-credit"] = credit
            grouped_scores.append(confidence)
            lifts.append(confidence - rel["yes-possibility"])
            credits.append(credit)
            if credit == 0.0:
                rejected.append(
                    (
                        confidence,
                        rel["yes-possibility"],
                        verbalize_triplet(scored_rel),
                        text,
                    )
                )
        item["relation-correctness"] = statistics.mean(credits) if credits else 0.0
        per_item.append(item["relation-correctness"])
        print(f"  [{i + 1}/{len(data)}] scored {len(triplets)} relations")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Full results saved to {args.output}")

    print_summary(grouped_scores, lifts, per_item, args.ramp_lo, args.ramp_hi)
    if rejected:
        print(f"\ngold relations with zero ramped credit (grouped <= {args.ramp_lo}):")
        for confidence, yes, hypothesis, text in sorted(rejected):
            print(f"  grouped={confidence:.4f} individual={yes:.4f}  {hypothesis!r}")
            print(f"           source: {text[:100]}...")


if __name__ == "__main__":
    main()

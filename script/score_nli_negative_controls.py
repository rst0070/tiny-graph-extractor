"""CLI: negative-control + verbalization experiment for the reward's NLI scorer.

score_gold_nli.py shows how much acceptance-ramp credit gold relations earn;
this script supplies the other half of the picture: does grouped confidence
leak ramp credit to known-false triplets? Each corrupted triplet is appended
to its item's gold relation list and scored through apply_confidence_score,
so it competes inside a coordinated group exactly as a hallucinated model
output would. Results are reported against the acceptance ramp band
[accept_ramp_lo, accept_ramp_hi] per the joint validation gate in
docs/plan/26.07.16-grpo-3-reward-changes.md: cross-item mass stays below
accept_ramp_lo + noise, mean ramped credit ~0, nothing corrupted saturates,
and grouping does not lift within-item swaps.

Two corruption types, generated from the gold relations themselves:

- cross-item: replace a triplet's tail with a tail from another item that
  does not appear in the source text -- guaranteed-false, easy negatives.
- within-item: swap tails between two relations of the same item -- every
  token is grounded in the text, so only the relational structure is wrong.
  A pessimistic upper bound on false accepts: some swaps are accidentally
  true and inspection of the output is required before reading the rate.

Expects the output of score_gold_nli.py as input (the stored yes-possibility
values are sanity-checked against recomputed scores before anything else is
measured). Loads the reward's NLI model, so run it where the model can be
downloaded.
"""

import argparse
import json
import os
import random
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

VERBALIZATIONS = {
    "plain": lambda h, r, t: f"{h} {r} {t}",
    "period": lambda h, r, t: f"{h} {r} {t}.",
    "quoted-entities": lambda h, r, t: f'"{h}" {r} "{t}"',
    "true-that": lambda h, r, t: f"it is true that {h} {r} {t}",
}
# Negatives only need the baseline and the candidate that moved gold scores;
# the other variants exist to show they do not help even on gold.
NEGATIVE_VERBALIZATIONS = ("plain", "true-that")


class CachingNLI(NLIScorer):
    """Memoizes (premise, hypothesis) pairs so rescoring an item's gold
    relation list for every injected negative only pays for hypotheses not
    already scored."""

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


def flatten(data: list[dict]) -> list[dict]:
    rows = []
    for i, item in enumerate(data):
        for rel in item["answer"]["relations"]:
            rows.append(
                {
                    "item": i,
                    "text": item["text"],
                    "head": rel["head"],
                    "relation": rel["relation"],
                    "tail": rel["tail"],
                    "yes": rel["yes-possibility"],
                }
            )
    return rows


def sanity_check(nli: NLIScorer, rows: list[dict], rng: random.Random) -> None:
    """Recomputed scores must match the stored ones, or every comparison
    against the stored gold distribution below is apples-to-oranges."""
    print("sanity: recomputing stored scores")
    for r in rng.sample(rows, 5):
        hyp = verbalize_triplet(
            Triplet(head=r["head"], relation=r["relation"], tail=r["tail"])
        )
        s = nli.score(r["text"], hyp)
        print(f"  stored={r['yes']:.4f} recomputed={s:.4f}  {hyp!r}")
        if abs(s - r["yes"]) > 1e-3:
            raise SystemExit(
                "recomputed score diverges from stored -- different model or "
                "environment; results would not be comparable"
            )


def make_cross_item(
    rows: list[dict], n: int, rng: random.Random
) -> list[tuple[dict, str]]:
    all_tails = [r["tail"] for r in rows]
    pairs = []
    for r in rng.sample(rows, n):
        while True:
            fake = rng.choice(all_tails)
            if fake != r["tail"] and fake.lower() not in r["text"].lower():
                break
        pairs.append((r, fake))
    return pairs


def make_within_item(
    rows: list[dict], n: int, rng: random.Random
) -> list[tuple[dict, str]]:
    by_item: dict[int, list[dict]] = {}
    for r in rows:
        by_item.setdefault(r["item"], []).append(r)
    multis = [v for v in by_item.values() if len(v) >= 2]
    rng.shuffle(multis)
    pairs = []
    for rels in multis:
        if len(pairs) >= n:
            break
        a, b = rng.sample(rels, 2)
        if a["tail"].lower() == b["tail"].lower() or a["tail"] == a["head"]:
            continue
        pairs.append((a, b["tail"]))
    return pairs


def score_grouped(
    nli: NLIScorer,
    data: list[dict],
    gold_by_item: dict[int, list[Triplet]],
    r: dict,
    fake: str,
) -> float:
    """Grouped confidence of the corrupted triplet when appended to its
    item's gold relation list -- the corrupted triplet shares (head,
    relation) with its gold source, so it always competes inside a
    coordinated group, the piggybacking shape the gate tests."""
    item = data[r["item"]]
    graph = Graph(
        entities=item["answer"]["entities"],
        relations=gold_by_item[r["item"]]
        + [Triplet(head=r["head"], relation=r["relation"], tail=fake)],
    )
    return apply_confidence_score(graph, r["text"], nli).relations[-1].confidence_score


def summarize(name: str, scores: list[float], ramp_lo: float, ramp_hi: float) -> None:
    n_credit = sum(1 for s in scores if s > ramp_lo)
    n_saturated = sum(1 for s in scores if s >= ramp_hi)
    mean_credit = statistics.mean(ramp(s, ramp_lo, ramp_hi) for s in scores)
    print(
        f"  {name}: n={len(scores)} mean={statistics.mean(scores):.3f} "
        f"median={statistics.median(scores):.3f} max={max(scores):.3f} "
        f">{ramp_lo}: {n_credit}/{len(scores)} "
        f">={ramp_hi}: {n_saturated}/{len(scores)} "
        f"ramped-mean={mean_credit:.3f}"
    )


def print_gate(results: dict, ramp_lo: float, ramp_hi: float) -> None:
    print(f"\n--- gate (ramp [{ramp_lo}, {ramp_hi}]) ---")
    for kind, scored in results["negatives"].items():
        grouped = [e["grouped"] for e in scored]
        credits = [e["grouped-ramped"] for e in scored]
        n_saturated = sum(1 for s in grouped if s >= ramp_hi)
        print(f"  {kind}:")
        print(
            f"    max grouped confidence: {max(grouped):.3f} "
            f"(gate: below accept_ramp_lo={ramp_lo} + noise)"
        )
        print(f"    mean ramped credit: {statistics.mean(credits):.3f} (gate: ~0)")
        print(
            f"    saturated past accept_ramp_hi: {n_saturated}/{len(grouped)} (gate: 0)"
        )
    within = results["negatives"]["within-item"]
    lifted = [e for e in within if e["grouped"] - e["plain"] > 1e-6]
    print(
        f"  within-item swaps lifted by grouping: {len(lifted)}/{len(within)} "
        f"(gate: 0, or inspect each -- some swaps are accidentally true)"
    )
    for e in lifted:
        print(
            f"    indiv={e['plain']:.3f} grouped={e['grouped']:.3f}  "
            f"{e['hypothesis']!r}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/testset_nli_scores.json",
        help="Output of score_gold_nli.py (gold relations with stored scores).",
    )
    parser.add_argument(
        "--output", default="data/exp/26.07.16/nli_negative_controls.json"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cross", type=int, default=70)
    parser.add_argument("--n-within", type=int, default=40)
    parser.add_argument(
        "--n-gold-low",
        type=int,
        default=40,
        help="Sample size of low-scoring gold (<= ramp-hi) for verbalization variants.",
    )
    parser.add_argument("--n-gold-high", type=int, default=20)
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
        "(RewardWeights.accept_ramp_hi); also the gold low/high sampling split.",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    rows = flatten(data)
    gold_by_item = {
        i: [
            Triplet(head=rel["head"], relation=rel["relation"], tail=rel["tail"])
            for rel in item["answer"]["relations"]
        ]
        for i, item in enumerate(data)
    }
    print(f"Loaded {len(data)} items / {len(rows)} gold relations from {args.input}")

    nli = CachingNLI(DeBERTaNLIScorer(device=args.device, max_length=args.max_length))
    rng = random.Random(args.seed)
    sanity_check(nli, rows, rng)

    negatives = {
        "cross-item": make_cross_item(rows, args.n_cross, rng),
        "within-item": make_within_item(rows, args.n_within, rng),
    }
    results: dict = {"negatives": {}, "gold_variants": {}}

    print("\nscoring negatives")
    for kind, pairs in negatives.items():
        scored = []
        for r, fake in pairs:
            entry = {
                "item": r["item"],
                "hypothesis": f"{r['head']} {r['relation']} {fake}",
                "gold_yes": r["yes"],
            }
            for vname in NEGATIVE_VERBALIZATIONS:
                hyp = VERBALIZATIONS[vname](r["head"], r["relation"], fake)
                entry[vname] = nli.score(r["text"], hyp)
            entry["grouped"] = score_grouped(nli, data, gold_by_item, r, fake)
            entry["grouped-ramped"] = ramp(entry["grouped"], args.ramp_lo, args.ramp_hi)
            scored.append(entry)
            print(
                f"  {kind} indiv={entry['plain']:.3f} "
                f"grouped={entry['grouped']:.3f}  {entry['hypothesis']!r}"
            )
        results["negatives"][kind] = scored

    print("\nscoring gold samples under verbalization variants")
    gold_samples = {
        "gold-low": rng.sample(
            [r for r in rows if r["yes"] <= args.ramp_hi], args.n_gold_low
        ),
        "gold-high": rng.sample(
            [r for r in rows if r["yes"] > args.ramp_hi], args.n_gold_high
        ),
    }
    for kind, sample in gold_samples.items():
        scored = []
        for r in sample:
            entry = {
                "item": r["item"],
                "hypothesis": f"{r['head']} {r['relation']} {r['tail']}",
                "stored_yes": r["yes"],
            }
            for vname, fn in VERBALIZATIONS.items():
                entry[vname] = nli.score(
                    r["text"], fn(r["head"], r["relation"], r["tail"])
                )
            scored.append(entry)
            print(f"  {kind} {entry['plain']:.3f}  {entry['hypothesis']!r}")
        results["gold_variants"][kind] = scored

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"\nFull results saved to {args.output}")

    print(f"\n--- summary (ramp [{args.ramp_lo}, {args.ramp_hi}]) ---")
    summarize(
        "gold (all, stored)", [r["yes"] for r in rows], args.ramp_lo, args.ramp_hi
    )
    for kind, scored in results["negatives"].items():
        for vname in NEGATIVE_VERBALIZATIONS:
            summarize(
                f"corrupt {kind} [{vname}]",
                [e[vname] for e in scored],
                args.ramp_lo,
                args.ramp_hi,
            )
        summarize(
            f"corrupt {kind} [grouped]",
            [e["grouped"] for e in scored],
            args.ramp_lo,
            args.ramp_hi,
        )
    for kind, scored in results["gold_variants"].items():
        for vname in VERBALIZATIONS:
            summarize(
                f"{kind} [{vname}]",
                [e[vname] for e in scored],
                args.ramp_lo,
                args.ramp_hi,
            )

    print_gate(results, args.ramp_lo, args.ramp_hi)


if __name__ == "__main__":
    main()

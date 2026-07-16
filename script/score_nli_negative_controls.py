"""CLI: negative-control + verbalization experiment for the reward's NLI scorer.

score_gold_nli.py shows the scorer's false-negative rate on gold relations;
this script supplies the other half of the picture: false-accept rates on
known-false triplets, and how both move under alternative verbalizations.
Findings are analyzed in docs/plan/26.07.15-testset-nli-gold-scores-analysis.md.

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
import random
import statistics

from src.reward.reward import DeBERTaNLIScorer, verbalize_triplet
from src.type import Triplet

VERBALIZATIONS = {
    "plain": lambda h, r, t: f"{h} {r} {t}",
    "period": lambda h, r, t: f"{h} {r} {t}.",
    "quoted-entities": lambda h, r, t: f'"{h}" {r} "{t}"',
    "true-that": lambda h, r, t: f"it is true that {h} {r} {t}",
}
# Negatives only need the baseline and the candidate that moved gold scores;
# the other variants exist to show they do not help even on gold.
NEGATIVE_VERBALIZATIONS = ("plain", "true-that")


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


def sanity_check(nli: DeBERTaNLIScorer, rows: list[dict], rng: random.Random) -> None:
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


def summarize(name: str, scores: list[float], threshold: float) -> None:
    n_above = sum(1 for s in scores if s > threshold)
    print(
        f"  {name}: n={len(scores)} mean={statistics.mean(scores):.3f} "
        f"median={statistics.median(scores):.3f} max={max(scores):.3f} "
        f">{threshold}: {n_above}/{len(scores)}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/testset_nli_scores.json",
        help="Output of score_gold_nli.py (gold relations with stored scores).",
    )
    parser.add_argument(
        "--output", default="data/exp/26.07.15/nli_negative_controls.json"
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
        help="Sample size of low-scoring gold (<= threshold) for verbalization variants.",
    )
    parser.add_argument("--n-gold-high", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    rows = flatten(data)
    print(f"Loaded {len(data)} items / {len(rows)} gold relations from {args.input}")

    nli = DeBERTaNLIScorer(device=args.device, max_length=args.max_length)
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
            scored.append(entry)
            print(f"  {kind} {entry['plain']:.3f}  {entry['hypothesis']!r}")
        results["negatives"][kind] = scored

    print("\nscoring gold samples under verbalization variants")
    gold_samples = {
        "gold-low": rng.sample(
            [r for r in rows if r["yes"] <= args.threshold], args.n_gold_low
        ),
        "gold-high": rng.sample(
            [r for r in rows if r["yes"] > args.threshold], args.n_gold_high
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

    with open(args.output, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"\nFull results saved to {args.output}")

    print(f"\n--- summary (threshold {args.threshold}) ---")
    summarize("gold (all, stored)", [r["yes"] for r in rows], args.threshold)
    for kind, scored in results["negatives"].items():
        for vname in NEGATIVE_VERBALIZATIONS:
            summarize(
                f"corrupt {kind} [{vname}]",
                [e[vname] for e in scored],
                args.threshold,
            )
    for kind, scored in results["gold_variants"].items():
        for vname in VERBALIZATIONS:
            summarize(
                f"{kind} [{vname}]", [e[vname] for e in scored], args.threshold
            )


if __name__ == "__main__":
    main()

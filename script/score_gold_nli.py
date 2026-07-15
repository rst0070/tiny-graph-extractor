"""CLI: run the reward's NLI scorer on every gold relation in the test set.

Every gold relation is true by construction, so its verbalized triplet should
be entailed by the source text. Any gold relation whose yes-probability falls
below the reward's accept threshold is a false negative of the NLI model (or
of the verbalization), which silently caps r_relation_correctness and
r_relation_coverage. This script surfaces that distribution.

Output mirrors the input test set, with "yes-possibility" and
"no-possibility" added to each relation. Loads the reward's NLI model, so run
it where the model can be downloaded.
"""

import argparse
import json
import statistics

from src.reward.reward import DeBERTaNLIScorer, verbalize_triplet
from src.type import Triplet


def print_summary(yes_scores: list[float], threshold: float) -> None:
    print(f"\n--- NLI yes-probability over {len(yes_scores)} gold relations ---")
    print(f"min:    {min(yes_scores):.4f}")
    print(f"mean:   {statistics.mean(yes_scores):.4f}")
    print(f"median: {statistics.median(yes_scores):.4f}")
    print(f"max:    {max(yes_scores):.4f}")

    print("\nhistogram:")
    n_bins = 10
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        count = sum(
            1 for s in yes_scores if lo <= s < hi or (i == n_bins - 1 and s == 1.0)
        )
        bar = "#" * round(50 * count / len(yes_scores))
        print(f"  [{lo:.1f}, {hi:.1f}) {count:4d} {bar}")

    n_below = sum(1 for s in yes_scores if s <= threshold)
    print(
        f"\n{n_below}/{len(yes_scores)} gold relations at or below the accept "
        f"threshold ({threshold}) -- rejected by the reward despite being gold."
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
        "--threshold",
        type=float,
        default=0.5,
        help="Accept threshold to report against (RewardWeights.accept_threshold).",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)
    n_relations = sum(len(item["answer"]["relations"]) for item in data)
    print(f"Loaded {len(data)} items / {n_relations} gold relations from {args.input}")

    nli = DeBERTaNLIScorer(device=args.device, max_length=args.max_length)

    yes_scores: list[float] = []
    below: list[tuple[float, str, str]] = []
    for i, item in enumerate(data):
        text = item["text"]
        for rel in item["answer"]["relations"]:
            hypothesis = verbalize_triplet(
                Triplet(head=rel["head"], relation=rel["relation"], tail=rel["tail"])
            )
            yes, no = nli.score_yes_no(text, hypothesis)
            rel["yes-possibility"] = yes
            rel["no-possibility"] = no
            yes_scores.append(yes)
            if yes <= args.threshold:
                below.append((yes, hypothesis, text))
        print(
            f"  [{i + 1}/{len(data)}] scored {len(item['answer']['relations'])} relations"
        )

    with open(args.output, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Full results saved to {args.output}")

    print_summary(yes_scores, args.threshold)
    if below:
        print("\ngold relations at or below threshold:")
        for yes, hypothesis, text in sorted(below):
            print(f"  yes={yes:.4f}  {hypothesis!r}")
            print(f"           source: {text[:100]}...")


if __name__ == "__main__":
    main()

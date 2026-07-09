"""Demo the DeBERTaNLIScorer factual-consistency reward scorer.

DeBERTaNLIScorer wraps yaxili96/FactCG-DeBERTa-v3-Large (FactCG, NAACL 2025):
it checks whether a *claim* (hypothesis) is supported by a *premise* / source
document, returning the consistency probability (0.0 = contradicted, 1.0 =
fully supported). This script just exercises that scorer from the CLI.

Usage (run as a module from the project root):
    python -m script.demo_nli                     # runs a built-in demo
    python -m script.demo_nli "premise" "claim"   # score one pair
"""

import argparse

from src.reward.reward import DeBERTaNLIScorer


def _demo(scorer: DeBERTaNLIScorer) -> None:
    premise = (
        "Japanese Minister of Agriculture Taro Kono (Liberal Democratic Party) "
        "officially announced his candidacy for the LDP presidential election "
        "at a press conference in Tokyo on the morning of the 20th. He also "
        'announced his campaign promises. Among them, "Economy First" was '
        "listed as the core content,"
    )
    cases = [
        ("Taro Kono notified candidacy for LDP presidential election", "supported"),
        ("Taro Kono is Minister of Agriculture", "supported"),
        ("Taro Kono withdrew from the LDP presidential election", "unsupported"),
    ]
    print(f"Premise: {premise}\n")
    for claim, expected in cases:
        s = scorer.score(premise, claim)
        print(f"[{s:.3f}] ({expected:>11}) {claim}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("premise", nargs="?", help="Source document / context.")
    parser.add_argument("claim", nargs="?", help="Claim to check against the premise.")
    args = parser.parse_args()

    scorer = DeBERTaNLIScorer()

    if args.premise and args.claim:
        print(f"{scorer.score(args.premise, args.claim):.4f}")
    else:
        _demo(scorer)


if __name__ == "__main__":
    main()

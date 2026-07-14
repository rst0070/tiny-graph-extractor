"""CLI: load saved inference outputs (JSONL) and compute reward scores.

Phase 2 of evaluation. Reads the JSONL written by script.run_inference and
scores each extraction with the reference-free reward (no gold needed). Unlike
phase 1, this phase loads the reward's NLI model.
"""

import argparse
import json
from dataclasses import asdict

from src.eval.base import EvalReport, load_inference, score_inference
from src.reward.reward import DeBERTaNLIScorer


def print_report(r: EvalReport) -> None:
    print(f"\nMethod: {r.method}")
    print(f"  Examples:        {r.n_examples}")
    print(f"  Parse failures:  {r.n_parse_failures}")
    print(f"  Mean reward:     {r.mean_reward:.3f}")
    for name, value in r.component_means.items():
        shown = f"{value:.3f}" if value is not None else "n/a"
        print(f"  mean_{name:<22} {shown}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="predictions.jsonl",
        help="Inference outputs (JSONL) produced by script.run_inference.",
    )
    parser.add_argument(
        "--method",
        default=None,
        help="Label for the report (defaults to the predictions file path).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for the NLI model (defaults to cuda if available).",
    )
    parser.add_argument(
        "--gold-file",
        default=None,
        help="Test set with gold `answer` graphs (e.g. data/testset.json); "
        "anchors coverage on the gold relation count, matched by source text.",
    )
    parser.add_argument("--output", default="evaluation_results.json")
    args = parser.parse_args()

    results = load_inference(args.predictions)
    print(f"Loaded {len(results)} inference outputs from {args.predictions}")

    expected_relation_counts = None
    if args.gold_file:
        with open(args.gold_file) as f:
            gold = json.load(f)
        expected_relation_counts = {
            item["text"]: len(item["answer"]["relations"]) for item in gold
        }
        print(
            f"Loaded {len(expected_relation_counts)} gold counts from {args.gold_file}"
        )

    nli = DeBERTaNLIScorer(device=args.device)
    method = args.method or args.predictions
    report = score_inference(
        results,
        nli=nli,
        method=method,
        expected_relation_counts=expected_relation_counts,
    )
    print_report(report)

    summary = {
        "method": report.method,
        "n_examples": report.n_examples,
        "n_parse_failures": report.n_parse_failures,
        "mean_reward": report.mean_reward,
        "component_means": report.component_means,
        "items": [
            {
                "text": it.text,
                "predicted_raw": it.extraction.raw_output,
                "predicted_parsed": it.extraction.graph.to_dict()
                if it.extraction.graph
                else None,
                "reward": asdict(it.reward),
            }
            for it in report.items
        ],
    }

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()

"""CLI: load saved inference outputs (JSONL) and compute F1 metrics.

Phase 2 of evaluation. Reads the JSONL written by script.run_inference, so
scoring needs no model and can be re-run cheaply with different matchers.
"""

import argparse
import json

from src.eval.base import EvalReport, load_inference, score_inference


def print_report(r: EvalReport) -> None:
    print(f"\nMethod: {r.method}")
    print(f"  Examples:        {r.n_examples}")
    print(f"  Parse failures:  {r.n_parse_failures}")
    print(f"  Entity F1:       {r.entity_f1:.3f}")
    print(f"  Relation F1:     {r.relation_f1:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="data/evaluation_set.json")
    parser.add_argument("--mode", choices=["pretrained", "finetuned"], required=True)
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
    parser.add_argument("--output", default="evaluation_results.json")
    args = parser.parse_args()

    results = load_inference(args.predictions)
    print(f"Loaded {len(results)} inference outputs from {args.predictions}")

    method = args.method or args.predictions
    report = score_inference(results, method=method)
    print_report(report)

    summary = {
        "method": report.method,
        "n_examples": report.n_examples,
        "n_parse_failures": report.n_parse_failures,
        "entity_f1": report.entity_f1,
        "relation_f1": report.relation_f1,
        "items": [
            {
                "text": it.text,
                "predicted_raw": it.extraction.raw_output,
                "predicted_parsed": it.extraction.graph.to_json()
                if it.extraction.graph
                else None,
                "entity_f1": dict(it.entity_f1),
                "relation_f1": dict(it.relation_f1),
            }
            for it in report.items
        ],
    }

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()

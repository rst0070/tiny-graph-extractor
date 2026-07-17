"""CLI: convert a saved evaluation-result JSON back into inference JSONL.

`script.run_evaluation` writes a summary JSON whose `items` carry the same
`text` / `predicted_raw` / `predicted_parsed` fields as the inference JSONL,
plus a per-item `reward`. This reverses that: it drops the reward and the
summary wrapper so the result can be fed back to `run_evaluation` via
`--predictions` (reward is recomputed from the parsed graph anyway).
"""

import argparse
import json

from src.eval.base import (
    ExtractionResult,
    InferenceResult,
    _graph_from_dict,
    save_inference,
)


def result_to_inference(data: dict) -> list[InferenceResult]:
    results: list[InferenceResult] = []
    for item in data["items"]:
        parsed = item["predicted_parsed"]
        extraction = ExtractionResult(
            graph=_graph_from_dict(parsed) if parsed is not None else None,
            raw_output=item["predicted_raw"],
        )
        results.append((item["text"], extraction))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Evaluation-result JSON produced by script.run_evaluation.",
    )
    parser.add_argument(
        "--output",
        default="predictions.jsonl",
        help="Destination inference JSONL (consumable by script.run_evaluation).",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    results = result_to_inference(data)
    save_inference(results, args.output)
    print(f"Wrote {len(results)} inference records to {args.output}")


if __name__ == "__main__":
    main()

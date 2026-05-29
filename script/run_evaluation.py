"""CLI for running an evaluation against the test set."""

import argparse
import json

from datasets import load_dataset as hf_load_dataset

from src.eval.base import EvalReport, run_evaluation
from src.eval.finetuned import FinetunedExtractor
from src.eval.pretrained import PretrainedExtractor
from src.type import Graph, Triplet


def load_test_set(path: str) -> list[tuple[str, Graph]]:
    with open(path) as f:
        data = json.load(f)
    return [
        (
            item["text"],
            Graph(
                entities=item["answer"]["entities"],
                relations=[Triplet(**r) for r in item["answer"]["relations"]],
            ),
        )
        for item in data
    ]


def load_validation_set(num_samples: int, seed: int = 42) -> list[tuple[str, Graph]]:
    raw = hf_load_dataset("Babelscape/rebel-dataset", split="validation")
    raw = raw.shuffle(seed=seed).select(range(min(num_samples, len(raw))))
    return [(item["context"], Graph.from_rebel(item["triplets"])) for item in raw]


def print_report(r: EvalReport) -> None:
    print(f"\nMethod: {r.method}")
    print(f"  Examples:        {r.n_examples}")
    print(f"  Parse failures:  {r.n_parse_failures}")
    print(f"  Entity F1:       {r.entity_f1:.3f}")
    print(f"  Relation F1:     {r.relation_f1:.3f}")
    print(f"  Avg latency:     {r.avg_latency_ms:.1f} ms")
    print(f"  P95 latency:     {r.p95_latency_ms:.1f} ms")


def main():
    parser = argparse.ArgumentParser()

    # source from Rebel valid set or file
    parser.add_argument(
        "--source",
        choices=["file", "rebel-validation"],
        default="file",
        help="'file' loads --test-file; 'rebel-validation' loads the "
        "Babelscape/rebel-dataset validation split.",
    )
    parser.add_argument("--test-file", default="data/evaluation_set.json")
    parser.add_argument(
        "--num-validation-samples",
        type=int,
        default=100,
        help="Number of examples to sample when --source=rebel-validation.",
    )
    parser.add_argument(
        "--mode", choices=["pretrained", "finetuned"], required=True
    )
    parser.add_argument(
        "--model-name", default="unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit"
    )
    parser.add_argument(
        "--adapter-path", default=None, help="LoRA adapter path (finetuned mode)"
    )
    parser.add_argument(
        "--content-as-list",
        action=argparse.BooleanOptionalAction,
        required=True,
        help="True for Qwen3.5-style list-of-typed-dicts content, False for Qwen2.5 string content",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=["minimal", "schema", "schema_examples"],
        required=True,
        help="Prompt variant to use at eval time. 'minimal' matches SFT training "
        "prompt; 'schema' adds schema text; 'schema_examples' adds 3 few-shot examples.",
    )
    parser.add_argument("--output", default="evaluation_results.json")
    args = parser.parse_args()

    if args.source == "file":
        test_set = load_test_set(args.test_file)
        print(f"Loaded {len(test_set)} test examples from {args.test_file}")
    else:
        test_set = load_validation_set(args.num_validation_samples)
        print(f"Loaded {len(test_set)} rebel-validation examples")

    if args.mode == "pretrained":
        extractor = PretrainedExtractor(
            model_name=args.model_name,
            content_as_list=args.content_as_list,
            prompt_variant=args.prompt_variant,
        )
        method = f"pretrained:{args.model_name}:{args.prompt_variant}"
    else:
        if not args.adapter_path:
            raise SystemExit("--adapter-path required for finetuned mode")
        extractor = FinetunedExtractor(
            model_name=args.model_name,
            adapter_path=args.adapter_path,
            content_as_list=args.content_as_list,
            prompt_variant=args.prompt_variant,
        )
        method = f"finetuned:{args.adapter_path}:{args.prompt_variant}"

    report = run_evaluation(extractor, test_set, method=method)
    print_report(report)

    summary = {
        "method": report.method,
        "n_examples": report.n_examples,
        "n_parse_failures": report.n_parse_failures,
        "entity_f1": report.entity_f1,
        "relation_f1": report.relation_f1,
        "avg_latency_ms": report.avg_latency_ms,
        "p95_latency_ms": report.p95_latency_ms,
        "items": [
            {
                "text": it.text,
                "predicted_raw": it.extraction.raw_output,
                "predicted_parsed": it.extraction.graph.to_json()
                if it.extraction.graph
                else None,
                "entity_f1": dict(it.entity_f1),
                "relation_f1": dict(it.relation_f1),
                "latency_ms": it.extraction.latency_ms,
            }
            for it in report.items
        ],
    }

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()

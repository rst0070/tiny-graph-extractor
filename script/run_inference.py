"""CLI: run a model over a test set and save raw inference outputs as JSONL.

Phase 1 of evaluation. The saved JSONL is consumed by script.run_evaluation,
so the (expensive) model pass runs once and scoring can be re-run many times.
"""

import argparse
import json

from datasets import load_dataset as hf_load_dataset

from src.eval.base import run_inference, save_inference
from src.eval.finetuned import FinetunedExtractor
from src.eval.pretrained import PretrainedExtractor


def load_test_set(path: str) -> list[str]:
    with open(path) as f:
        data = json.load(f)
    # Scoring is reference-free, so only the source text is needed; any gold
    # "answer" in the file is ignored.
    return [item["text"] for item in data]


def load_validation_set(num_samples: int, seed: int = 42) -> list[str]:
    raw = hf_load_dataset("Babelscape/rebel-dataset", split="validation")
    raw = raw.shuffle(seed=seed).select(range(min(num_samples, len(raw))))
    return [item["context"] for item in raw]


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
    parser.add_argument("--test-file", default="data/testset.json")
    parser.add_argument(
        "--num-validation-samples",
        type=int,
        default=100,
        help="Number of examples to sample when --source=rebel-validation.",
    )
    parser.add_argument("--mode", choices=["pretrained", "finetuned"], required=True)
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
    parser.add_argument("--predictions-out", default="predictions.jsonl")
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="Max sequence length the model is loaded with.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Prompts generated per batch. Larger values trade GPU memory for throughput.",
    )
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
            max_seq_length=args.max_seq_length,
        )
    else:
        if not args.adapter_path:
            raise SystemExit("--adapter-path required for finetuned mode")
        extractor = FinetunedExtractor(
            model_name=args.model_name,
            adapter_path=args.adapter_path,
            content_as_list=args.content_as_list,
            prompt_variant=args.prompt_variant,
            max_seq_length=args.max_seq_length,
        )

    results = run_inference(extractor, test_set, batch_size=args.batch_size)
    save_inference(results, args.predictions_out)
    print(f"Saved {len(results)} inference outputs to {args.predictions_out}")


if __name__ == "__main__":
    main()

"""
Evaluation Script for Knowledge Graph Entity Extraction
========================================================

Compares extraction quality across:
    - Claude/GPT-4 API (baseline)
    - Fine-tuned 1.5B model
    - Fine-tuned 0.5B model

Metrics:
    - Entity Extraction: Precision, Recall, F1
    - Relation Extraction: Precision, Recall, F1
    - Latency: avg ms per query
    - Cost: estimated per 1K queries

Usage:
    python evaluate.py --model_path ./model_output --test_file test_data.json
"""

import json
import time
import argparse
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    entities: set
    relations: set  # set of (head, relation, tail) tuples
    latency_ms: float
    raw_output: str


def compute_f1(predicted: set, gold: set) -> dict:
    """
    Compute precision, recall, F1 between predicted and gold sets.

    This is the core metric for entity/relation extraction.
    - Precision: Of what the model predicted, how much was correct?
    - Recall: Of what should have been predicted, how much did the model find?
    - F1: Harmonic mean of precision and recall
    """
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not predicted or not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    true_positives = predicted & gold
    precision = len(true_positives) / len(predicted) if predicted else 0
    recall = len(true_positives) / len(gold) if gold else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return {"precision": precision, "recall": recall, "f1": f1}


def parse_model_output(output_text: str) -> tuple[set, set]:
    """
    Parse model output JSON into entity set and relation set.
    Handles cases where the model outputs malformed JSON.
    """
    try:
        data = json.loads(output_text)
    except json.JSONDecodeError:
        # Try to extract JSON from the output (model might add extra text)
        import re

        json_match = re.search(r"\{.*\}", output_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                return set(), set()
        else:
            return set(), set()

    entities = set(data.get("entities", []))

    relations = set()
    for r in data.get("relations", []):
        if isinstance(r, dict) and all(k in r for k in ["head", "relation", "tail"]):
            relations.add((r["head"], r["relation"], r["tail"]))

    return entities, relations


# ============================================================
# Extractors for each method
# ============================================================


def extract_with_finetuned_model(text: str, model, tokenizer) -> ExtractionResult:
    """Run extraction using the fine-tuned local model."""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a knowledge graph extraction assistant. "
                "Given a text, extract all entities and their relations as JSON. "
                "Output only valid JSON with no additional text."
            ),
        },
        {
            "role": "user",
            "content": f"Extract entities and relations from the following text:\n\n{text}",
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    start = time.perf_counter()
    outputs = model.generate(
        input_ids=inputs, max_new_tokens=512, temperature=0.1, do_sample=True
    )
    latency = (time.perf_counter() - start) * 1000  # ms

    raw = tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True)
    entities, relations = parse_model_output(raw)

    return ExtractionResult(
        entities=entities, relations=relations, latency_ms=latency, raw_output=raw
    )


def extract_with_api(
    text: str, api_key: str, model: str = "claude-sonnet-4-20250514"
) -> ExtractionResult:
    """
    Run extraction using Claude/GPT-4 API.
    This is the baseline to beat.

    Replace with your actual API call.
    """
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic(api_key=api_key)

    start = time.perf_counter()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=(
            "You are a knowledge graph extraction assistant. "
            "Given a text, extract all entities and their relations. "
            "Output only valid JSON with keys 'entities' (list of strings) "
            "and 'relations' (list of {head, relation, tail} objects). "
            "No additional text."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Extract entities and relations from:\n\n{text}",
            }
        ],
    )
    latency = (time.perf_counter() - start) * 1000

    raw = response.content[0].text
    entities, relations = parse_model_output(raw)

    return ExtractionResult(
        entities=entities, relations=relations, latency_ms=latency, raw_output=raw
    )


# ============================================================
# Evaluation Runner
# ============================================================


def evaluate_on_dataset(
    test_data: list[dict],
    extract_fn,
    method_name: str,
) -> dict:
    """
    Run evaluation on a test dataset and compute aggregate metrics.

    test_data format:
    [
        {
            "text": "Albert Einstein developed...",
            "entities": ["Albert Einstein", "theory of relativity", ...],
            "relations": [
                {"head": "Albert Einstein", "relation": "developed", "tail": "theory of relativity"},
                ...
            ]
        },
        ...
    ]
    """
    all_entity_metrics = []
    all_relation_metrics = []
    all_latencies = []
    failures = []

    for i, example in enumerate(test_data):
        gold_entities = set(example["entities"])
        gold_relations = set(
            (r["head"], r["relation"], r["tail"]) for r in example["relations"]
        )

        try:
            result = extract_fn(example["text"])
        except Exception as e:
            failures.append({"index": i, "error": str(e)})
            continue

        entity_metrics = compute_f1(result.entities, gold_entities)
        relation_metrics = compute_f1(result.relations, gold_relations)

        all_entity_metrics.append(entity_metrics)
        all_relation_metrics.append(relation_metrics)
        all_latencies.append(result.latency_ms)

        # Log individual results for failure analysis
        if entity_metrics["f1"] < 0.5:
            failures.append(
                {
                    "index": i,
                    "text": example["text"][:100],
                    "expected_entities": list(gold_entities),
                    "predicted_entities": list(result.entities),
                    "entity_f1": entity_metrics["f1"],
                }
            )

    # Aggregate
    n = len(all_entity_metrics)
    summary = {
        "method": method_name,
        "num_examples": n,
        "num_failures": len(failures),
        "entity_precision": sum(m["precision"] for m in all_entity_metrics) / n
        if n
        else 0,
        "entity_recall": sum(m["recall"] for m in all_entity_metrics) / n if n else 0,
        "entity_f1": sum(m["f1"] for m in all_entity_metrics) / n if n else 0,
        "relation_precision": sum(m["precision"] for m in all_relation_metrics) / n
        if n
        else 0,
        "relation_recall": sum(m["recall"] for m in all_relation_metrics) / n
        if n
        else 0,
        "relation_f1": sum(m["f1"] for m in all_relation_metrics) / n if n else 0,
        "avg_latency_ms": sum(all_latencies) / n if n else 0,
        "p95_latency_ms": sorted(all_latencies)[int(n * 0.95)] if n else 0,
    }

    return summary, failures


def print_comparison_table(results: list[dict]):
    """Print a nice comparison table of all methods."""
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)

    header = f"{'Method':<25} {'Entity F1':>10} {'Rel F1':>10} {'Latency':>12} {'Failures':>10}"
    print(header)
    print("-" * 80)

    for r in results:
        row = (
            f"{r['method']:<25} "
            f"{r['entity_f1']:>10.3f} "
            f"{r['relation_f1']:>10.3f} "
            f"{r['avg_latency_ms']:>10.1f}ms "
            f"{r['num_failures']:>10}"
        )
        print(row)

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", required=True, help="Path to test data JSON")
    parser.add_argument("--model_path", default=None, help="Path to fine-tuned model")
    parser.add_argument("--api_key", default=None, help="API key for baseline")
    args = parser.parse_args()

    # Load test data
    with open(args.test_file) as f:
        test_data = json.load(f)
    print(f"Loaded {len(test_data)} test examples")

    results = []

    # --- Fine-tuned model evaluation ---
    if args.model_path:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=1024,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)

        def extract_fn(text: str):
            return extract_with_finetuned_model(text, model, tokenizer)

        summary, failures = evaluate_on_dataset(
            test_data, extract_fn, f"Fine-tuned ({args.model_path})"
        )
        results.append(summary)

        # Save failure analysis
        with open("failures_finetuned.json", "w") as f:
            json.dump(failures, f, indent=2, ensure_ascii=False)

    # --- API baseline evaluation ---
    if args.api_key:

        def extract_fn(text: str):
            return extract_with_api(text, args.api_key)

        summary, failures = evaluate_on_dataset(test_data, extract_fn, "Claude API")
        results.append(summary)

        with open("failures_api.json", "w") as f:
            json.dump(failures, f, indent=2, ensure_ascii=False)

    # --- Print comparison ---
    if results:
        print_comparison_table(results)

        # Save full results
        with open("evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("\nFull results saved to evaluation_results.json")
        print("Failure analysis saved to failures_*.json")


if __name__ == "__main__":
    main()

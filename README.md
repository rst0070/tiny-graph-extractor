# Fine-Tuning a Tiny LLM for Knowledge Graph Search

Can a 0.5B–1.5B parameter model replace expensive LLM API calls for knowledge graph entity extraction at search time?

## Problem

I built a [knowledge graph management system](https://github.com/rst0070/knowledge-base) that uses LLM APIs with structured output to extract entities and relations from text, storing them in Neo4j. The system has two distinct paths:

- **Write path**: When ingesting a document, the system extracts vertices, extracts edges, checks existing knowledge, and updates the graph. This involves multiple LLM calls per document — but it runs infrequently and quality justifies the cost.
- **Read path (search)**: When a user queries the knowledge base, the system must extract entities from the query to find relevant nodes and edges in the graph. This also calls a large LLM API.

The problem is the read path. Write costs are amortized — you pay once per document and the knowledge persists. But search costs scale with usage. Every query triggers an API call, adding both latency (~1-3s round-trip) and cost ($0.01-0.05 per query). For a system serving real users, this makes the search path the cost bottleneck.

**The core question**: Search-time entity extraction is a narrow, structured task — the model only needs to identify entities in a short query and match them to graph vocabulary. Can a tiny fine-tuned model handle this at comparable accuracy, eliminating per-query API costs and reducing latency from seconds to milliseconds?

## Approach

### Base Model

Qwen2.5-Instruct in two sizes: **0.5B** and **1.5B**. Both fit comfortably on a single 16GB GPU (RTX 4060 Ti) with quantization. Starting from the instruct-tuned variant so the model already understands the chat format — we're adding task-specific skill, not teaching it to follow instructions from scratch.

### Training Method: QLoRA

Full fine-tuning a 1.5B model requires ~24GB+ just for optimizer states. QLoRA solves this by:
1. Freezing the base model in 4-bit quantization (~750MB for 1.5B)
2. Training small LoRA adapter layers (only ~1-2% of total parameters)
3. Total VRAM usage stays well under 16GB

### Dataset

The [REBEL dataset](https://huggingface.co/datasets/Babelscape/rebel-dataset) — Wikipedia sentences paired with extracted (subject, relation, object) triplets, sourced from Wikidata. Originally created for training the REBEL relation extraction model (EMNLP 2021).

For this project, the dataset will be adapted to the search-focused subtask: given a short query or sentence, extract the entities that would be used to search a knowledge graph. Training will use a filtered subset focused on the most common relation types.

### Output Format

The model will be trained to output structured JSON:

```json
{
  "entities": ["Entity A", "Entity B"],
  "relations": [
    {"head": "Entity A", "relation": "relation_type", "tail": "Entity B"}
  ]
}
```

### Tools

- `transformers` + `peft` for model loading and LoRA setup
- `trl` (or `unsloth`) for supervised fine-tuning
- `wandb` for experiment tracking
- `Gradio` for the demo interface

## Experiment Design

### Comparison

The same test set will be evaluated across three systems:

| | Major LLM API | 1.5B Fine-tuned | 0.5B Fine-tuned |
|---|---|---|---|
| Entity Extraction F1 | — | — | — |
| Retrieval Accuracy (graph hits) | — | — | — |
| Avg Latency per Query | — | — | — |
| Cost per 1K Queries | — | — | — |
| GPU VRAM Required | None (API) | ~4GB | ~2GB |

### Evaluation Metrics

- **Entity Extraction F1**: How accurately does the model identify entities from the query? Precision (no hallucinated entities), recall (no missed entities), and F1.
- **Retrieval Accuracy**: After extracting entities, does the system find the correct knowledge in the graph? This is the end-to-end metric that actually matters.
- **Latency**: Wall-clock time from receiving a query to returning search results.
- **Cost**: API cost vs. amortized GPU cost per query.

### Ablation Studies

Beyond the main comparison, the following variables will be tested:

- **Model size**: 0.5B vs 1.5B — what does the extra capacity buy?
- **Training data size**: 1K vs 5K vs 10K examples — where are the diminishing returns?
- **LoRA rank**: 8 vs 16 vs 32 — tradeoff between adapter capacity and training efficiency
- **Domain restriction**: General relation types vs. a focused subset — does narrowing scope improve small model performance?

### Evaluation Procedure

1. Build a knowledge base from a corpus using the existing API-based write pipeline
2. Create a test set of natural language queries with known expected graph matches
3. Run each query through all three extraction methods
4. Use extracted entities to search the graph
5. Compare retrieved results against ground truth
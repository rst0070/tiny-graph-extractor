# Fine-Tuning a Tiny LLM for Knowledge Graph Extraction

Can a sub-1B parameter model replace expensive LLM API calls for extracting entities and relations from text?

## Problem

I built a [knowledge graph management system](https://github.com/rst0070/knowledge-base) that uses LLM APIs with structured output to extract entities and relations from text, storing them in Neo4j. When ingesting a document, the system extracts vertices, extracts edges, checks existing knowledge, and updates the graph — multiple frontier-LLM calls per document with high cost.

The goal of this project is to replace that extraction step with a tiny fine-tuned model.

**The core question**: Entity and relation extraction is a narrow, structured task — given a sentence, identify the entities and the (subject, relation, object) triplets between them. Can a tiny fine-tuned model handle this at comparable accuracy, trading per-call API costs for a one-time training cost?

## Approach

### Base Model and Method

**Qwen3.5-0.8B-Instruct**, fine-tuned with **QLoRA** (4-bit frozen base + LoRA adapters) on a single 16GB GPU (RTX 4060 Ti).

### Dataset

Starting with the [REBEL dataset](https://huggingface.co/datasets/Babelscape/rebel-dataset) — Wikipedia sentences paired with (subject, relation, object) triplets from Wikidata — used directly as (sentence → entities + triplets). Additional datasets may be added later.

**Caveat**: this anchors the model to a *Wikipedia-style* notion of what counts as an entity and how relations are defined. Outputs will reflect that vocabulary and granularity.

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

### Training

**GRPO** — on-policy RL where the model learns directly from a reward on its own outputs:

1. **Rollout**: sample a group of G completions per prompt from the current policy.
2. **Score**: compute a reference-free reward per completion — a structure gate (parseable JSON) plus components for entity/relation dedup, grounding in the source text, and NLI-judged relation correctness and coverage (FactCG-DeBERTa as the judge). See `src/reward/`.
3. **Update**: normalize rewards within the group to advantages and take one optimizer step with the clipped GRPO objective, KL-regularized toward the base model.

The full training-loop design is in `docs/plan/26.07.12-grpo-training-loop.md`; the run config is `config/qwen3.5-0.8b-grpo.1.yaml`.


## Experiment Design

### Evaluation Metrics

- **Entity Extraction F1**: How accurately does the model identify entities from the sentence? Precision (no hallucinated entities), recall (no missed entities), and F1.
- **Triplet Extraction F1**: How accurately does the model recover the full (subject, relation, object) triplets? A triplet is counted as correct only when all three components match ground truth.
- **Latency**: Wall-clock time from receiving an input sentence to returning structured output.
- **Cost**: API cost vs. amortized GPU cost per extraction call.

### Evaluation Concerns

Evaluation is still an open question. The model's **known contract** is *Wikipedia style* — Wikipedia-style entity surface forms and Wikidata-style relation definitions — so it is only fair to grade it inside that contract.

The first attempt was to generate an eval set with Frontier-LLM, but its outputs use a different vocabulary and relation granularity than Wikidata/REBEL, so comparing against it would penalize the model for staying on-contract rather than for being wrong. Still deciding between:

- Holding out a portion of REBEL itself (on-contract, but similar distribution as training)
- Generating an eval set with Sonnet 4.6 and projecting it into the Wikidata vocabulary
- Some hybrid


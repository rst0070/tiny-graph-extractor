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

Training prompts come from the [REBEL dataset](https://huggingface.co/datasets/Babelscape/rebel-dataset) — Wikipedia sentences paired with (subject, relation, object) triplets from Wikidata. Each GRPO run consumes a disjoint 2000-sample slice of the seed-42 shuffle (`num_train_samples` + `sample_offset` in the run config), so continued runs never revisit prompts.

**Caveat**: this anchors the model to a *Wikipedia-style* notion of what counts as an entity and how relations are defined. Outputs will reflect that vocabulary and granularity.

### Output Format

The model is trained to output structured JSON:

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

The full training-loop design is in `docs/plan/26.07.12-grpo-training-loop.md`. Run configs are the `config/qwen3.5-0.8b-grpo.*.yaml` series. Each run since the first continue-trains the previous run's best adapter on a fresh disjoint REBEL slice; from run 4 on, each run changes exactly one thing so its effect is attributable in isolation:

| Run | Change vs. previous | Config / plan |
|---|---|---|
| 1 | Baseline GRPO from the pretrained model | `config/qwen3.5-0.8b-grpo.1.yaml` |
| 2 | Reward weight reallocated toward `relation_grounding`; larger group size | `config/qwen3.5-0.8b-grpo.2.yaml`, `docs/plan/26.07.14-grpo-1-reward-analysis.md` |
| 3 | Ramp-based NLI acceptance in the reward | `config/qwen3.5-0.8b-grpo.3.yaml`, `docs/plan/26.07.16-grpo-3-reward-changes.md` |
| 4 | 0.05 reward weight moved from `relation_grounding` to `relation_correctness` | `config/qwen3.5-0.8b-grpo.4.yaml`, `docs/plan/26.07.17-grpo-4-reward-weights.md` |
| 5 | Acceptance ramp low edge 0.15 → 0.20 | `config/qwen3.5-0.8b-grpo.5.yaml`, `docs/plan/26.07.18-grpo-5-ramp-tightening.md` |

## Results

Latest checkpoint: **GRPO run 5, step 2000**. Scores are the fixed evaluation reward over the 200-item test set (see [Evaluation](#evaluation)); "mean total incl. sentinels" counts unparseable outputs as −1.0 and is the quantity GRPO optimizes.

| | Gemini 2.5 Flash Lite (reference) | Qwen3.5-0.8B pretrained | GRPO run 5 (step 2000) |
|---|---|---|---|
| mean total incl. sentinels | 0.858 | 0.422 | 0.796 |
| weighted total (parsed only) | 0.935 | 0.788 | 0.871 |
| parse failures / 200 | 8 | 41 | 8 |

Progression across runs (mean total incl. sentinels): 0.422 (pretrained) → 0.581 → 0.663 → 0.775 → 0.792 → **0.796 (run 5)**, vs. Gemini at 0.858.

As of run 5, the fine-tuned 0.8B model has closed **~86% of the pretrained → Gemini gap** on the optimized metric and matches Gemini on parse reliability (8/200 failures each). Note the reward has a ceiling below 1.0: the gold answers themselves score ~0.885 on NLI correctness, putting the effective ceiling at roughly 0.93–0.94 (parsed-only) — Gemini sits on that ceiling, so scores should be read as distance to the ~0.93 band, not to 1.0.

Full per-component breakdowns, confidence-interval analysis, and per-run notes are in [`data/result/README.md`](data/result/README.md).

## Evaluation

Models are compared on a fixed, final test set of 200 items ([`data/testset.json`](data/README.md); 144 CrossRE + 30 v1 + 26 real news, gold answers authored in surface-form style) via the two-phase pipeline `script/run_inference.py` → `script/run_evaluation.py`.

Scoring uses the same reference-free reward *function* as training (`src/reward/`), but with a **fixed evaluation configuration** — component weights and NLI acceptance ramp held constant across all runs (see `data/result/README.md`) — so scores stay comparable while the training-time reward weights evolve from run to run.

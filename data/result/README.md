# Evaluation results

Each JSON file is one eval run over the 200-example test set
(`data/testset.json`), produced by the two-phase pipeline
`script/run_inference.py` -> `script/run_evaluation.py`.

File naming: `<prompt-variant>_<model/run>[-<checkpoint>].json`.

- `schema` prefix: schema-only prompt (zero-shot).
- `schema-examples` prefix: schema prompt + few-shot examples.

For prompt details see `src/prompt.py`.

## Models tested

| File | Model | Notes |
|---|---|---|
| `schema_gemini2.5-flash-lite.json` | Gemini 2.5 Flash Lite | Hosted API model, used as the reference point. |
| `schema_qwen3.5-0.8b-pretrained.json` | `unsloth/Qwen3.5-0.8B` | Base model, no fine-tuning. |
| `schema_qwen3.5-0.8b-grpo-1-step_2000.json` | GRPO run 1, step 2000 | LoRA adapter from `config/qwen3.5-0.8b-grpo.1.yaml`. |
| `schema_qwen3.5-0.8b-grpo-2-step_1800.json` | GRPO run 2, step 1800 | LoRA adapter from `config/qwen3.5-0.8b-grpo.2.yaml`. |
| `schema_qwen3.5-0.8b-grpo-3-step_2000.json` | GRPO run 3, step 2000 | LoRA adapter from `config/qwen3.5-0.8b-grpo.3.yaml`; first run trained with the ramp-based reward (`docs/plan/26.07.16-grpo-3-reward-changes.md`). |
| `schema_qwen3.5-0.8b-grpo-4-step_2000.json` | GRPO run 4, step 2000 | LoRA adapter from `config/qwen3.5-0.8b-grpo.4.yaml`; continues the run-3 step-2000 adapter with 0.05 of reward weight moved from `relation_grounding` to `relation_correctness` (`docs/plan/26.07.17-grpo-4-reward-weights.md`). |
| `schema_qwen3.5-0.8b-grpo-5-step_2000.json` | GRPO run 5, step 2000 | LoRA adapter from `config/qwen3.5-0.8b-grpo.5.yaml`; continues the run-4 step-2000 adapter with the acceptance ramp's low edge raised 0.15 -> 0.20, the single change (`docs/plan/26.07.18-grpo-5-ramp-tightening.md`). |

All Qwen rows are **LoRA adapter on a 4-bit quantized base**: the base model
is loaded through Unsloth with `load_in_4bit=True` (see
`load_unsloth_model` in `src/util.py`), and the GRPO checkpoints are LoRA
adapters applied on top of that quantized base — not merged full-precision
weights. Quantization noise is therefore part of every Qwen number below.

## How the score is calculated

Scoring is the reference-free reward from `src/reward/reward.py`
(`compute_reward`), using `yaxili96/FactCG-DeBERTa-v3-Large` as the NLI
judge. An output that fails the structure gate (unparseable JSON / wrong
schema) gets the sentinel total of **-1.0** and no component scores;
otherwise every component is in [0, 1] and the total is their weighted sum.

The weights used for these evals:

| Component | Weight | What it measures |
|---|---|---|
| `structure` | 0.10 | Fraction of relations that are well-formed (non-empty head/relation/tail, head != tail). |
| `entity_dedup` | 0.10 | 1 − duplicate ratio over normalized entities. |
| `relation_dedup` | 0.10 | 1 − duplicate ratio over normalized triplets. |
| `entity_grounding` | 0.10 | Fraction of entities appearing verbatim (normalized) in the source text. |
| `relation_grounding` | 0.10 | Fraction of relations whose head and tail both appear in the entity list. |
| `relation_correctness` | 0.35 | Mean NLI acceptance credit of the relations against the source text. |
| `relation_coverage` | 0.15 | Accepted unique triplets vs. the expected relation count, capped at 1.0. |

NLI acceptance is a clipped linear ramp over confidence **[0.15, 0.5]**:
0 credit at/below 0.15, full credit at/above 0.5, linear in between.
Conjunction-split triplet groups are additionally scored as one coordinated
sentence and each member takes the max of its own and the group score.

Coverage is anchored on the expected relation count: the gold relation count
per item when `--gold-file` is passed to `run_evaluation.py`, otherwise a
heuristic from the model's own entity list.

## Score comparison

Component means over successfully parsed outputs (`component_means` in each
file), schema prompt, 200 test examples:

| | Gemini 2.5 Flash Lite | Qwen3.5-0.8B pretrained | GRPO 1 (step 2000) | GRPO 2 (step 1800) | GRPO 3 (step 2000) | GRPO 4 (step 2000) | GRPO 5 (step 2000) |
|---|---|---|---|---|---|---|---|
| structure | 1.000 | 0.968 | 0.982 | 0.990 | 0.989 | 0.994 | 1.000 |
| entity_dedup | 1.000 | 0.990 | 0.996 | 0.998 | 0.994 | 0.995 | 0.994 |
| relation_dedup | 0.999 | 0.962 | 0.974 | 0.981 | 0.982 | 0.970 | 0.980 |
| entity_grounding | 0.989 | 0.989 | 0.993 | 0.992 | 0.991 | 0.993 | 0.992 |
| relation_grounding | 0.913 | 0.671 | 0.626 | 0.799 | 0.874 | 0.903 | 0.896 |
| relation_correctness | 0.869 | 0.631 | 0.670 | 0.680 | 0.699 | 0.730 | 0.740 |
| relation_coverage | 0.939 | 0.729 | 0.769 | 0.756 | 0.808 | 0.837 | 0.840 |
| **weighted total (parsed only)** | **0.935** | **0.788** | **0.807** | **0.827** | **0.849** | **0.867** | **0.871** |
| mean total incl. -1.0 sentinels | 0.858 | 0.422 | 0.581 | 0.663 | 0.775 | 0.792 | 0.796 |
| parse failures / 200 | 8 | 41 | 25 | 18 | 8 | 8 | 8 |

### Reading the table

- Component means **exclude** parse failures (a sentinel item has no
  component scores), so models are compared on different subsets when their
  failure counts differ. The bottom two rows put failures back in view.
- "Mean total incl. sentinels" is the quantity GRPO actually optimizes; the
  large pretrained -> GRPO gains there come substantially from fewer parse
  failures (41 -> 25 -> 18 -> 8 -> 8 -> 8), on top of moderate
  relation-quality gains. GRPO 3, 4, and 5 match Gemini on parse
  reliability.
- The dedup/grounding/structure components are near-saturated for every
  model; the separating components are `relation_grounding`,
  `relation_correctness`, and `relation_coverage`.
- **The reward has a ceiling below 1.0.** The gold answers themselves score
  a mean `relation_correctness` of **0.885** under this reward (per-relation
  NLI scores in `data/testset_nli_scores.json`), putting the weighted-total
  ceiling for a perfect extractor at roughly **0.93–0.94**. Gemini (0.935)
  is effectively at that ceiling, so scores should be read as distance to
  the ~0.93 band, not to 1.0.
- With n=200 items, run-to-run differences in mean total below roughly
  **±0.09** (95% paired CI) are within eval noise. The GRPO 2 -> 3 gain
  (+0.113 paired) clears that bar; GRPO 1 -> 2 (+0.084) did not, and neither
  does GRPO 3 -> 4 (+0.017 paired, 95% CI ±0.059) — the run-4 weight shift
  moved every separating component in the intended direction
  (correctness 0.699 -> 0.730, grounding held at 0.903, coverage
  0.808 -> 0.837) but the overall gain is not yet distinguishable from
  noise. GRPO 4 -> 5 (+0.004 paired, 95% CI ±0.060) is likewise within
  noise on the mean total, but the ramp tightening did what it targeted:
  the over-extraction trend reversed (predicted/gold relation count on this
  testset 1.53 -> 1.62 -> 1.50 over runs 3 -> 4 -> 5) and the run-4
  `relation_dedup` regression recovered (0.970 -> 0.980), while correctness
  still edged up (0.730 -> 0.740) and grounding held (0.896).

## Reproducing

```bash
python -m script.run_inference \
  --mode finetuned --model-name unsloth/Qwen3.5-0.8B \
  --adapter-path <checkpoint> --content-as-list \
  --prompt-variant schema --predictions-out predictions.jsonl

python -m script.run_evaluation \
  --predictions predictions.jsonl \
  --gold-file data/testset.json \
  --output data/result/<name>.json
```

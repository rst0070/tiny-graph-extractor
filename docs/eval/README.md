# Evaluation Results

> **Caveat — vocabulary mismatch.** These results use an eval set generated directly by a frontier LLM, *without* projecting its outputs into the Wikidata/REBEL vocabulary the model was trained on. The model's contract is Wikipedia-style entity surface forms and Wikidata-style relation definitions, so any disagreement that is purely a vocabulary or granularity difference (not a factual error) is counted as a miss here. Read the relation F1 in particular as a lower bound. See the "Evaluation Concerns" section of the top-level README for context.

| File | Method | N | Parse fail | Entity F1 | Relation F1 | Avg latency (ms) | P95 latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| [`qwen3.5-0.8b-pretrained-schema-examples.json`](./qwen3.5-0.8b-pretrained-schema-examples.json) | `pretrained:unsloth/Qwen3.5-0.8B:schema_examples` | 106 | 8 | 0.7144 | 0.2083 | 32779 | 70006 |

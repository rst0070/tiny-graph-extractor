# 26.06.06 Think about the direction again

I placed some examples as markdown files. 
The result shows me that maybe we need different direction for this project.  

## What is the goal btw?

Actually it is hard to say what is the perfact result of knowledge graph extraction.  

The format is like:

```json
{
    "text": "Apple was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Steve Jobs served as the CEO of Apple.",
    "answer": {
        "entities": [
            "Apple",
            "Steve Jobs",
            "Steve Wozniak",
            "Ronald Wayne"
        ],
        "relations": [
            {
                "head": "Steve Jobs",
                "relation": "founded",
                "tail": "Apple"
            },
            {
                "head": "Steve Wozniak",
                "relation": "founded",
                "tail": "Apple"
            },
            {
                "head": "Ronald Wayne",
                "relation": "founded",
                "tail": "Apple"
            },
            {
                "head": "Steve Jobs",
                "relation": "was CEO of",
                "tail": "Apple"
            }
        ]
    }
},
```

The difficult points are:

- the expression of each word (relation) could be different but same meaning
- based on the type of expression of the relations, head and tail could be reversed.
  - "Steve Jobs founded Apple" == "Apple was founded by Steve Jobs"

When we look at the actual result without additional training, it seems good enough. 
but few things I found what things make the result poor:

- repeated relations
- relation includes "relation + tail"
- head or tail is including multiple entities

So I think we can just design RL with minimum reward function:

- penalty for repeated output
  - penalty for repeating entities
  - penalty for exact same relation repeatition
- grounding check only
  - if entity appears in original text
  - if relation text appears in original text
- grounding check between "entities" and "relations"
  - if head or tail appears in "entities"? - penalty for non-existing or reward for existing

## Reward Design

The naive "minimum reward" above is precision/penalty-only. Two problems:

1. It can't catch the failures that are still literal substrings of the input
  (multi-entity tail, merged relation+tail), nor factual/direction errors
   (e.g. `Amazon River -> flows through -> Atlantic Ocean` passes every string check).
2. Penalty-only reward collapses to **sparse output** — fewer triples means fewer
  chances to violate a rule, so the model learns to emit less.

So structure the reward in 3 layers: a format **gate**, **penalties** that remove
broken output, and **rewards** that pull toward good extraction.

### Layer 0 — Gate (reward = 0 if it fails)

- valid JSON
- valid schema (`entities: list[str]`, `relations: list[{head, relation, tail}]`)

No partial credit here — if it doesn't parse, nothing downstream is meaningful.

### Layer 1 — Penalties (negative only; remove broken output)

- `P_ground`: head / tail / relation text not found in source text
- `P_consist`: head or tail not present in the `entities` list (penalty only, no reward)
- `P_atomic`: an entity is a multi-entity span joined by comma / " and " -> handles
"head or tail includes multiple entities"
- `P_repeat`: exact-duplicate triples, duplicate entities

These cover format / consistency / segmentation — all the string-checkable failures.

### Layer 2 — Rewards (positive; pull toward good extraction)

Penalties alone collapse to sparse output, so these are required:

- `R_quality`: per-triple direction / factuality score. Not solvable by string rules —
use an **NLI (entailment) model or LLM-judge**: does the source sentence entail
`head relation tail`? This is the only thing that catches direction errors.
- `R_coverage`: number of triples the judge accepts (counterweight against collapse).
Only judge-passing triples count, so the model can't farm reward with trivially
grounded triples.

### Aggregation

```
if not passes_gate:
    reward = 0
else:
    reward = w_q * R_quality        # core signal
           + w_c * R_coverage       # anti-collapse
           - sum(penalties)         # capped, to remove broken output
```

### Rollout plan

1. **Phase 1**: Layer 0 + Layer 1 only. Cheap and deterministic. Stabilize
  format / consistency first; confirm multi-entity and merged-relation cases go away.
2. **Phase 2**: add `R_quality` (judge). This is the only thing that catches
  direction / factuality, and the most expensive part.
3. Monitor avg triples-per-text each phase — if it drops, raise the coverage weight.

**Principles**

- Rules are *penalties*; judge / coverage are *rewards*. Never reward "didn't break a rule".
- Separate what strings can check (format, atomicity) from what they can't
(direction, factuality) — the latter always needs a learned judge.
- Cap penalties so a single bad triple can't drag the whole reward negative.

## Data & Target Style

The reward design above quietly assumes a **target style**, and our current dataset
contradicts it. This has to be decided before any code.

### What the dataset actually is

`sft_sample_items.md` is **REBEL** — Wikipedia sentences distantly-supervised against
the **closed Wikidata ontology**. Its relations are Wikidata property labels, not text:

- `point in time`, `parent taxon`, `instance of`,
  `located in the administrative territorial entity`,
  `sports season of league or competition`

The base model, by contrast, naturally emits **surface forms** copied from the text:
`was founded by`, `served as the CEO of`, `flows through`. Two different paradigms:

| | Closed / ontology (REBEL) | Open / surface (model's natural output) |
|---|---|---|
| relation source | fixed Wikidata vocab | spans / paraphrases from text |
| appears in source text? | **No** (`point in time` is never in the sentence) | roughly yes |
| canonicalization | solved (that's the point) | unsolved |
| single gold answer? | yes | no |

### The collision

`P_ground` ("penalize if relation text not found in source") and the REBEL vocabulary
are **mutually exclusive**: REBEL relations never appear verbatim in the source, so a
grounding reward would punish exactly the canonical relations REBEL teaches. You cannot
use REBEL gold *and* the grounding reward.

REBEL gold is also **noisy** for a reference-based reward — distant supervision pulls in
relations not stated in the sentence (e.g. `Östergötland -capital-> Linköping`,
`XPath -part of-> XSLT` from sentences that don't assert those facts).

### Decision: Direction B (open / surface), RL-only, no SFT

- **Open / surface extraction.** Do not force the Wikidata vocabulary. The base model
  already produces well-grounded surface relations, and the 3-layer reward above is
  reference-free — it scores grounding + entailment of whatever the model emits, so we
  do **not** need a canonical gold target (which we couldn't author by rule anyway).
- **Drop SFT, RL directly on the base model.** The base model already emits valid
  structured JSON zero-shot, so there's no format-bootstrapping problem for SFT to solve.
  REBEL-style SFT would actively *hurt* — it would teach the closed vocab that the
  grounding reward then penalizes. So: base model -> GRPO directly.
- **REBEL gold becomes irrelevant as a target.** We keep REBEL only as a *source of
  input sentences* for rollouts; its `answer` field is not used (no reference-based
  reward in Direction B).

### Known trade-off, deferred

Open extraction does **not** canonicalize — `founded` vs `was founded by` stay distinct,
and direction stays ambiguous. Canonicalization is deferred to a **separate normalization
stage** (surface relation -> schema, via embedding match or a second model). We do not
fuse it into the RL signal.


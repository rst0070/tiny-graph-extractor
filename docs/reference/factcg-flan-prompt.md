# FactCG's FLAN-Style Prompt

Reference notes for `DeBERTaNLIScorer` (`src/reward/reward.py`), which wraps
`yaxili96/FactCG-DeBERTa-v3-Large` behind the `NLIScorer` protocol. The scorer
reproduces FactCG's exact input prompt; this document explains what that prompt
is, where it comes from, and how to verify it against the upstream source.

## What is a "FLAN-style prompt"?

A **FLAN-style prompt** reformulates a classification task as a natural-language
"fill in the answer" instruction instead of feeding the model a raw structured
input. The name comes from Google's **FLAN** work — *Finetuned Language Models
Are Zero-Shot Learners* (Wei et al., ICLR 2022,
[arxiv.org/abs/2109.01652](https://arxiv.org/abs/2109.01652)) — which fine-tuned
models on hundreds of tasks each rewritten into instruction templates.

Contrast the two ways to run an NLI / entailment check:

| Vanilla NLI classifier | FLAN-style prompt |
| --- | --- |
| Feed a **token pair** `(premise, hypothesis)` via `tokenizer(premise, hypothesis)` — two segments joined by `[SEP]` | Feed **one string** that verbalizes the question in English and lists the answer options |
| Output head has 3 labels (entail / neutral / contradict) | Output is scored over the verbalized options ("Yes" / "No") |

FactCG uses the second form. Even though the deployed model is loaded as a
2-label `AutoModelForSequenceClassification` (not generatively), it was **trained
on this verbalized input**, so we must reproduce the exact string and read
**softmax index 1 = "Yes" = consistent**.

## The prompt template

```
{text_a}\n\nChoose your answer: based on the paragraph above can we conclude that "{text_b}"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is 
```

Broken into its parts:

```
{text_a}                                              ← the premise / source document
\n\nChoose your answer: based on the paragraph above
can we conclude that "{text_b}"?                      ← {text_b} = the claim / hypothesis
\n\nOPTIONS:\n- Yes\n- No                             ← the verbalized label set
\nI think the answer is                               ← answer-priming suffix (trailing space); model scores what follows
```

Notes:

- `text_a` = premise / source document; `text_b` = claim / hypothesis.
- Because the "hypothesis" is embedded inside the prompt as free text (not a
  separate token segment), `truncation="only_first"` correctly trims only the
  premise and never the claim.
- **Byte-for-byte fidelity matters.** The model learned to associate label 1
  with this precise wording; a paraphrased prompt shifts the logits and silently
  degrades scores. Keep the template a frozen constant.

## Where it comes from — FLAN

The original FLAN RTE / NLI template
([`google-research/FLAN`, `flan/templates.py`](https://github.com/google-research/FLAN/blob/main/flan/templates.py)):

```python
("{premise}\n\nBased on the paragraph above can we conclude that \"{hypothesis}\"?\n\n{options_}", "{answer}")
```

FactCG adapted it by:

1. prepending `Choose your answer: `,
2. lowercasing to `based on the paragraph above ...`,
3. hard-coding `OPTIONS:\n- Yes\n- No` (the `{options_}` slot),
4. appending its own answer-priming suffix `I think the answer is ` (this suffix
   is **not** in FLAN itself — it is FactCG's addition).

## Upstream references (verified)

**Paper:** *FactCG: Enhancing Fact Checkers with Graph-Based Multi-Hop Data*
(Lei et al., **NAACL 2025**).

- arXiv: <https://arxiv.org/abs/2501.17144>
- ACL Anthology: <https://aclanthology.org/2025.naacl-long.258.pdf>

**Reference implementation:** <https://github.com/derenlei/FactCG>
(the template lives in the repo, **not** on the HF model card).

- `factcg/utils.py:1` — canonical constant used at **inference**:

  ```python
  INSTRUCTION_TEMPLATE = "{text_a}\n\nChoose your answer: based on the paragraph above can we conclude that \"{text_b}\"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is "
  ```

- `factcg/inference.py:193` — where it is applied (`text_a`=premise, `text_b`=claim):

  ```python
  text_list = [INSTRUCTION_TEMPLATE.format(text_a=one_doc, text_b=one_claim)
               for one_doc, one_claim in zip(premise_list, hypo_list)]
  ```

- `factcg/dataloader.py:38` — the **training-side** copy (`options=["Yes, No"]`,
  `text_a`=paragraph, `text_b`=claim). Training entry point: `train.py` / `train.sh`.

**Model weights:** <https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large>
(0.4B-param DeBERTa-v3-large; mirror: `derenlei/FactCG-DeBERTa-v3-Large`).

**FLAN origin of the template style:**

- FLAN paper: <https://arxiv.org/abs/2109.01652>
- Templates: <https://github.com/google-research/FLAN/blob/main/flan/templates.py>

## ⚠️ Training vs. inference discrepancy

The upstream repo is inconsistent between the two paths:

| File | Options substring |
| --- | --- |
| `factcg/utils.py` (inference) | `\n- Yes\n- No` (space after the hyphen) |
| `factcg/dataloader.py` (training) | `\n- Yes\n-No` (**no** space after the hyphen) |

`DeBERTaNLIScorer` follows the **inference** template (`- No`, with the space),
which is authoritative for `yaxili96/FactCG-DeBERTa-v3-Large` and matches how the
published scores were produced. If future scores look off, this whitespace is the
first thing to re-check against upstream.

## How the logits become a score

The scoring core of `DeBERTaNLIScorer.score` is two lines:

```python
with self._torch.no_grad():
    logits = self._model(**inputs).logits
return self._torch.softmax(logits, dim=-1)[0, 1].item()
```

### What `logits` are

`logits` are the model's **raw, unnormalized output scores — one real number per
class, before any softmax**. This model has 2 classes, so:

```python
logits = self._model(**inputs).logits   # shape: [batch_size, 2] → here [1, 2]
# e.g. tensor([[-1.83, 2.41]])
#                 │      └─ index 1 = "Yes" / consistent
#                 └──────── index 0 = "No"  / inconsistent
```

They span the whole real line `(-∞, +∞)`; larger means the model favors that
class more. They are **not** probabilities — they don't sum to 1 and can be
negative. "Logit" comes from *log-odds*: softmax is the inverse of the logit
function, so these are (up to an additive constant) the log-odds of each class.

### Where they come from — the forward pass

`self._model(**inputs)` runs a full forward pass through
`DebertaV2ForSequenceClassification`:

```
input_ids ─► DeBERTa-v3 transformer encoder ─► per-token hidden states  [1, seq_len, 1024]
                                                        │
                                       ContextPooler: first token's hidden
                                       state, dense + tanh, dropout             [1, 1024]
                                                        │
                                       classifier: Linear(1024 → 2)             [1, 2]  ← logits
```

1. **Encoder.** The tokenized FLAN prompt (premise + claim + options) flows
   through the transformer stack. Self-attention lets every token attend to every
   other token, so the pooled representation encodes *how well the claim is
   supported by the premise* — the reason both texts are fed in one string.
2. **Pooling.** DeBERTa-v2/v3 takes the **first token's** hidden state through a
   small dense + `tanh` context pooler, giving one fixed-size summary vector.
3. **Classification head.** A single `Linear(hidden_size, num_labels)` projects
   that vector to `num_labels = 2` numbers — the logits. This is why `__init__`
   sets `num_labels=2` in `AutoConfig`: it sizes this final layer. Fine-tuning
   (cross-entropy loss on the FLAN prompt) shaped the head so index 1's logit is
   high for consistent claims and index 0's is high otherwise.

### From logits to the returned float

- **`softmax(logits, dim=-1)`** turns the 2 raw scores into a probability
  distribution: each in `(0, 1)`, summing to 1.
  `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)`. For the example above,
  `softmax([-1.83, 2.41]) ≈ [0.014, 0.986]`.
- **`[0, 1]`** indexes row 0 (the single batch item), column 1 (the "Yes" /
  consistent class).
- **`.item()`** extracts the Python `float`.

So a returned `0.986` reads as *"98.6% probability the claim is consistent with
the premise"* — the faithfulness score the reward pipeline consumes.

### Why it's done this way

- **Index 1, not `argmax`.** We want a *graded* score in `(0, 1)`, not a hard
  0/1 decision, so a barely-supported claim (0.55) is distinguishable from a
  strongly-supported one (0.98). `argmax` would collapse both to `1`.
- **`softmax` vs. `sigmoid`.** With 2 mutually exclusive classes,
  `softmax([z0, z1])[1] == sigmoid(z1 - z0)`. Only the *difference* of the logits
  matters; adding a constant to both leaves the probability unchanged (the
  "log-odds up to a constant" property).
- **`no_grad()` + `.eval()`.** This is inference, not training.
  `torch.no_grad()` skips building the autograd graph (less memory, faster), and
  `.eval()` (set in `__init__`) disables dropout so the output is deterministic.
  Together they are the standard score-only configuration.

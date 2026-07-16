# GRPO Training Loop Concept

A visual guide to the GRPO loop in [`src/train/grpo.py`](../src/train/grpo.py).
The core idea: **generate a group of answers to the same prompt, score them, and
push the model toward the above-average ones** — no value network, no reference
answers, just relative comparison within the group.

## The main loop

One prompt = one optimizer step.

```mermaid
flowchart TD
    DS[("Dataset<br/>(one prompt)")] --> GEN

    subgraph ROLLOUT["1. Rollout (no grad)"]
        GEN["Generate G completions<br/>same prompt, temperature sampling"]
    end

    GEN --> SCORE

    subgraph REWARD["2. Reward (reference-free)"]
        SCORE["Score each completion<br/>structure · dedup · grounding ·<br/>correctness · coverage (NLI)"]
    end

    SCORE --> CHECK{"All G rewards<br/>identical?"}
    CHECK -- "yes → zero advantage,<br/>no signal" --> SKIP["Skip step"]
    CHECK -- no --> ADV

    subgraph UPDATE["3. Policy update"]
        ADV["Group advantages<br/>A_i = (r_i − mean) / std"]
        ADV --> LOSS["GRPO loss<br/>clipped surrogate − β · KL"]
        LOSS --> STEP["backward → clip grad →<br/>optimizer + scheduler step"]
    end

    SKIP --> DS
    STEP --> DS
```

## Where the three logprobs come from

The loss compares the same completion under three "views" of the policy.
With LoRA, the reference policy is just **the same model with adapters
disabled** — no second model in memory.

```mermaid
flowchart LR
    C["completion tokens"] --> NEW["π_new<br/>model, grad ON"]
    C --> OLD["π_old<br/>= π_new detached<br/>(strictly on-policy)"]
    C --> REF["π_ref<br/>same model,<br/>LoRA adapters OFF"]

    NEW --> R["ratio = exp(new − old)<br/>→ clipped surrogate × advantage"]
    OLD --> R
    NEW --> K["per-token KL(π_new ‖ π_ref)<br/>keeps policy near reference"]
    REF --> K

    R --> L["loss = −mean(surrogate − β·KL)"]
    K --> L
```

## Core elements at a glance

| Element | What it does | Why it matters |
|---|---|---|
| **Group of G completions** | Same prompt, sampled G times | The group *is* the baseline — advantage is "better/worse than my siblings" |
| **Group advantage** | Normalize rewards to zero mean / unit std | Replaces PPO's value network entirely |
| **Reward** | Rule-based checks + NLI grounding of the extracted graph | Reference-free: scored against the source text, not a gold answer |
| **Skip on identical rewards** | If all G score the same, no update | std = 0 → advantages all zero → gradient would be pure noise |
| **KL penalty (β)** | Per-token KL to the adapter-off model | Stops the policy from drifting into reward hacking |
| **Clip (ε)** | Bounds the policy ratio | Inert here (one update per rollout → ratio ≡ 1), kept as a safety net |

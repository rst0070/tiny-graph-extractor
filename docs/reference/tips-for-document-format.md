# Digesting Many AI Documents Without the Cognitive Load

> **TL;DR** — Don't read faster, produce less. Fix the source first (prompt the AI to write
> answer-first, tiered docs), distill only the hot ones, and keep a single index over the many.
> Reading just the three lever headings below gives you the whole guide.

**The problem:** many work branches → many markdown docs → each too long to read, too much to hold in your head.

**The three levers, in order of payoff:**

| Lever | What it fixes | Effort | Payoff |
|-------|---------------|--------|--------|
| 1. Engineer the output | Docs are born digestible | One-time | Every branch, every doc |
| 2. Distill on read | Compress what you must read | Per hot doc | The few that matter |
| 3. Index the corpus | Navigate many branches | One-time + upkeep | Whole system |

---

## Lever 1 — Make the AI write digestible docs

**This is the cheapest, biggest win: you control the prompt, so make every document born answer-first.**

Most of the pain is *extraneous* cognitive load — effort spent finding the point, not understanding it. Working memory is sharply limited; previewing an outline before reading deeply reduces that load, so bake the outline into the document by default. This is the same principle journalism calls the inverted pyramid, the military calls BLUF (bottom-line-up-front), and design calls progressive disclosure: the first sentence is the most important sentence, the first section the most important section.

**Standing template to enforce in your project rules / system prompt:**

- **TL;DR (3–5 lines)** — the conclusion, recommendation, or what changed, stated first.
- **Key decisions / findings** — one line each, the "so what."
- **Detail / rationale** — read only if the TL;DR raises a question.
- **Appendix** — logs, alternatives considered, raw analysis; present but out of the main flow.

**Also tell the model to:**

- Use **descriptive headings** — so the heading list alone reads as a summary.
- Keep sentences short and **chunk** dense material.
- Lead every section with its key point.

> One change, applied once, pays off across every branch and every document.

---

## Lever 2 — Distill each doc once, for only the few that matter

**Process a document once into layers, leave a trail your future self scans in seconds — and skip most docs entirely.**

The method is progressive summarization: highlight the main points, then highlight the best of those highlights, in visually distinct layers. The compression is real — distilled highlights take ~10–20 seconds to scan versus minutes for full text.

**The discipline that people get wrong: don't summarize everything.**

- Use **resonance** as the filter — distill only what genuinely matters now.
- Design the system for the **laziest version of yourself**.
- In practice only ~5% of sources earn a written summary, because a small fraction holds most of the value.
- Applied to branches: let most branch docs stay raw; invest only in **active or high-stakes** ones.

**Your AI shortcut:**

- Offload the middle layers to the model — ask for a 5-line executive summary.
- Better: **query the doc instead of reading it** ("does this plan touch the auth module?").
- But write the final one-line takeaway **yourself** — an external summary only works because of your own context, and writing it is where understanding consolidates into memory.

---

## Lever 3 — Put one index on top of the many docs

**Have a single dashboard that tells you the state of everything; every other doc hangs beneath it.**

You already have the core instinct — persistent markdown that captures plans, progress, and decisions across sessions instead of leaving them in chat history. The missing piece is the layer *above* the files.

- **One index doc (map of content)** — every branch → one-line status → link. The only file you read to orient.
- **One short status doc per branch** — answer-first; long analyses linked below it as appendices. You read the status; you open the analysis on demand.
- **One consistent structure** — predictable naming and layout. Consistency is what keeps a growing pile navigable instead of incoherent.

**Why the upfront effort pays:** distilling and indexing are easy, risk-free work done now, so the hard, risky work later — deciding which branch to act on — is fast. Keep the ammunition ready; decide at the last moment which target to attack.

---

## Where to start

1. Write the **Lever 1 template rule** today — broadest payoff, one-time change.
2. Add a **single index doc** across your branches (Lever 3).
3. Reserve **manual distillation** (Lever 2) for the handful of branches that are actually hot.

---

## Sources

- Cognitive Load Theory in technical writing — chunking, working-memory limits, layered disclosure.
- BLUF / inverted pyramid / progressive disclosure — answer-first structure (Wikipedia; *Recommended practices for technical documentation*; intelligence-writing inverted pyramid).
- Progressive Summarization — Tiago Forte, Forte Labs (*Building a Second Brain*): layers, resonance filter, "design for your laziest self," 5% executive-summary rule.
- Persistent file-based planning for AI agents — durable markdown planning pattern.
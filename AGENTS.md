# Agent workflow

**TL;DR** -- Requirements are GitHub issues (`.github/ISSUE_TEMPLATE/requirement.md`).
Every PR references the issue it implements. Non-trivial work gets a design
doc in `docs/plan/` before code. Tests are tiered; say which tiers you ran.

## Workflow

1. **Start from an issue.** Every unit of work begins as a GitHub issue
   using the "Requirement" template. If no issue exists yet for the work
   you're doing, create one first -- it's the record of *what* and *why*.
2. **Branch and implement.** No rigid branch-naming scheme is enforced
   today; use something short and descriptive of the issue.
3. **Design doc for non-trivial work.** If the change is a new module, an
   architectural change, or anything you'd want to think through before
   writing code, write `docs/plan/YY.MM.DD-topic.md` first, following the
   existing docs in that folder (e.g. `docs/plan/26.05.13-dataset-loader.md`)
   as the template: goals/non-goals, design decisions with alternatives
   considered, a test plan, limitations, future improvements. Trivial
   fixes skip this.
4. **Open the PR against the issue.** The PR description must follow
   `.github/pull_request_template.md` and must reference the issue it
   closes (e.g. `Closes #12`) so GitHub links them and the issue
   auto-closes on merge.

## Testing convention

Tests and manual verification are tiered; PRs touching `src/` should say
which tiers were exercised.

- **Tier 1 -- unit.** Fast, isolated tests under `tests/`. Run via
  `make test` (`pytest tests/`).
- **Tier 2 -- integration.** Multi-component but still automated (e.g. a
  DataLoader run end-to-end against a small fixture). Lives in `tests/`
  alongside Tier 1 unless a design doc says otherwise.
- **Tier 3 -- manual.** Steps that require actually running training/eval
  (real model, real data volume) and can't be automated cheaply. Spelled
  out explicitly in the design doc or PR description, not silently skipped.

## Dev loop

Dependencies are declared in `pyproject.toml` and installed with plain pip
via optional-dependency groups, split by use case: **core** (shared runtime
libs for inference/eval), **train** (GPU training stack: unsloth + wandb),
and **test** (CPU torch + pytest).

- `make install` -- install core + training deps (`pip install ".[train]"`).
- `make install-test` -- install core + test deps with the CPU torch wheel
  (`pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[test]"`);
  this mirrors what CI runs.
- `make test` -- run the test suite.
- `pre-commit run --all-files` (ruff + ruff-format, see
  `.pre-commit-config.yaml`) -- required before pushing; CI enforces it.

## Doc style

Write new markdown answer-first: lead with the conclusion or summary,
details and rationale after. This is already how
`.github/pull_request_template.md` is structured -- match it.

## Comment & Docstring Policy

**Principle: Comments state intent, code states implementation.**

Comments and docstrings must describe *what* a piece of code is for
(its purpose, contract, or direction) — never *how* it works.
The implementation is already the authoritative, always-up-to-date
description of the "how". Duplicating it in prose creates noise and
rots when code changes.

### Rules

1. **One sentence of purpose.** A docstring should be a single sentence
   describing the responsibility of the function/class. Add more only
   for non-obvious contracts (invariants, side effects, units, error
   behavior) — not for logic walkthroughs.

2. **No implementation narration.** Never write comments like
   `# loop through users and filter inactive ones` above a loop that
   visibly does exactly that. If the code is unclear, refactor or
   rename instead of commenting.

3. **No step-by-step comments.** Do not annotate blocks with
   `# Step 1: ...`, `# Step 2: ...`. Extract steps into well-named
   functions if structure needs to be visible.

4. **"Why" comments are welcome.** Comments explaining a non-obvious
   decision, workaround, or constraint (e.g. `# API returns 200 on
   partial failure, so we must check the body`) are valuable — keep them.

5. **Don't comment the obvious.** No comments on trivial assignments,
   imports, or self-explanatory code. Silence is the default;
   a comment must earn its place.

### Examples

Bad:
    def get_active_users(db):
        """Queries the database, iterates over all users, checks the
        is_active flag and last_login date, and returns a list."""

Good:
    def get_active_users(db):
        """Return users eligible to receive notifications."""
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

- `make install` -- install dependencies.
- `make test` -- run the test suite.
- `pre-commit run --all-files` (ruff + ruff-format, see
  `.pre-commit-config.yaml`) -- required before pushing; CI enforces it.

## Doc style

Write new markdown answer-first: lead with the conclusion or summary,
details and rationale after. This is already how
`.github/pull_request_template.md` is structured -- match it.

# Yu-Gi-Oh Rules Assistant

A Python assistant that answers Yu-Gi-Oh rulebook and card-ruling questions using
retrieval-augmented generation (RAG): it finds the relevant rules and rulings, then
has an LLM answer from them. The LLM provider is designed to be swappable.

## Commands
- TODO: setup, run, test all, test one, lint/format, type check (after libraries are picked)

## Architecture
- TODO: map the source package (ingestion, retrieval, LLM provider layer, app entry point)
- `tests/` - TODO: describe test layout and fixtures
- `docs/specs/` - feature specs written with /spec
- `docs/notes/CURRENT.md` - running notes for the task in progress (/handoff)

## Conventions
- All LLM calls go through one provider interface. Never import a vendor SDK outside
  its provider module, so the model can be swapped.

## Definition of done
1. The change does what was asked, including edge cases (empty input, errors).
2. Tests added or updated for changed behavior.
3. The test and lint commands under Commands pass - show the output.
4. No unrelated changes in the diff.

## Compaction
When compacting, always keep: the current goal, the list of files modified, the
test command and its latest result, and any failed approaches to avoid.

## Lessons learned
<!-- Added with /add-rule when Claude makes a mistake. One line each. Prune often. -->

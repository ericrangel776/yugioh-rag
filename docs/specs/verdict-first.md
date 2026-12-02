# Spec: Verdict-first system prompt

## Goal
Fix **exception before the rule** (`docs/specs/eval.md`, "What the `ask` PR showed" #2).
"Can I activate a Trap Card the same turn I Set it?" is answered "Yes, but only if a card or
effect allows it..." when the general rule is **No**, with card-text exceptions. Change only the
wording of `SYSTEM_PROMPT` so yes/no answers open with the general rule and give exceptions after.
Judged by `eval --answers` against `eval/runs/filler-030-answers.json`.

## Baseline (`filler-030-answers.json`, 0.30 cutoff)
- `verdict_ok` 0.80 (8/10). Failures:
  - `trap-set-same-turn`: expected no, got yes ("Yes, but only if..."). This is the target.
  - `set-spell-same-turn`: expected yes, got no. The model misreads the "Counter Trap Cards"
    source. This is a reading error, not answer order, and is not a target here.
- `cites_expected` 0.97, `not_covered` 1.00, `invalid_citations` 0.00, `answer_errors` 0.

## Change
`src/yugioh_rag/answer.py` `SYSTEM_PROMPT`: replace the last sentence ("Give the direct answer
first, then a short explanation.") with:

> For a yes/no question, begin with Yes or No for the general rule the sources state, even if
> some cards or effects are exceptions; then give a short explanation and list any exceptions
> after it. For other questions, give the direct answer first, then a short explanation.

Every other instruction stays: cite with [n], "do not answer from memory", the not-covered
wording, and what each source type is for. The not-covered and citation checks depend on them.

## Measurement
- DeepSeek runs at temperature 0 but is not guaranteed deterministic. Run the current prompt
  once more (`prompt-before-2.json`) to see the run-to-run noise. Run the new prompt twice
  (`verdict-first-1.json`, `verdict-first-2.json`).
- Targets, met in **both** new runs:
  - `trap-set-same-turn` verdict is `no`
  - `verdict_ok` >= 0.90
  - `cites_expected` >= 0.97, `not_covered` 1.00, `invalid_citations` 0.00, `answer_errors` 0
  - retrieval metrics unchanged
- If the targets are missed after two wording attempts, stop and report the numbers.

## Out of scope
- Changes to the verdict parser, eval metrics, or question labels.
- Model or temperature changes.
- Prompt tuning for `set-spell-same-turn` (a reading error).
- Few-shot examples, or a separate verdict field in the output.

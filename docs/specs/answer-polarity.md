# Spec: Answer yes/no as the question asks (round 2, spec 2)

## Goal
Fix a wrong verdict where the model gets the content right but answers a flipped question.
`nickname-called-by-hand-copy` asks "does that effect work?" and the answer opens "Yes. Under the
general rule, the effect of another copy with the same original name would be negated." It
answers "is it negated?" instead, so the verdict is yes when it should be no (4 of 4 runs since
aliases). Change only the wording of `SYSTEM_PROMPT` so the Yes/No answers the question exactly
as asked. Part of `docs/specs/round-2.md`, finish line v2 (A2 verdict ≥ 26/28).

## Baseline
- Hard set: `eval/runs/final-hard-answers-1.json` and `-2.json` (round 1 final). Verdict 25/28,
  cites 0.94, invalid citations 0.00, errors 0, identical in both runs. Verdict misses:

  | question | cause | prompt can fix it? |
  |---|---|---|
  | `nickname-called-by-hand-copy` | right content, flipped polarity ("Yes ... negated") | yes, the target |
  | `droll-cost-refund` | the Glossary chunk with the cost-refund rule is rulebook #9 (distance 0.319), never in context; "not covered" is right for what the model gets | no, retrieval |
  | `beginner-removed-card-next-game` | retrieval miss | no |

- Main set: `eval/runs/source-order-answers-1.json` and `-2.json`: cites, verdict, not_covered
  all 1.00, invalid citations 0.00, errors 0. The prompt hasn't changed since then, and later
  retrieval changes left the main set's hits identical.

## Change
`src/yugioh_rag/answer.py` `SYSTEM_PROMPT`: add one sentence right after the yes/no sentence:

> The Yes or No must answer the question exactly as asked: if it asks whether something works,
> happens or is allowed and the sources say it is negated, prevented or not allowed, begin with No.

Every other phrase stays verbatim (citations, "do not answer from memory", the not-covered
wording, rule before exceptions). The wording is general: no card names and no phrases from eval
questions. If the first wording misses the gate, one second wording may be tried; that's all.

## Gate (decided before any run)
Adopted only if **all** of these hold in **both** runs of each set.
- **Hard set** (`eval --questions eval/hard.jsonl --answers`, two runs): verdict ≥ 26/28 with
  `nickname-called-by-hand-copy` = no; no question whose verdict was correct in the baseline
  flips; cites a labeled source ≥ 0.94; invalid citations 0.00; errors 0. Retrieval metrics
  identical to the baseline (nothing in retrieval changes).
- **Main set** (`eval --answers`, two runs): cites, verdict and not_covered all 1.00; invalid
  citations 0.00; errors 0.
- **Follow-ups:** not run. This change touches neither retrieval nor the follow-up rewrite.

If both wordings miss, the prompt is reverted and this counts as gate miss #1 under D2.

## Out of scope
- "Combine a card ruling with a general rule" from `round-2.md`: the one case behind it
  (`droll-cost-refund`) is a retrieval miss, and pushing the model to combine would invite
  answering from memory.
- Retrieval, the verdict parser, eval metrics, question labels, model or temperature.
- Few-shot examples.

## Steps
1. This spec and the `round-2.md` update (Spec 1 dropped, Spec 2 narrowed), committed before any
   gate run.
2. Prompt sentence and a test that it comes after the yes/no sentence.
3. Gate runs: `eval/runs/polarity-hard-{1,2}.json`, `polarity-main-{1,2}.json`; per-question
   verdict diff against the baseline.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- The four gate runs above.

## Result
**Gate missed with both wordings.** The prompt is reverted (`4966b81`), so `SYSTEM_PROMPT` is
the same as on main. This is gate miss #1 under D2 (spec 2 of 4; spec 1 was dropped before any
run and isn't counted).

| wording | hard verdict, run 1 / 2 | `nickname-called-by-hand-copy` | other changes | main set |
|---|---|---|---|---|
| 1: "must answer the question exactly as asked: ... negated, prevented or not allowed, begin with No" | 24/28 / 25/28 | yes / yes | `chimera-cyber-jar` flipped to yes in run 1 | run 1: all 1.00, no per-question change (run 2 stopped once wording 1 had missed) |
| 2: "answers the question itself, not whether a rule applies: Yes means what the question asks about does happen or is allowed, and No means it does not" | 25/28 / 25/28 | yes / yes | none | not run (the hard set already missed) |

Cites 0.94, invalid citations 0.00 and errors 0 in every run, and retrieval was identical to the
baseline. Runs: `eval/runs/polarity-w1-*`, `polarity-w2-*`.

What the answers show. With wording 1 the model still opened with Yes to agree with the general
rule: "Yes. Under the general rule, the effect does not work, it is negated." With wording 2
it contradicts itself in both runs: "Yes. The effect of the other copy ... does not work, it is
negated." Its content is right each time and only the first word is wrong. The question has two
clauses ("If they activate ... does that effect work?"), and the model seems to answer Yes to the
"if" part. A prompt sentence doesn't fix it, and a narrower one would be fitting one question.

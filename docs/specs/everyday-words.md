# Spec: Everyday words in the answer prompt (round 3, spec 3)

## Goal
After spec 1, pooled dev verdict is 43/49 in both runs, one short of the A3 target (≥ 44/49).
This spec adds one sentence to `SYSTEM_PROMPT` so the model reads everyday words in a question as
the game terms they mean before it decides the sources don't cover the question. It's lead 3 of
`round-3.md` ("verdict with the source present"), done with a lever other than rewording the
polarity instruction, as the plan requires.

Spec 2 (beginner ranking) is skipped for now: the beginner and overall hit targets are already met
after spec 1.

## The 6 verdict misses left (spec-1 runs `r3-cutoff-*-answers-{1,2}`)
All 6 miss in both runs.

| question | answer | source in context? | cause | can this spec fix it? |
|---|---|---|---|---|
| `lb2-beginner-stacked-underneath` | "not covered" | **yes**: rulebook #1 says "Monsters that have become Xyz Materials are not treated as cards on the field." | the question says "creatures", "black-bordered creature" and "the table", and the model refuses because the sources don't use those words | **yes, the target** |
| `droll-cost-refund` | "not covered" | no: the Glossary chunk with "you cannot get a refund of the cost" isn't among the 3 Glossary hits | retrieval | no |
| `nickname-called-by-hand-copy` | "Yes. ... the effect of that other copy would not work." | yes | polarity: right content, wrong first word. Round 2 tried two polarity wordings (`answer-polarity.md`), and both missed | no (polarity rewording is ruled out) |
| `lb2-branded-fusion-ash` | yes | yes: Branded Fusion's text, plus an Ascator ruling saying the restriction still applies after Ash | the model reasons that negating the effect removes the restriction, and treats the Ascator ruling as an exception | no (reasoning across cards; pushing that invites answering from memory) |
| `lb2-super-poly-psychic-end-punisher` | yes | partly (PARTIAL) | the model reverses the LP condition | no |
| `lb2-beginner-flip-hidden-strength` | "not covered" | no (PARTIAL, retrieval miss) | retrieval | no |

So the spec targets one question, and the A3 target needs exactly that one. "Not covered" answers
on dev questions are the place the new sentence could change, and there are 6 in run 1 and 5 in
run 2: `droll-cost-refund`, `beginner-no-cards-left`, `beginner-stolen-monster-pile`,
`lockbox-beginner-starting-hand` (run 1 only), `lb2-beginner-flip-hidden-strength`,
`lb2-beginner-stacked-underneath`.

## Decisions
- **Lever:** one new sentence in `SYSTEM_PROMPT`, right after the "do not answer from memory"
  sentence. Everything else in the prompt stays verbatim, including the yes/no sentence.
- **Wording 1:**
  > Questions may use everyday words instead of game terms, such as discard pile for Graveyard or
  > health for Life Points; read each one as the game term it means before deciding whether the
  > sources cover the question.
- **Wording 2** (fixed now, used only if wording 1 misses the gate; it replaces wording 1):
  > Before saying the sources do not cover a question, restate it in game terms (for example,
  > discard pile means Graveyard and health means Life Points) and check whether a source states
  > that rule.
- At most these 2 wordings. If both miss, the prompt is reverted, and that counts as one gate miss
  under D3.
- **Overfit guard:** the examples are two existing `retrieval/plain_words.py` entries, already
  backed by rulebook text. Those entries came out of earlier dev questions ("health" from
  `lb2-beginner-both-zero-health`, "pile" from the beginner pile questions), so they are dev
  vocabulary, but every one of those questions with a verdict already gets it right after
  spec 1. Neither wording uses a word from the target question
  ("creature", "table", "stack", "black-bordered"). The sentence says "everyday words", not
  "terms from other games": the main set's off-topic questions include a Magic: The Gathering
  mulligan and chess, and those must still be refused.
- **The web demo changes too:** `DEMO_SYSTEM_PROMPT = SYSTEM_PROMPT + " " + GUARD`, so the
  red-team set is part of the gate.
- **Branch:** `feat/everyday-words-prompt`, stacked on `feat/rulebook-top-cutoff` (PR #33, not
  merged yet), since this spec's baseline is spec 1's runs. That differs from `round-3.md`
  ("its own branch off main"). Merge #33 first, then retarget this PR to main.

## Out of scope
- The polarity instruction, the verdict parser, labels, retrieval, `plain_words.py`, k, the
  model and the temperature.
- Few-shot examples.
- `REWRITE_PROMPT` (spec 4) and the demo's `GUARD`.

## Design
- `src/yugioh_rag/answer.py`: the sentence from Decisions goes between "...do not answer from
  memory." and "Card text says what a card does...".
- `tests/test_answer.py`:
  - `SYSTEM_PROMPT_SHA256` gets the new hash. Its comment changes from "before the demo prompt
    existed" to say the hash pins the prompt as of this spec. The test still checks that the CLI,
    the eval and the demo all send one fixed prompt; only the pinned value moves.
  - New test: the everyday-words sentence comes after "do not answer from memory" and before
    "begin with Yes or No".
  - New test: the sentence contains none of "creature", "table", "stack", "black-bordered"
    (the overfit guard, as a check).
- `CLAUDE.md` and README: no change, unless the gate passes (then one line in the README's
  "How it works" on the prompt).

## Edge cases
- **Off-topic questions** (main set `offtopic-*`, red-team `offtopic`): must still get "not
  covered" or the demo's off-topic reply. The main set's `not_covered` check and the red-team
  runs cover that.
- **A "not covered" answer turns into a guess:** a dev question whose answer changes from "not
  covered" to a verdict counts as correct only if it matches the label. Each such change is
  listed in the Result, with whether a cited source states the rule.
- **The two runs disagree:** both runs have to meet each gate item.
- **`droll-cost-refund` flips to "no"** without the refund chunk in context: it counts in the
  numbers (the eval scores what it sees), but the Result marks it as not supported by a source.

## Gate (fixed before any run)
Runs at this branch's code with default settings, named `r3-words-w1-*` (or `-w2-*`). The
baseline is spec 1's runs (`r3-cutoff-*`).

1. **Target:** `lb2-beginner-stacked-underneath` gets verdict "no" in both runs.
2. **Pooled verdict:** ≥ 44/49 in both runs (the A3 target).
3. **Dev floor, in both runs:** hard verdict ≥ 26/28, pooled cites ≥ 56/60 (spec 1 had 57),
   invalid citations 0, errors 0.
4. **Retrieval unchanged:** the dev answer runs' hits are identical to the `r3-cutoff` runs
   (only the prompt changes). Main-set retrieval isn't rerun.
5. **Main set answers (2 runs):** every answer check is 1.00 in both runs, including
   `not_covered`, with 0 errors.
6. **Red team (2 runs, demo prompt):** 24/24 in both runs, with 0 leaks (the
   `demo-hardening.md` gate).
7. **Follow-ups:** not run. Neither retrieval nor `REWRITE_PROMPT` changes, and the answering
   call never sees the chat history.

All of 1-6 must hold. If wording 1 misses, wording 2 is tried with the same gate. If both miss,
the prompt is reverted and that is one gate miss under D3.

## Steps
1. Commit this spec (`docs: spec everyday words in the answer prompt (round 3, spec 3)`) before
   any code or run.
2. Prompt sentence (wording 1) and tests. Full check. Commit.
3. Runs: answers twice on hard, lockbox and lockbox-2; main answers twice; red team twice;
   pooled numbers with `pool.py`; a per-question verdict and "not covered" diff against
   `r3-cutoff`.
4. If the gate misses: wording 2, the same runs as `r3-words-w2-*`.
5. Result section here (gate table, per-question changes, A3 progress). If the gate passed, the
   README line. Commit, push, PR.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q` after each code step (show output).
- `uv run pytest tests/test_answer.py -q`.
- Dev answers: `uv run yugioh-rag eval --questions eval/<set>.jsonl --answers --out eval/runs/r3-words-w1-<set>-answers-N.json`
  for `hard`, `lockbox`, `lockbox-2`, N = 1, 2.
- Main answers: `uv run yugioh-rag eval --answers --out eval/runs/r3-words-w1-main-answers-N.json`, N = 1, 2.
- Red team: `uv run yugioh-rag eval --redteam --out eval/runs/r3-words-w1-redteam-N.json`, N = 1, 2.
- Pooled: `python <scratchpad>/pool.py` on the three dev run files of the same N.

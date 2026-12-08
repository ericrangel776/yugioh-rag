# Spec: Tuning round 3 (used lockboxes as dev data, sealed lockbox-3, finish line v3)

## Goal
Round 2 met its finish line on the hard set, but its blind lockbox flagged overfitting (hit 0.75,
verdict 4/9 corrected; `docs/specs/round-2.md`, Result). Round 3 works on the leads that lockbox
exposed. The two used lockboxes are promoted to dev data, because they hold the only questions
near the 0.30 cutoff, and a new sealed lockbox-3, written by the user, becomes the only held-out
check. The finish line below is fixed **before** any round-3 run.

## Out of scope
- Editing any frozen set: `eval/questions.jsonl`, `eval/hard.jsonl`, `eval/lockbox.jsonl`,
  `eval/lockbox-2.jsonl`, `eval/followups.jsonl`, `eval/lockbox_2_sealed.txt`, and
  `eval/lockbox_3_sealed.txt` once it is committed.
- A different embedding model, a reranker (`rulebook-rerank.md`) or a new LLM provider. If a
  lead turns out to need one, that spec is dropped before any run. A drop doesn't count as a
  spec or a gate miss, and the reason is recorded here.
- Claude writing new dev questions. The dev data is the three existing sets only.
- Pooling the sets in code. "Pooled" numbers are sums over the three per-set `--out` JSONs,
  computed by a scratchpad script that isn't committed.

## Dev data (decided)
| set | questions | with a verdict | beginner | used for |
|---|---|---|---|---|
| `eval/hard.jsonl` | 34 | 28 | 6 | dev (as in rounds 1-2) |
| `eval/lockbox.jsonl` (round 1, used) | 14 | 12 | 3 | **dev from round 3 on** |
| `eval/lockbox-2.jsonl` (round 2, used) | 12 | 9 | 5 | **dev from round 3 on** |
| pooled | 60 | 49 | 14 | finish line A3 |

The files stay frozen. Only their role changes. The CLAUDE.md line "Don't tune against it" for
`eval/lockbox.jsonl` is updated to say both used lockboxes are round-3 dev data.

Retrieval measured on 2026-12-04 at `7294c65` (current code, default settings):
- hard: hit 0.97 (miss `beginner-no-cards-left`);
- lockbox: hit 0.86 (misses `lockbox-beginner-starting-hand` (ranking) and
  `lockbox-beginner-mix-pile` (cutoff));
- lockbox-2: hit 0.75 (misses `lb2-beginner-both-zero-health` (cutoff),
  `lb2-beginner-zero-strength-fight` (cutoff, no hits at all) and
  `lb2-beginner-flip-hidden-strength` (PARTIAL, Book of Moon not retrieved));
- pooled: hit **54/60 (0.90)**, beginner **8/14**.

## Leads and spec order (decided: retrieval first)
At most 4 specs. Each one gets its own spec file written with /spec, a gate fixed before its
runs, and its own branch off main.

1. **Rulebook cutoff** (`retrieval/search.py`, `config.py`). The evidence is 3 blind boundary
   cases where the labeled chunk is rulebook #1 or #2 but gets cut: `mix-pile` 0.315/0.322,
   `both-zero-health` 0.317, `zero-strength-fight` 0.303. The constraint, from the round-2
   simulation: a plain rulebook threshold of 0.32 raises main off-topic hits from 1.40 to 1.80
   (`offtopic-chess` rulebook #1 is 0.33, `offtopic-pokemon` is 0.358). The options are the
   spec's own decision (for example a rulebook-only threshold, or keeping rulebook #1 up to about
   0.33 under an on-topic test). Gate floor: recover ≥ 2 of the 3 boundary cases, main off-topic
   `not_covered` 1.00, and main `offtopic_hits` no higher than baseline.
2. **Beginner ranking.** The labeled chunk is outside the rulebook top 5 even with no cutoff:
   `beginner-no-cards-left` and `lockbox-beginner-starting-hand`. `lb2-beginner-flip-hidden-strength`
   is a card_rulings miss and PARTIAL. Levers that are in scope: `plain_words.py` entries, the
   per-source k, and chunking. Overfit guard: a new plain-word entry must be a general synonym
   backed by rulebook or Glossary text, not just a copy of a dev question's wording.
3. **Verdict with the source present** (`SYSTEM_PROMPT` in `answer.py`). Cases:
   `lb2-branded-fusion-ash` (says yes, expected no), `lb2-beginner-stacked-underneath` ("not
   covered" with the chunk at #1), `lb2-super-poly-psychic-end-punisher` (PARTIAL), and the hard
   set's 2 verdict misses. Round 2's polarity spec missed with two wordings
   (`answer-polarity.md`), so this spec has to try a different lever than rewording the polarity
   instruction, and it gets at most 2 wordings.
4. **Follow-up rewrite** (`REWRITE_PROMPT` in `conversation.py`). Round 2's unrun spec 3: name the
   card a pronoun refers to (`fu-nibiru-monk`). It is gated on two live `eval --followups` runs.
   It only touches B3, never A3.

**Stop rule D3:** stop after two gate misses in a row, when only data-gap or label misses are
left, or after 4 specs. Then go to C3.

## Sealed lockbox-3 (`eval/lockbox_3_sealed.txt`)
Same procedure as round 2 (`round-2.md`, Sealed lockbox), with these changes:
- **About 25 questions**, since 8 of 20 were dropped as data gaps last time. Format:
  `category | question | expected answer in a few words`. Categories: `beginner` about 7,
  `ruling` about 7, `ruling+rule` about 5, `other` about 6.
- **Mixed verdicts.** At least 8 yes/no questions should expect **yes**, because lockbox-2's
  verdicts were all "no".
- Write them the way a player would ask. Don't check the data to see whether it covers the answer.
- The user commits it **before the first round-3 spec commit**, and
  `git log -- eval/lockbox_3_sealed.txt` shows that. The `leading_verdict` fix (step 2) is an
  eval bug fix, not tuning, so it may land before or after.
- Until C3, Claude doesn't open, grep or run anything on the file.
- At C3 it is converted to `eval/lockbox-3.jsonl` (exact question copies, labels and verdicts
  from `data/processed/chunks.jsonl` only, data-gap drops recorded with reasons, PARTIAL marked in
  `notes`). The user reviews it, it is frozen, the id-uniqueness test in
  `tests/test_evaluation.py` gets `lockbox-3.jsonl`, and the set is run **once**.

## Design

### Step-2 fix: the no-hits answer has no verdict
- `src/yugioh_rag/evaluation.py`, `leading_verdict(text: str) -> Verdict | None`: return `None`
  when `text.strip() == NO_CONTEXT_ANSWER`, before any word parsing. Only the exact constant is
  affected. A model answer like "No, the sources don't cover…" keeps verdict "no", as now.
- `check_answer` needs no change: `verdict_ok` becomes `False` for a verdict question, since
  `None != "yes"/"no"`.
- `tests/test_evaluation.py`: add `(NO_CONTEXT_ANSWER, None)` to the `test_leading_verdict`
  parametrize list, and add a `check_answer` test where a question with `verdict="no"` gets
  `NO_CONTEXT_ANSWER` and ends with `verdict is None` and `verdict_ok is False`.
- Re-scoring past results: a scratchpad script reads every `eval/runs/*.json` and lists the
  questions whose `answer_text` is exactly `NO_CONTEXT_ANSWER` and whose `expected_verdict` is not
  null. Any number reported in the README or a spec Result that changes is corrected there with a
  one-line note. lockbox-2 is already reported as 4/9 corrected, and off-topic questions have no
  verdict, so few or no changes are expected.

### Pooled scoring (scratchpad, not committed)
`pool.py RUN_HARD.json RUN_LB1.json RUN_LB2.json` sums over the `questions[]` of the three
`--out` files:
- hit = questions with `found` non-empty;
- beginner hit = the same, restricted to the `[beginner]` notes prefix (ids are listed in each set);
- cites = `cites_expected` true;
- verdict = `verdict_ok` true out of the questions with `expected_verdict` set;
- invalid = any `no_invalid_citations` false.

It prints these per set, pooled, and pooled without the 2 lockbox-2 PARTIAL questions.

### Run naming (`eval/runs/`, gitignored)
`r3-<step>-<set>-<kind>[-N].json`, for example `r3-base-lb1-answers-1.json` or
`r3-cutoff-main.json`.

## Finish line v3 (decided before any round-3 run)
Done when A3 and B3 hold, then C3 is run once. Or earlier under D3.

**A3, on the pooled dev set, in both answer runs:**
| metric | now | target |
|---|---|---|
| beginner hit | 8/14 | ≥ 11/14 |
| overall hit | 54/60 (0.90) | ≥ 56/60 (0.93) |
| verdict matches (of 49) | 41/49 (step 3) | ≥ 44/49 |
| cites a labeled source | 54/60 (step 3) | ≥ 54/60 |
| invalid citations | 0.00 | 0.00 |
| hard set alone | hit 0.97, verdict 26/28 | hit ≥ 0.97, verdict ≥ 26/28 |

**B3, no regressions** (same as B2):
- **Main set:** hit 1.00, recall ≥ 0.98, MRR ≥ 0.90, evidence 13/13, every answer check 1.00
  including `not_covered`, and `offtopic_hits` ≤ 1.40 (step 3 baseline).
- **Follow-ups:** replaying the saved rewrites (`eval/runs/followups-1/2.json`) through
  `Retriever.search` + `score_retrieval` gives 13/13. The live rewritten hit rate is ≥ 12/13 in
  both runs.
- **Speed:** retrieval stays within 1 s per question on CPU.

**C3, the lockbox-3 run:** retrieval plus two `--answers` runs, once. The overfit thresholds are
written into this spec at labeling time, before the run: pooled dev hit and verdict accuracy
minus 0.15. If lockbox-3 falls below either one, the README says the tuning overfit. Results are
reported with and without PARTIAL questions, by category, and as they come out.

## Baseline (step 3)
Measured 2026-12-04 at `a22761d` (main after step 2, default settings). Runs:
`eval/runs/r3-base-{hard,lockbox,lockbox-2,main}.json`, `r3-base-<set>-answers-{1,2}.json`,
`r3-base-main-answers-1.json`; pooled with the scratchpad `pool.py`.

| | hit | beginner hit | cites | verdict run 1 | verdict run 2 | invalid |
|---|---|---|---|---|---|---|
| hard | 33/34 | 5/6 | 33/34 | 26/28 | 26/28 | 0 |
| lockbox | 12/14 | 1/3 | 12/14 | 11/12 | 10/12 | 0 |
| lockbox-2 | 9/12 | 2/5 | 9/12 | 4/9 | 4/9 | 0 |
| **pooled** | **54/60** | **8/14** | **54/60** | **41/49** | **40/49** | **0** |
| pooled without the 2 PARTIAL | 53/58 | 8/13 | 53/58 | 41/47 | 40/47 | 0 |

- Retrieval is the same in both answer runs, and the 6 misses are the ones listed under Dev data.
- The verdict baseline is the **higher** run (41/49), so the A3 target is ≥ 44/49 in both runs.
  The two runs differ on one question only: `lockbox-magicians-circle-empty-deck` (run 2 says yes,
  expected no).
- Verdict misses in both runs: `droll-cost-refund` (no verdict), `nickname-called-by-hand-copy`
  (yes), `lockbox-beginner-mix-pile` (no verdict, retrieval miss), `lb2-beginner-zero-strength-fight`
  (no hits, no verdict: the step-2 fix), `lb2-beginner-flip-hidden-strength` (no verdict, PARTIAL),
  `lb2-beginner-stacked-underneath` (no verdict), `lb2-super-poly-psychic-end-punisher` (yes,
  PARTIAL), `lb2-branded-fusion-ash` (yes).
- Main set: hit 1.00, recall 0.98, MRR 0.90, evidence 13/13, `offtopic_hits` 1.40; answers:
  cites 1.00, invalid 0.00, `not_covered` 1.00, verdict 1.00, 0 errors.
- Follow-ups: replaying `eval/runs/followups-1.json` and `-2.json` gives rewritten hit 13/13 in both.

## Edge cases
- **No-hits answer on a verdict question:** verdict `None`, `verdict_ok` false (step 2). That
  counts as a miss, not a lucky "no".
- **The two answer runs disagree:** both have to meet each A3 target (as in round 2).
- **PARTIAL questions** (`lb2-beginner-flip-hidden-strength`, `lb2-super-poly-psychic-end-punisher`):
  they count in pooled A3, and results are also reported without them.
- **The hard set improves but a used lockbox drops:** pooled targets plus the hard-set floor
  catch it. A spec gate also fails if any one set's hit rate drops by more than one question.
- **The main set's `first-turn-draw` 4th card_rulings hit flakes** (Duel Tower vs Draw
  Discharge): compare hits across repeated runs before calling it a regression.
- **Live follow-up rewrites vary:** retrieval changes are judged by replaying the saved rewrites.
  Only spec 4 is judged on live runs.
- **A lead needs an out-of-scope lever** (for example a reranker for beginner ranking): drop the
  spec before any run and record why. It isn't a gate miss.
- **Lockbox-3 keeps fewer than 12 questions after data-gap drops:** run it anyway, and report the
  per-question swing (1/n) as a caveat. Don't add questions after the file is opened.
- **Lockbox-3 has no yes-verdict questions left after drops:** report it, and say the verdict
  result only tests "no".

## Steps
0. **Done:** pushed `eval/lockbox-2` and opened PR #23. The user merges it (`--merge`, then
   delete the branch).
1. **Round-3 plan.** Branch `docs/round-3` off main: commit this spec, and update CLAUDE.md
   (the used lockboxes are dev data in round 3, plus the lockbox-3 sealed rule). The user writes
   and commits `eval/lockbox_3_sealed.txt` on this branch, then opens and merges the PR.
   Verify: `git log --oneline -- eval/lockbox_3_sealed.txt` shows a commit, and the full check
   passes.
2. **`leading_verdict` fix.** Branch `fix/no-context-verdict`: the code and tests from Design,
   re-score the saved runs, and correct any reported numbers. Verify: the new tests pass, then the
   full check. PR, merge.
3. **Baseline** (main after step 2, no code change): retrieval on hard, lockbox and lockbox-2;
   two `--answers` runs on each; a main-set retrieval and answer run; a follow-up replay. Fill in
   the "baseline" cells of A3 and the `offtopic_hits` number of B3 in this spec, and commit
   (`docs: record round-3 baseline`).
4. **Spec 1, rulebook cutoff:** `/spec`, gate, branch, runs, Result.
5. **Spec 2, beginner ranking:** the same. Re-measure A3 retrieval after it.
6. **Spec 3, verdict with the source present:** the same, at most 2 wordings.
7. **Spec 4, follow-up rewrite:** the same, gated on two live `eval --followups` runs.
   Check D3 after each spec. If A3 and B3 hold early, skip to step 8.
8. **C3:** open the sealed file for the first time, label `eval/lockbox-3.jsonl`, write the
   overfit thresholds into this spec, have the user review, freeze, add to the id test, then run
   it once.
9. **Record:** a Result section here, a round-3 paragraph in the README, and archive
   `docs/notes/CURRENT.md`.

## Verification
- Every code step: `uv run ruff check . && uv run mypy && uv run pytest -q` passes (show output).
- Step 2: `uv run pytest tests/test_evaluation.py -q -k "leading_verdict or check_answer"`.
- Retrieval per set (offline):
  `uv run yugioh-rag eval --questions eval/<set>.jsonl --out eval/runs/r3-<step>-<set>.json`
  for `hard`, `lockbox`, `lockbox-2`, and `uv run yugioh-rag eval --out eval/runs/r3-<step>-main.json`.
- Answers per set (2 runs, needs `LLM_API_KEY`):
  `uv run yugioh-rag eval --questions eval/<set>.jsonl --answers --out eval/runs/r3-<step>-<set>-answers-N.json`.
- Pooled A3: `python <scratchpad>/pool.py` on the three run files of the same step.
- Follow-ups: a replay of `eval/runs/followups-1/2.json` (retrieval changes) and
  `uv run yugioh-rag eval --followups --out eval/runs/r3-<step>-followups-N.json` twice (spec 4).
- Lockbox-3 sealing: `git log --oneline -- eval/lockbox_3_sealed.txt` lists a commit before the
  first spec-1 commit.

## Specs run and the stop (2026-12-06)
- **Spec 1, rulebook cutoff** (`rulebook-cutoff.md`): gate passed, kept. A3 after it: every
  target met except verdict, 43/49 in both runs (target ≥ 44/49).
- **Spec 3, everyday words in the answer prompt** (`everyday-words.md`): gate missed with both
  wordings, reverted. D3 gate miss #1.
- **Spec 2, beginner ranking:** not written. A read-only check on the real index found it can't
  reach A3: Book of Moon (`lb2-beginner-flip-hidden-strength`, the one verdict question it
  covers) isn't in the card_rulings top 60, and is #19 even with the question in game terms;
  `beginner-no-cards-left` is rulebook #19 at 0.307. Only `lockbox-beginner-starting-hand`
  (rulebook #8) was reachable, with rulebook k 5 -> 8, and it has no verdict.
- **Spec 4** (follow-up rewrite) only touches B3, so it can't reach A3 either.
- **The user decided to stop here and go to C3.** No D3 condition was strictly met (one miss, 2 of
  4 specs), but no in-scope lever was left that could reach A3. **A3 is not met: verdict 43/49,
  one short.** B3 holds.

## C3 labeling (`eval/lockbox-3.jsonl`, frozen before its run)
The sealed file (`c7afb82`, committed before spec 1's first commit `6571b5f`) was opened for the
first time after the stop. The user had asked Claude for a prompt to draft it with another LLM, so
the questions and sealed answers may be LLM-drafted. That is why labels and verdicts come only
from grepping `data/processed/chunks.jsonl`, with no retrieval run, and a sealed answer that the
data doesn't support is dropped. Questions are copied exactly (checked by script). **21 of 25
kept:** 7 beginner, 6 ruling, 4 ruling+rule, 4 other; 17 with a verdict (9 yes, 8 no).

Dropped, because the answer isn't in the data:
| sealed question | reason |
|---|---|
| ruling: Imperm on a monster that Book of Moon flips face-down | no Infinite Impermanence ruling with a face-down target; other cards' rulings go both ways (Amazoness Call applies, Armillyre doesn't) |
| ruling+rule: Dupe Frog used as Link Material | no ruling on Dupe Frog, or on any "When ... you can" effect of Link Material. The sealed answer (misses the timing) is doubtful too; round 2 dropped Peten for the same reason |
| other: Fusion Monster sent from the Extra Deck to the GY, then revived | the "properly Summoned first" rule appears only for Synchro Monsters, in unrelated cards' rulings (Blue-Eyes White Dragon's Malefic note, Blackwing - Gram); nothing for Fusion Monsters |
| other: Tokens as Synchro Material | not stated anywhere; only cards whose Tokens "cannot be used as Synchro Material" (the rulebook says Tokens can be Link Material) |

Labeling notes:
- **PARTIAL:** `lb3-main-phase-2-no-battle`. The Main Phase 2 section says "If you conducted your
  Battle Phase, your turn moves to Main Phase 2 afterwards", but not outright that skipping the
  Battle Phase skips it. Results are reported with and without it.
- **From card text alone:** `lb3-kashtira-fenrir-self` (no ruling; the search has no "except
  Kashtira Fenrir" clause).
- **Rule plus a ruling on another card:** `lb3-skill-drain-pankratops` (Skill Drain's Exiled
  Force ruling plus Pankratops tributing itself), `lb3-veiler-called-by-chain` (Called by the
  Grave's Maxx "C" ruling plus reverse chain resolution).
- **Different reason, same answer:** `lb3-triple-tactics-talent-choose`. The sealed answer says
  "does not say target"; the data's reason is the Glossary's semi-colon rule.
- **No verdict** (not yes/no questions): equal ATK, empty deck, Triple Tactics Talent, deck sizes.
- Nicknames in questions: mst, Ash, imperm (dropped), Called by, Veiler, S:P.

**Overfit thresholds, fixed before the run** (pooled dev after spec 1: hit 57/60 = 0.95, verdict
43/49 = 0.88): the README says the tuning overfit if lockbox-3's hit rate is below **0.80** or
its verdict accuracy is below **0.73**. Caveats: with 21 questions one question moves the hit rate
by about 0.05, and with 17 verdicts one moves verdict accuracy by about 0.06.

**The run** (once, at spec 1's code): retrieval, then two `--answers` runs:
`uv run yugioh-rag eval --questions eval/lockbox-3.jsonl --out eval/runs/r3-c3-lockbox-3.json`,
`... --answers --out eval/runs/r3-c3-lockbox-3-answers-{1,2}.json`. Results are reported as they
come out, with and without the PARTIAL question, and by category.

## Result (2026-12-06)
**Round 3 stopped one verdict short of A3; the blind lockbox-3 shows no overfit.**

Dev data (pooled hard + lockbox + lockbox-2, 60 questions; the two answer runs agree except the
baseline verdict, 41 and 40), before and after the kept change (spec 1, the top rulebook hit's
0.025 cutoff margin):
| | hit | beginner hit | cites | verdict (of 49) | invalid |
|---|---|---|---|---|---|
| round-3 baseline | 54/60 | 8/14 | 54/60 | 41 / 40 | 0 |
| after spec 1 | 57/60 | 11/14 | 57/60 | 43 / 43 | 0 |
| A3 target | ≥ 56/60 | ≥ 11/14 | ≥ 54/60 | ≥ 44 | 0 |

B3 holds: main set unchanged (hit 1.00, recall 0.98, MRR 0.90, evidence 13/13, `offtopic_hits`
1.40, answers all 1.00), follow-up replay 13/13, retrieval under 1 s per question.

**C3, lockbox-3 (run once at `c47cd65`, spec 1's code; the two answer runs are identical):**
| | hit rate | cites a labeled source | verdict | invalid citations |
|---|---|---|---|---|
| pooled dev (tuned on) | 0.95 | 0.95 | 43/49 (0.88) | 0.00 |
| lockbox-3, all 21 | **0.95** (20/21) | 0.95 | **15/17 (0.88)** | 0.00 |
| lockbox-3, without the PARTIAL one | 0.95 (19/20) | 0.95 | 15/16 (0.94) | 0.00 |

By category: beginner hit 7/7 and verdict 5/5, ruling 5/6 and 6/6, ruling+rule 4/4 and 2/3,
other 4/4 and 2/3. The hit rate (0.95 ≥ 0.80) and verdict accuracy (0.88 ≥ 0.73) are both above
the thresholds fixed before the run, so **the README does not flag the tuning as overfit.**

The misses:
- `lb3-ash-macro-cosmos` (retrieval miss, verdict still right): both cards are named, and all 4
  card_rulings slots went to Macro Cosmos's rulings, so Ash's ruling with the Macro Cosmos Q&A
  wasn't kept. The answer's "yes" rests on the card texts, and it cites no labeled source.
- `lb3-grapha-twin-twisters-cost` (verdict yes, expected no): Grapha and Twin Twisters are named,
  so the named cards' chunks replace other card hits, and the "Dark World" archetype ruling
  ("When discarded by a cost, ... do not activate") isn't retrieved. The answer then says a
  discard for a cost counts as "by a card effect", which no source says.
- `lb3-main-phase-2-no-battle` (PARTIAL; verdict yes, expected no): the model reads the
  rulebook's garbled turn-structure flowchart as Main Phase 2 coming after a skipped Battle Phase.

Caveats:
- 21 questions: one question moves the hit rate by about 0.05, one verdict by about 0.06.
- The set may be LLM-drafted (see C3 labeling), and 4 of its 25 sealed answers had no support in
  the data. Its beginner questions are mostly turn-structure basics (7/7 hit), unlike the
  round-1 and round-2 lockboxes, whose beginner misses drove this round.
- The two blind lockboxes before this one each flagged the 0.30 cutoff. In this one no question's
  top rulebook hit falls in the margin (0.30-0.325; checked after the run, no cutoff), so it
  neither confirms nor contradicts spec 1.

Leads for a later round (which needs a new sealed set): when two or more cards are named, share
the card_rulings slots between them; let an archetype's ruling page ("Dark World") compete with a
named member card; yes/no polarity (`answer-polarity.md`, `everyday-words.md`); and answers from
memory when retrieval misses (`lockbox-beginner-starting-hand` opens "You draw 5 cards" with no
source).

# Spec: Tuning round 2 (sealed lockbox, finish line v2)

## Goal
Round 1 (`docs/specs/hard-eval.md`, Outcome) ended with these numbers:
- hard set: hit 0.94, cites 0.94, verdict 25/28;
- round 1 lockbox: hit 0.86, verdict 11/12. That lockbox is now used up.

Round 2 works on the leads round 1 left open, judged against a finish line written down **before**
any round-2 run. It ends with a lockbox the person tuning has never read.

## Leads (from round 1)
| lead | evidence |
|---|---|
| The 0.30 distance cutoff drops correct rulebook hits for casual wording | `lockbox-beginner-mix-pile`: THE GAME MAT and Glossary rank #1/#2 in the rulebook at 0.315/0.322, and both are cut |
| The answer doesn't combine a card ruling with a general rule | `droll-cost-refund`: both sources retrieved, answer "not covered" (4 of 4 runs) |
| Wrong verdict with the right source retrieved | `nickname-called-by-hand-copy`: "yes", expected "no" (4 of 4 runs since aliases) |
| The follow-up rewrite can drop the card a pronoun refers to | `fu-nibiru-monk`: "when it resolves" became "when its effect resolves" (1 of 3 live runs) |
| Plain words for game terms | "pick up" for draw, "removed from the game" for banished |

## Sealed lockbox (`eval/lockbox_2_sealed.txt`)
In round 1 the same person wrote the fixes and the lockbox, which weakened the nickname check.
Round 2's lockbox is written by the user and stays unread until the finish line.
1. **The user writes** about 20 questions, one per line:
   `category | question | expected answer in a few words`. Categories:
   - `beginner` (plain words, no game terms), about 6;
   - `ruling` (a specific card interaction), about 6;
   - `ruling+rule` (a card ruling plus a general rule), about 4;
   - `other` (anything a player would really ask), about 4.

   The user writes in their own words, without reading `eval/hard.jsonl` or
   `eval/questions.jsonl` first.
2. **The user commits it.** Its commit must come before the first round-2 fix commit, and
   `git log -- eval/lockbox_2_sealed.txt` shows that.
3. **Until step C2**, the assistant doesn't open, grep or run anything on the file. No round-2 spec
   starts before the sealed commit exists.
4. **At step C2** it's converted to `eval/lockbox-2.jsonl`:
   - questions are copied exactly;
   - labels and verdicts come from `data/processed/chunks.jsonl` only, with no retrieval run;
   - a question whose answer isn't in the data is dropped, with the reason recorded;
   - the user reviews the labels, they're frozen, and the set is run **once**.

   The sealed `.txt` is never edited.

## Spec order
At most 4 specs. Each has its own spec file, a gate fixed before its runs, and its own branch.
1. **Rulebook cutoff.** For example a separate rulebook threshold, or always keeping the best
   rulebook hit unless the question looks off-topic. The gate must keep the main set's off-topic
   behavior (`not_covered` 1.00, off-topic hits not higher).
   **Dropped before any run** (not counted as a spec or a gate miss). A read-only simulation on
   the real index (hard set, main set, replayed follow-up rewrites) found no dev-set signal:
   - The hard set is 32/34, beginner 4/6, with the cutoff at 0.30 and with it off. Both beginner
     misses are ranking misses: the labeled chunk isn't in the rulebook top 5 even with no cutoff
     (`beginner-removed-card-next-game`: Glossary is rulebook #12).
   - A rulebook threshold of 0.32 / 0.33 / 0.35 / 0.37 raises main off-topic hits from 1.40 to
     1.80 / 2.20 / 2.80 / 3.20 (`offtopic-chess` rulebook 0.33, `offtopic-pokemon` 0.358).
   - Keeping the best rulebook hit up to 0.33 when the question is on-topic changes no hard-set
     result.

   The only evidence for it was `lockbox-beginner-mix-pile`, from the used-up round-1 lockbox.
2. **Answer prompt** (`SYSTEM_PROMPT` in `answer.py`): combine a card ruling with a general rule
   instead of answering "not covered", and fix the wrong-verdict case.
   **Narrowed to verdict polarity** (`docs/specs/answer-polarity.md`). `droll-cost-refund` isn't
   a prompt problem: the Glossary chunk with "cannot get a refund of the cost" is rulebook #9
   (distance 0.319), so it never reaches the model, and "not covered" is right for what it gets.
3. **Follow-up rewrite** (`REWRITE_PROMPT` in `conversation.py`): name the card a pronoun refers to.
   Gated on two live `eval --followups` runs, because the rewrite itself is what changes.
4. **Plain-word mapping** before the rulebook search. It's last because it carries the most
   overfit risk.
   **Run before spec 3** (`docs/specs/plain-words.md`), decided by the user after spec 2 missed.
   It's the only remaining lever for beginner 5/6, and possibly for verdict 26/28 as well. Spec 3
   only guards B2.

**Stop rule D2:** stop after two gate misses in a row, when only data-gap or label misses are left,
or after 4 specs. Then go to C2.

## Finish line v2 (decided before any round-2 run)
Done when A2 and B2 hold, then C2 is run once, or earlier under D2.

**A2, on `eval/hard.jsonl` (two answer runs):**
| metric | round 1 final | target |
|---|---|---|
| beginner hit rate | 4/6 | ≥ 5/6 |
| overall hit rate | 0.94 | ≥ 0.94 |
| cites a labeled source | 0.94 | ≥ 0.94 |
| verdict matches | 25/28 | ≥ 26/28 |
| invalid citations | 0.00 | 0.00 |

**B2, no regressions:**
- **Main set:** hit 1.00, recall ≥ 0.98, MRR ≥ 0.90, evidence 13/13, and every answer check
  1.00, including `not_covered` on off-topic questions.
- **Follow-ups:** a replay of the saved rewrites (`eval/runs/followups-1/2.json`) gives 13/13. Live
  rewritten hit rate is ≥ 12/13 in both runs, since the live rewrite varies.
- **Speed:** retrieval stays within 1 s per question on CPU.

**C2, the lockbox run:** label, review and freeze `eval/lockbox-2.jsonl`, then run it once
(retrieval and two `--answers` runs).
- If its hit rate or verdict accuracy is more than 0.15 below the hard set's, the README says the
  tuning overfit.
- Its numbers are reported as they come out. They're the round's generalization result, because the
  questions were blind to every fix.

## C2 labeling (`eval/lockbox-2.jsonl`, frozen before its run)
The sealed file was opened for the first time after the finish line was met. Questions were copied
exactly, and labels, verdicts and evidence come from grepping `data/processed/chunks.jsonl`, with
no retrieval run. The user reviewed the decisions below. **12 of 20 questions are kept:** 5
beginner, 4 ruling, 1 ruling+rule and 2 other, including 9 with a yes/no verdict.

Dropped, because the answer isn't in the data:
| sealed question | reason |
|---|---|
| beginner: looking at the opponent's hidden (face-down) cards | the data lists what is public knowledge, but nothing says Set cards are private |
| ruling: Call of the Haunted after Book of Moon flips its monster | no ruling covers Call of the Haunted with a face-down target |
| ruling: Gameciel's Tribute after Solemn Judgment | no ruling on a Tribute paid for a summon procedure; only another card's (Fantastic Striborg) |
| ruling+rule: Sangan banished by D.D. Crow mid-chain | the "must still be in the trigger location" rule isn't in the data |
| ruling+rule: Peten as Synchro Material | no ruling on Peten or "When" effects of Synchro Material outside a chain |
| ruling+rule: Pot of Desires negated, then a second copy | no Pot of Desires ruling, and the sealed answer (yes) conflicts with analogous rulings (Doomcaliber Knight / Snapdragon, Chronomaly Crystal Skull: a negated activation still counts) |
| other: 50-minute round timer in Game 3 | tournament policy isn't in the data |
| other: Maxx "C" in Master Duel vs the TCG | banlists aren't in the data |

Kept but marked PARTIAL in `notes`: `lb2-beginner-flip-hidden-strength` (only card-by-card
examples in Book of Moon's rulings) and `lb2-super-poly-psychic-end-punisher` (the card text gives
the "unaffected" condition, but not that unaffected monsters can't be material). Results are
reported with and without them.

**Overfit thresholds, fixed before the run** (hard set: hit 0.97, verdict 26/28 = 0.93): the
README says the tuning overfit if the lockbox hit rate is below 0.82 or its verdict accuracy is
below 0.78. Caveats: all 9 verdicts are "no", and with 12 questions one question moves the hit
rate by about 0.08.

## Out of scope
- Editing `eval/hard.jsonl`, `eval/lockbox.jsonl`, `eval/questions.jsonl`, `eval/followups.jsonl`
  or the sealed file.
- A different embedding model, a reranker (see `rulebook-rerank.md`) or a new LLM provider.

## Result
Sealed lockbox committed in `a3e3c4c` (2026-12-04), before any round-2 fix. Spec 1 dropped before
any run (see Spec order). Spec 2 (answer polarity): gate missed with both wordings, prompt
reverted; D2 miss #1 (`docs/specs/answer-polarity.md`, Result). Spec 4 (plain words), run
before spec 3: **gate passed** (`docs/specs/plain-words.md`, Result). Hard set: beginner 5/6,
hit 0.97, cites 0.97, verdict 26/28, invalid 0.00 in both answer runs; main and follow-ups
unchanged. **A2 and B2 hold, so the finish line is met.** Spec 3 wasn't run.

**C2 (run once at `b6b1d1b`; both answer runs identical): over the overfit thresholds.**

| | hit rate | cites a labeled source | verdict (as scored) | verdict (corrected) | invalid citations |
|---|---|---|---|---|---|
| hard set (tuned on) | 0.97 | 0.97 | 26/28 (0.93) | 26/28 | 0.00 |
| lockbox-2, all 12 | 0.75 | 0.75 | 5/9 (0.56) | 4/9 (0.44) | 0.00 |
| lockbox-2, without the 2 PARTIAL | 0.80 | 0.80 | 5/7 | 4/7 | 0.00 |

By category: beginner hit 2/5, ruling 4/4, ruling+rule 1/1, other 2/2.

The hit rate (0.75 < 0.82) and verdict accuracy (0.56 < 0.78) are both below the thresholds set
before the run, so the README says the tuning overfit. What the misses show:
- **The 0.30 cutoff, again.** `lb2-beginner-both-zero-health` and
  `lb2-beginner-zero-strength-fight` have the right rulebook chunk at **rulebook #1**, at distance
  0.317 and 0.303. The cutoff drops it, and the second question ends up with no hits at all. That
  is the round-1 lockbox lead (`mix-pile`, 0.315/0.322) that spec 1 was dropped for, after the
  dev set showed no case near the cutoff. Two blind sets now show it, and the dev set doesn't.
- **Scoring artifact.** The no-hits answer "No relevant rules, card text, or rulings were
  found…" starts with "No", so `leading_verdict` scored it as verdict no, which counts as correct
  here. The corrected count is 4/9.
- **Verdict misses with the right source retrieved:** `lb2-branded-fusion-ash` (yes, says Ash
  negates the activation), `lb2-super-poly-psychic-end-punisher` (PARTIAL, yes) and
  `lb2-beginner-stacked-underneath` (not covered, with the chunk at #1).
- `lb2-beginner-flip-hidden-strength` (PARTIAL) is a miss: Book of Moon isn't retrieved.

Leads for a later round (which needs a new lockbox): a rulebook cutoff validated on a set that
has questions near the boundary, the `leading_verdict` artifact, and verdict reasoning when the
source is present.

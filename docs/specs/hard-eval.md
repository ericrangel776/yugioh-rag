# Spec: Harder held-out eval set (`eval/hard.jsonl`)

## Goal
The main eval set (`eval/questions.jsonl`, 59 questions) is at its ceiling: hit rate 1.00, recall
0.98, MRR 0.90, evidence 13/13, and every answer check 1.00. A retrieval or prompt change can't show a
gain on it any more. Add a second, **harder** hand-labeled set and record a baseline on it, so the
next specs have something to measure against. This spec changes no retrieval, prompt or eval code.

## Out of scope
- Any change to `src/`. The set uses the existing format and `eval --questions PATH`.
- Fixing what the baseline shows. The misses go into the next spec (likely card nicknames).
- Per-category metrics in the report. The category is in each question's `notes`. The Result
  section below groups the verbose output by hand. If that turns out to be needed in code, that's a
  separate change.
- Editing `eval/questions.jsonl` or `eval/followups.jsonl`.

## Decisions
- **Same format** as `eval/questions.jsonl` (`id, question, expected, verdict, notes, evidence`),
  so `load_questions`, `validate_labels`, `validate_evidence` and both reports work unchanged.
  The loader rejects unknown keys, so the category is the first word of `notes`
  (`[two-card]`, `[ruling+rulebook]`, `[timing]`, `[nickname]`, `[beginner]`).
- **No overlap** with the main set: no question asks about a ruling the main set already asks
  about. The same card may appear in a different ruling (the nickname questions need well-known
  cards). A test checks that the two sets share no ids.
- **Held out and frozen.** The labels are reviewed by the user before any eval run on the set. After
  that, no question or label is edited, added or removed because of results. A later set can be
  added as a new file.
- **No difficulty target.** The baseline is recorded as it comes out, even if it is high.

## The set (34 questions)
| category | count | what makes it hard |
|---|---|---|
| `two-card` | 8 | Two cards named; the answer is one ruling buried in a long rulings page. 6 have `evidence`, so the right chunk of that card must be retrieved, not just any chunk with the title (the other 2 are worded differently on each labeled page). |
| `ruling+rulebook` | 6 | The answer needs a card ruling (or card text) and a rulebook section (labels in both sources). |
| `timing` | 7 | Chain and timing edge cases (missing the timing, simultaneous triggers, what counts as "battled"), worded without the rulebook's exact terms. |
| `nickname` | 7 | Cards called by community nicknames, abbreviations or a common misspelling ("Imperm", "Veiler", "MST", "Nib", "Called by", "Ash", "Solemn Judgement"). Card-name matching is exact today (`retrieval/card_names.py`). |
| `beginner` | 6 | Plain wording with no game terms ("cards left to pick up", "turn it sideways", "pile of used cards"). |

28 have a `verdict` and 26 have `evidence`. Off-topic questions are not repeated here (the main set
covers them).

### Labeling rules
- Every label is a `(source, title)` that `validate_labels` accepts, and the answering sentence is
  quoted in `notes`, found in `data/processed/chunks.jsonl`, never written from memory.
- Label only titles whose chunks contain the answer. A card named in the question whose page
  doesn't hold the ruling is not labeled, so recall isn't penalized for it.
- `evidence` snippets are copied from the chunk text (short, distinctive, inside one chunk), so
  `validate_evidence` passes.
- Rulings come from Yugipedia's OCG/TCG pages as indexed. If they disagree, the question is dropped.

## Lockbox (`eval/lockbox.jsonl`, 14 questions)
Once tuning uses `hard.jsonl`, it becomes a dev set and stops being a fair test. A small lockbox set
is written now, reviewed and frozen together with the hard set, and **run once**, when the finish
line below is reached. Until then no command is run on it except loading and validation.

| category | count |
|---|---|
| `two-card` | 3 |
| `ruling+rulebook` | 2 |
| `timing` | 3 |
| `nickname` | 3 |
| `beginner` | 3 |

12 have a `verdict` and 12 have `evidence`. Same format and labeling rules as the hard set, and no
ruling repeats one from the main or hard set. The test also checks that none of the three files
share an id.

## Finish line for tuning (decided before any result)
Tuning retrieval and answers is **done when A and B are met, then C is run once**, or earlier under D.

**A. Quality on `hard.jsonl`, in both answer runs:**
| metric | target |
|---|---|
| retrieval hit rate | ≥ 0.90 (at most 3 of 34 miss) |
| recall | ≥ 0.85 |
| hit rate per category | ≥ 0.80 in every category |
| verdict matches the label | ≥ 0.85 (at most 4 of 28 wrong) |
| cites a labeled source | ≥ 0.90 |
| invalid citations | 0.00 |

**B. No regressions:** the main set stays at hit 1.00 / recall ≥ 0.98 / MRR ≥ 0.90 / evidence
13/13 with every answer check at 1.00. Follow-ups, rewritten, keep hit rate 1.00. Retrieval stays
within the 1 s per question budget on CPU.

**C. Lockbox, run once** with the same commands (`--questions eval/lockbox.jsonl`, retrieval and
two `--answers` runs). Its numbers are reported as they come out. If its hit rate or verdict
accuracy is more than 0.15 below the hard set's, the README says the tuning overfit, and any further
tuning needs a new lockbox.

**D. Stop early** (diminishing returns), even if A is not met, when:
- two specs in a row miss their gate;
- every remaining miss is a data gap or a label problem (the ruling isn't in the index, or the
  sources disagree), not a retrieval or prompt fault;
- 4 tuning specs have been done since the baseline.

Then run C and write down what is still missed. If the baseline already meets A and B, go straight
to C.

## Baseline runs (after the user's review, once)
1. `uv run yugioh-rag eval --questions eval/hard.jsonl --verbose --out eval/runs/hard-retrieval.json`
2. `uv run yugioh-rag eval --questions eval/hard.jsonl --answers --out eval/runs/hard-answers-1.json`,
   then again as `hard-answers-2.json` (the LLM isn't deterministic; about 30 calls per run).
3. `uv run yugioh-rag eval` still gives hit 1.00 / recall 0.98 / MRR 0.90 / evidence 13/13.

Results go in "Result" below (overall, per category, list of misses), and a short subsection
in the README's Evaluation section.

## Edge cases
| case | handling |
|---|---|
| A label title doesn't match a chunk | `eval` exits with the validation error; fix before the freeze |
| An evidence snippet spans two chunks | `validate_evidence` fails; pick a snippet inside one chunk |
| A question turns out to be wrong after the freeze | Not edited. Noted in Result and fixed in a new set |

## Steps
1. This spec.
2. Draft `eval/hard.jsonl`; check it loads and validates (`load_questions`, `validate_labels`,
   `validate_evidence` against the chunks), without running retrieval on it.
3. **User review** of questions and labels.
4. Draft `eval/lockbox.jsonl` the same way; **user review**. Freeze both sets in one commit.
5. Test in `tests/test_evaluation.py`: all three committed question files load, and no two share an id.
6. Baseline runs on the hard set only, Result section, README, `CLAUDE.md`.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- `eval --questions eval/hard.jsonl` exits 0 (no label or evidence errors).
- `validate_labels` and `validate_evidence` return `[]` for `eval/lockbox.jsonl` (checked without
  running retrieval on it).
- The main set's numbers are unchanged.

## Result
Baseline at `e1cbc65` (the sets frozen), default settings. The two `--answers` runs gave identical
numbers. The main set is unchanged (hit 1.00 / recall 0.98 / MRR 0.90 / evidence 13/13).

| metric | hard set | finish-line target |
|---|---|---|
| hit rate | 0.82 | ≥ 0.90 |
| recall | 0.80 | ≥ 0.85 |
| MRR | 0.69 | |
| evidence found | 20/26 | |
| cites a labeled source | 0.82 | ≥ 0.90 |
| invalid citations | 0.00 | 0.00 |
| verdict matches | 0.86 (24/28) | ≥ 0.85 |

Per category (grouped by hand from `--verbose`):

| category | n | hit | recall | MRR |
|---|---|---|---|---|
| `two-card` | 8 | 1.00 | 0.94 | 1.00 |
| `ruling+rulebook` | 6 | 1.00 | 0.94 | 0.87 |
| `timing` | 7 | 1.00 | 1.00 | 0.93 |
| `nickname` | 7 | 0.43 | 0.43 | 0.07 |
| `beginner` | 6 | 0.67 | 0.67 | 0.54 |

Finish line A is **not met** (hit, recall, two categories and citations are below target).

Misses:
- **Nicknames (4 of 7 miss):** "MST", "Nib", "Called by" and "Ash" don't match a card name, so
  the card's pages are never searched. "Imperm", "Veiler" and "Solemn Judgement" were found anyway
  (by embedding or BM25). The MST and Ash answers still got the verdict right, from general rules
  or the other card's page, but cited no labeled source.
- **Common words that match a card name:** the card "NEXT" matches the word "next" in "next turn" /
  "next Duel" (`retrieval/card_names.py` lowercases the question). Because a name match replaces
  the other card hits, this hurt `nickname-called-by-hand-copy` and `beginner-removed-card-next-game`.
- **Beginner wording:** "no cards left to pick up" didn't reach Let the Duel Begin! (Victory
  Conditions).
- **Partial recall:** `rai-oh-monster-reborn` missed Solemn Judgment's page and `dark-ruler-chain-trap`
  missed SPELL SPEED, but both still had a hit.
- **Answer-only miss:** `droll-cost-refund` retrieved both labeled sources, and in both runs the
  LLM still answered "not covered" instead of combining the cost ruling with the Glossary's
  no-refund rule.

Next specs, in order of misses fixed: card nicknames/aliases (4), single common-word names needing
case or quotes (2), then the answer prompt for combining sources (1).

## Outcome: tuning stopped, lockbox run once
Two tuning specs were done:
- `card-aliases.md`: adopted (nicknames 3/7 → 7/7).
- `common-word-names.md`: gate missed, kept as a precision fix.

With finish line A met on every target except the beginner category, and stop rule D not yet
triggered (1 miss, 2 specs), the user decided to stop tuning and run step C. Closing the last gap
would have meant fixing wording found in the hard set, which is the overfitting the lockbox checks
for.

Final numbers at `4052c98`. Each answer row is two runs, identical within each set.

| metric | hard (dev) baseline | hard (dev) final | lockbox (run once) | target (A) |
|---|---|---|---|---|
| hit rate | 0.82 | 0.94 | 0.86 | ≥ 0.90 |
| recall | 0.80 | 0.92 | 0.86 | ≥ 0.85 |
| MRR | 0.69 | 0.83 | 0.86 | |
| evidence found | 20/26 | 22/26 | 10/12 | |
| cites a labeled source | 0.82 | 0.94 | 0.86 | ≥ 0.90 |
| invalid citations | 0.00 | 0.00 | 0.00 | 0.00 |
| verdict matches | 24/28 (0.86) | 25/28 (0.89) | 11/12 (0.92) | ≥ 0.85 |
| beginner hit rate | 4/6 | 4/6 | 1/3 | ≥ 0.80 |

Lockbox hit rate per category:

| category | hit rate |
|---|---|
| two-card | 3/3 |
| ruling+rulebook | 2/2 |
| timing | 3/3 |
| nickname | 3/3 |
| beginner | 1/3 |

**Overfit check (C):**
- The lockbox hit rate is 0.08 below the hard set's, and its verdict accuracy is 0.03 above it.
  Both are inside the 0.15 threshold, so the tuning is **not flagged as overfit**.
- The lockbox's 3 nickname questions aren't blind: the same person wrote them and the alias list
  (see `card-aliases.md`). Without them, the lockbox hit rate is 9/11 (0.82).
- The lockbox is small (14 questions): one question is worth about 0.07.

**What's still missed:** beginner wording, on both sets.
- `lockbox-beginner-mix-pile`: the right sections rank #1 and #2 in the rulebook, but at cosine
  distance 0.315 and 0.322 the 0.30 cutoff drops them. The LLM then says "not covered".
- `lockbox-beginner-starting-hand` ("pick up" for draw) and the hard set's
  `beginner-removed-card-next-game` ("removed from the game" for banished) are wording gaps in
  rulebook ranking.
- On the answer side, `droll-cost-refund` (not combining a ruling with the Glossary) and
  `nickname-called-by-hand-copy` (answers "yes", expected "no") still fail.

These are the starting points for any later work. That work would need a **new** lockbox, since this
one has now been used.

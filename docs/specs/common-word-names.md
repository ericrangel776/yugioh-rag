# Spec: Card names that are everyday words

## Goal
After the nickname spec (`docs/specs/card-aliases.md`), the finish line in `docs/specs/hard-eval.md`
is met everywhere except the hard set's beginner category (hit rate 0.67, target ≥ 0.80). One of its
misses, `beginner-removed-card-next-game` ("...for the next Duel?"), and also
`nickname-called-by-hand-copy` ("...during their next turn"), match the card **NEXT**.
`CardNameIndex.match` compares lowercased text, and a name match replaces the other card_text and
card_rulings hits, so the right sources are pushed out.

Audit (offline, every main, hard and follow-up question; the lockbox is not used):
- Of 91 name matches, "next" is the only one that isn't a card the question really names.
- 29 of 861 single-word card titles also appear as ordinary lowercase words in card text or the
  rulebook. Examples: NEXT (441 times), Return (744), Appropriate (75), Forest (7), Wolf (3),
  Storm (1) and CONTAIN! (2).

This is tuning spec 2 of at most 4.

## Out of scope
- Multi-word titles that are everyday phrases (none was found in the audit).
- Nicknames: the alias list already excludes common words by its own rule.
- The follow-up rewrite dropping a card (spec 1 Result) and the beginner question
  `beginner-no-cards-left`, which doesn't involve name matching.

## Decisions
- **Ambiguous title:** a single-word title whose normalized name appears as an all-lowercase word
  (`\b[a-z]+\b` on the raw text) in any rulebook or card_text chunk. It's derived from the data and
  computed when the Retriever loads, with no word list or dependency. Card names inside card text are
  capitalized or quoted, so they don't make a title ambiguous.
- **An ambiguous title matches only when written in the title's exact case, or in quotes** (chosen by
  the user). "next turn" and "Next turn" don't match NEXT, but "NEXT" and `"next"` do. "my face-down
  Appropriate" still matches Appropriate. A known gap: a sentence that starts with "Return ..." still
  matches Return.
- Every other title stays case-insensitive ("raigeki" still matches Raigeki).
- If lowercasing changes the question's length (rare Unicode case folding), ambiguous titles don't
  match. That's the conservative choice.

## Design
### `retrieval/card_names.py`
- `CardNameIndex(titles, aliases=None, common_words: Iterable[str] = ())`.
- `_exact: dict[str, set[str]]` maps each ambiguous normalized name to its title spellings, with
  punctuation removed and case kept ("CONTAIN!" becomes "CONTAIN").
- In `match()`, a span whose name is in `_exact` is accepted only if `_quoted(...)` holds or the
  question's own text for that span, case kept, is in `_exact[name]`.

### `retrieval/search.py`
- When name matching is on, `common_words` is built from the rulebook and card_text chunk texts and
  passed to `CardNameIndex`.

## Edge cases
| case | behavior |
|---|---|
| "during their next turn" | No NEXT match |
| "Next, I attack" | No match (case differs from "NEXT") |
| "Can NEXT be chained?" / `"next"` | Matches NEXT |
| "my face-down Appropriate" | Matches Appropriate |
| "appropriate target" | No match |
| "raigeki" (not ambiguous) | Matches Raigeki, as before |
| Multi-word title | Unchanged |
| `common_words` empty | Same as before |
| `--no-name-match` | No names at all, as before |

## Gate (decided before any run)
The baseline is spec 1's runs (`eval/runs/aliases-*.json`). Adopted only if **all** of these hold.
- **Hard set retrieval:** `beginner-removed-card-next-game` becomes a hit, so the beginner hit rate
  is ≥ 5/6. Nicknames stay 7/7, and the overall hit rate is ≥ 0.97. Every question whose name
  matches didn't change has identical hits.
- **Main set:** the same metrics and identical hits for every question.
- **Hard set answers, two runs:** cites a labeled source ≥ 0.94, verdict ≥ 25/28, invalid
  citations 0.00.
- **Follow-ups:** the saved rewrites in `eval/runs/followups-1.json` and `followups-2.json` are
  replayed through retrieval without calling the LLM and must reach 13/13. A live
  `eval --followups` run is reported but not gated. Spec 1 showed the live rewrite varies between
  runs, which makes it unfair as a gate for a retrieval change.

## Steps
1. This spec.
2. `CardNameIndex` common words, `search.py` wiring, tests, offline audit (only the two "next"
   questions should change).
3. Gate runs, then the Result below, README and `CLAUDE.md`.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- `uv run yugioh-rag search "Do I get it back for the next Duel?"` shows no NEXT hits.

## Result
**Gate missed.** The code is kept as a precision fix, decided by the user, but not counted as a
tuning gain. It's a gate miss under the finish line's stop rule D (spec 2 of 4; 1 miss). Run at
`2e235f3`; 29 titles are treated as everyday words on the real index.

| gate item | result | pass |
|---|---|---|
| `beginner-removed-card-next-game` becomes a hit | still a miss | no |
| beginner hit ≥ 5/6, overall hit ≥ 0.97 | 4/6, 0.94 (unchanged) | no |
| nicknames 7/7 | 7/7 | yes |
| questions whose name matches didn't change | identical hits | yes |
| main set | 1.00 / 0.98 / 0.90 / 13/13 | yes |
| follow-ups, replayed (`followups-1/2.json`) | 13/13 and 13/13 | yes |
| answers | not run: the gate was already decided by retrieval | |

- **Why the hypothesis was wrong:** a name match only replaces card_text and card_rulings hits. The
  false NEXT match never touched the rulebook ranking, which is where this question's label is
  (Glossary). Without NEXT, the rulebook search still puts the right Glossary chunk at #11, and only
  5 rulebook hits are kept. The question says "removed from the game" while the entry is "Banished
  Cards (Previously Remove from Play)". That's a wording gap in rulebook ranking, not name matching.
- **What the change does do:** the two "next" questions no longer match the card NEXT, so
  `nickname-called-by-hand-copy` no longer gets NEXT's pages in its context. No other question in
  the main, hard or follow-up sets changed name matches.
- **Main-set flake again:** `first-turn-draw`'s 4th card_rulings filler hit was Duel Tower again
  (the baseline has Draw Discharge). That question has no name match, so this change can't affect
  it. It's the same nondeterminism noted in `card-aliases.md`. Both times it showed up on the
  first CLI run after a code change. That's only an observation, not checked.

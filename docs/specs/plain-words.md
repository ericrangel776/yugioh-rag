# Spec: Plain-word expansion for the rulebook search (round 2, spec 4)

## Goal
Beginners ask in everyday words ("removed from the game", "pick up a card") that don't appear in
the rulebook, so the right rulebook chunk isn't retrieved. Before the rulebook search, append the
game term for any plain phrase in the question. Part of `docs/specs/round-2.md`, finish line v2:
A2 needs beginner hit ≥ 5/6 (now 4/6) and verdict ≥ 26/28 (now 25/28).
`beginner-removed-card-next-game` misses both, since its answer is "not covered" when the expected
verdict is yes.

The rulebook backs the main entry itself: the Glossary says "Banished Cards (Previously Remove from
Play)".

## Measurements behind the decisions (read-only, real index, cutoff 0.30, names on)
The 8-entry list below was written before measuring. The expanded query was used for the rulebook
only.

| set | base | expanded | questions that trigger a phrase |
|---|---|---|---|
| hard | hit 32/34, beginner 4/6, evidence 22/26 | hit 33/34, beginner 5/6, evidence 23/26 | 3: `beginner-removed-card-next-game` (fixed: Glossary rulebook #5, evidence found), `beginner-no-cards-left` (still a miss), `beginner-turn-sideways` (still a hit) |
| main | 54/54 | 54/54 | none, so hits identical |
| follow-up replays 1 and 2 | 13/13 | 13/13 | none |

**Overfit caveat.** The list is general beginner vocabulary, but its author has read the hard set,
so it isn't blind. The sealed lockbox (C2) is the blind check.

## Decisions
- A hand-written list in `retrieval/plain_words.py`, like `card_aliases.py`. Rules for an entry: a
  common everyday or outdated phrase for one game term; not a card name; matched as whole words,
  case-insensitive.
- **Rulebook source only.** Card text and rulings already use game terms, and name matching keeps
  the original question.
- **Expansion, not replacement:** the original words stay and the terms are appended once each, in
  list order.
- Always on, with no flag. An entry is removed by deleting it.
- The distance cutoff applies as usual, to distances from the expanded query.

## List
| phrase (whole words, any case) | appended |
|---|---|
| remove(d/s/ing) from the game / play | banished |
| pick(s/ed/ing) up | draw |
| discard / used / trash / dead pile | Graveyard |
| turn(s/ed/ing) [one word] sideways | change battle position Defense Position |
| sacrific(e/ed/es/ing) | Tribute |
| health / HP / hit points | Life Points |
| put(s/ting) [a/my/the/that] monster/card down | Normal Summon Set |
| flip(s/ped/ping) [it] over | flip face-up |

## Design
- `src/yugioh_rag/retrieval/plain_words.py`: `PLAIN_WORDS` (compiled pattern, term) and
  `expand_plain_words(query) -> str`.
- `Retriever.search` (`retrieval/search.py`): if `expand_plain_words(query) != query`, the
  rulebook source uses the expanded text's embedding and tokens for its vector and BM25 rankings.
  Every other source uses the original. The expanded text is embedded once per search, and only
  when a phrase matches.
- `Hit`, merge order, CLI, eval and config don't change.

## Gate (decided before any run)
Baselines: `eval/runs/final-hard-answers-1/2.json` (hard), `cw-main.json` (main),
`followups-1/2.json` (saved rewrites). Adopted only if **all** of these hold.
- **Hard retrieval:** beginner ≥ 5/6, overall hit ≥ 0.97. Every question that triggers no phrase
  has identical hits.
- **Main set:** identical hits for every question, so identical metrics. Main answer runs are
  skipped, because neither the hits nor the prompt change.
- **Follow-ups:** the saved rewrites replayed through retrieval reach 13/13 with identical hits.
- **Hard answers, two runs (A2):** verdict ≥ 26/28, cites a labeled source ≥ 0.94, invalid
  citations 0.00, errors 0, and no verdict that was correct in the baseline flips.
- **Speed:** `search` on a triggering question stays within 1 s per question on CPU.

Pass means A2 and B2 hold, so finish line v2 is met and C2 is next. Miss means D2 miss #2 in a
row, the round stops and C2 is next.

## Out of scope
- Plain words for card text or rulings, or for card-name matching.
- Learned or LLM-generated query expansion.
- Changes to the prompt, the cutoff, the eval sets or the labels.

## Steps
1. This spec and the `round-2.md` update, committed before any gate run.
2. Tests first, then `plain_words.py` and the `search.py` wiring.
3. Gate runs: `eval/runs/pw-hard-retrieval.json`, `pw-main.json`, the follow-up replay and
   `pw-hard-answers-{1,2}.json`.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- `uv run yugioh-rag search "One of my cards got removed from the game during the first duel. Do
  I get it back for the next duel of the match?"` shows a Glossary hit with the banished-cards
  rule.

## Result
**Gate passed.** Finish line v2 A2 and B2 hold, so C2 (the sealed lockbox) is next. Run at
`3001ec6`.

| gate item | result | pass |
|---|---|---|
| hard: beginner ≥ 5/6, hit ≥ 0.97 | 5/6, 0.97 (33/34); recall 0.92 -> 0.95, evidence 22 -> 23 of 26 | yes |
| hard: questions with no phrase keep identical hits | only the 3 triggering questions changed | yes |
| main: identical hits | no question triggers a phrase. `first-turn-draw`'s 4th card_rulings filler is Draw Discharge, not Duel Tower: the known flake (it flipped the same way between `aliases-main` and `aliases-main-2` on identical code), and this change can't touch card_rulings | yes |
| follow-ups: replay 13/13, identical hits | 13/13 and 13/13 identical, both runs | yes |
| hard answers, run 1 / 2: verdict ≥ 26/28 | 26/28 / 26/28 | yes |
| cites ≥ 0.94, invalid 0.00, errors 0, no correct verdict flips | 0.97, 0.00, 0, none, both runs | yes |
| speed under 1 s | 0.29 s per triggering search (0.25 s for a plain one) | yes |

`beginner-removed-card-next-game` is now a hit (Glossary rulebook #5), and the answer is "Yes.
Cards that are banished (previously called "removed from play") ... you must return your banished
cards", which is the expected verdict. `beginner-no-cards-left` triggers "pick up -> draw" but is
still a miss: the answer says the sources don't cover it. `beginner-turn-sideways` changed its
rulebook hits but is still a hit with the right verdict.

Round-2 finish line, hard set (two answer runs, identical numbers):

| metric | round 1 final | now | target |
|---|---|---|---|
| beginner hit rate | 4/6 | 5/6 | ≥ 5/6 |
| overall hit rate | 0.94 | 0.97 | ≥ 0.94 |
| cites a labeled source | 0.94 | 0.97 | ≥ 0.94 |
| verdict matches | 25/28 | 26/28 | ≥ 26/28 |
| invalid citations | 0.00 | 0.00 | 0.00 |

Runs: `eval/runs/pw-hard-retrieval.json`, `pw-main.json`, `pw-hard-answers-{1,2}.json`. Recall the
overfit caveat above: the list wasn't written blind to the hard set.

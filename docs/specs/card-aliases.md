# Spec: Card nicknames (aliases) in name matching

## Goal
On the hard set (`eval/hard.jsonl`, baseline in `docs/specs/hard-eval.md`), 4 of 7 nickname
questions retrieve nothing relevant ("MST", "Nib", "Called by", "Ash"): nickname hit rate 0.43.
`retrieval/card_names.py` matches exact card titles only, so a nickname never brings in the card's
pages. Add a hand-written list of common nicknames that resolve to a card title, so a question that
says "Nib" gets Nibiru, the Primal Being's chunks exactly as if it had used the full name.

This is tuning spec 1 of at most 4 under the finish line in `docs/specs/hard-eval.md`.

## Out of scope
- Common words that match a single-word card ("next" matching the card NEXT). That's spec 2.
- Fuzzy or partial matching, typo correction, and aliases derived from data.
- Changing how named cards are ranked or merged (`search.py` stays as it is past the index).

## Decisions
- **Hand-written list** in `src/yugioh_rag/retrieval/card_aliases.py`:
  `CARD_ALIASES: dict[str, str]` (alias -> exact card title). It's reviewed by the user before
  any eval run.
- **Selection rule:** widely used nicknames or abbreviations of competitive staples and classic
  cards (hand traps, generic removal, draw spells, classic traps, a few boss monsters), plus
  spelling variants ("Solemn Judgement", "Droll and Lock Bird"). The list isn't limited to the
  hard set's nicknames.
  - One alias maps to exactly one card. Ambiguous nicknames are left out ("Solemn" could be
    Judgment, Warning or Strike; "Foolish" could be Foolish Burial or Foolish Burial Goods).
  - Common words that usually mean something else in a rules question are left out ("Reborn",
    "Mirror", "Chain").
  - At least 3 alphanumeric characters (the quoting rule applies as for titles).
  - Every target is an indexed title, and no alias is itself a card title. Checked against
    `data/processed/chunks.jsonl` when the list was written. "Duality", "Storm", "Artifact" and
    "Kaiju" are real cards, so they aren't aliases.
- **A real title always wins.** An alias equal to an indexed title is ignored, and so is an alias
  whose target isn't indexed (for example with `fetch --limit`).
- **Always on with name matching.** `--no-name-match` turns both off. There's no new flag or
  setting.
- **Lockbox honesty.** The lockbox was written by the same person who wrote this list, so its 3
  nickname questions aren't blind. When the lockbox is run (finish line C), generalization is
  judged mainly on its other 11 questions.

## Design
### `retrieval/card_aliases.py`
- `CARD_ALIASES: dict[str, str]`, grouped by kind with comments. It holds data only.

### `retrieval/card_names.py`
- `CardNameIndex(titles, aliases: Mapping[str, str] | None = None)`.
  - Builds `{normalized alias: normalized target}`, keeping only aliases whose target is an indexed
    name and which aren't indexed names themselves.
  - `_max_words` also covers aliases.
- `match()` uses the same longest-first scan. At each span it tries a title, then an alias, and
  returns the **target's** normalized name. The result stays in question order without
  duplicates, so "Nib ... Nibiru, the Primal Being" gives one entry. The quoting rule
  (`_needs_quotes`) applies to the matched text.
- `search.py` builds `CardNameIndex(titles, CARD_ALIASES)`. `_named_ids`, `_rank_named` and the
  merge are unchanged.

## Edge cases
| case | behavior |
|---|---|
| "Can Nib target…" | Nibiru, the Primal Being's chunks, `name_match=True` |
| "Called by the Grave" written in full | The title matches (the longest span), not the alias "Called by" |
| Alias and full name in one question | One entry |
| Alias equal to a real title | Ignored; the title matches |
| Alias whose target isn't indexed | Ignored |
| `ASH`, `ash`, `Ash` | All match (case-insensitive, as titles are) |
| `--no-name-match` | No titles and no aliases |
| Question with no title or alias | Same hits as before |

## Gate (decided before any run)
Adopted only if **all** of these hold. Otherwise it goes in the README's "What didn't work" and
counts toward the finish line's stop rule D.
- **Hard set retrieval:** nickname hit rate ≥ 6/7 and overall hit rate ≥ 0.88 (baseline 0.82). Every
  question where no alias matched has the same hits as the baseline
  (`eval/runs/hard-retrieval.json`). Allowing one nickname miss leaves room for
  `nickname-called-by-hand-copy`, which also matches the card NEXT (spec 2).
- **Main set:** the same metrics (hit 1.00 / recall 0.98 / MRR 0.90 / evidence 13/13) and the same
  hits for every question.
- **Hard set answers, two runs:** cites a labeled source ≥ 0.88, invalid citations 0.00, verdict
  ≥ 24/28.
- **Follow-ups** (`eval --followups`): rewritten hit rate stays 1.00.

## Steps
1. This spec.
2. `card_aliases.py`, `CardNameIndex` aliases, `search.py` wiring, tests.
3. User review of the alias list.
4. Gate runs: `eval --questions eval/hard.jsonl --verbose --out eval/runs/aliases-retrieval.json`,
   `--answers` twice, the main `eval`, and `eval --followups`. Then compare each question's hits
   with the baseline.
5. Result below, README, `CLAUDE.md`.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q`
- `uv run yugioh-rag search "Does Nib target the monsters it Tributes?"` shows Nibiru hits marked
  `name`.

## Result
Not run yet.

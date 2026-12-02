# Spec: Card-name matching in retrieval

## Goal
Questions that name a card often don't get that card first, and look-alike cards fill the
remaining slots (`eval/runs/filler-030.json`):
- `called-by-grave-maxx-c`: the "Called by the Grave" card text is **not retrieved at all**.
  Maxx "C" and "Call of the Grave" outrank it, and the same happens with the cutoff off.
- `mirror-force`: "Mirror Force Launcher" ranks above "Mirror Force". `monster-reborn`: the card
  is at rank 3, behind "Monster Reborn Reborn". card_text MRR is 0.85.
- Siblings such as "Raigeki Break" or "Spirit of the Pot of Greed" take the other slots.

When a question names cards, card_text and card_rulings return **only the named cards**.
Judged by the offline eval against `filler-030.json`, and by `--answers` against
`verdict-first-1/2.json`.

## Measurements behind the decisions (43 eval questions)
- Exact, longest-match matching on card titles finds every named card and matches nothing in
  rule or off-topic questions. The one exception: "Level 7" matched the card **7**. The quoting
  rule below fixes it (`seven-draw-nine` writes `"7"`).
- card_text noise only moves about 0.94 -> 0.93: 78 of its 133 hits come from rule questions that
  name no card. That noise is out of scope here.

## Decisions (from the interview)
- **Named cards only**: per source (card_text, card_rulings), if any named card has chunks there,
  return just those chunks; look-alikes are dropped. Questions with no card name are unchanged.
  So is a source with no chunk for the named cards, and so is the rulebook.
- **Named hits bypass the distance cutoff.** They still record their real distance.
- On by default in the CLI; `--no-name-match` turns it off for comparison runs. There is no env var
  or setting, because the flag is enough to compare runs with and without matching.
- Library default `Retriever(name_match=False)`, like `max_distance`, so existing tests keep their meaning.

## Design
### `retrieval/card_names.py` (pure)
- `normalize_name(text)`: lowercase, ’ -> ', every run of non-alphanumerics -> one space, strip.
  `'Maxx "C"'` -> `maxx c`; `'"A Case for K9"'` -> `a case for k9`.
- `CardNameIndex(titles)`: `{normalized name: set of titles}` plus the longest name in words.
  `match(question) -> list[str]` (normalized names): scan the question's normalized words left to
  right and take the longest name starting at each position. Matches don't overlap, are
  case-insensitive, and come back in question order without duplicates.
- **Quoting rule**: a name that is all digits, or has fewer than 3 alphanumeric characters, only
  matches when the question has it in quotes (straight or curly: `"7"`, `“7”`).
- `evaluation.normalize_title` normalizes eval labels and is left unchanged; its rules serve a
  different purpose.

### `retrieval/search.py`
- `Hit.name_match: bool = False`.
- `Retriever(..., name_match: bool = False)`; when on, build the index from card_text and
  card_rulings titles plus `{(source, name): [chunk ids]}`.
- Per named source: `top` = named chunk ids ordered by fused score, then by id for ids with no
  fused score, capped at `per_source`. Hits get `name_match=True` and skip the cutoff. Distances
  for named ids that the vector search didn't return come from the stored embeddings, the same as
  for BM25-only hits.
- Sort across sources: `(not name_match, -score, chunk.id)`, so named cards lead the context.
  When nothing matches, the order is the same as today.

### CLI and eval
- `--no-name-match` on `search`/`ask`/`chat`/`eval`. `search` lines end with `  name` for named hits.
- eval `--out`: meta `"name_match"`; each hit `"name_match"`. The ASCII report is unchanged.

## Edge cases
| Case | Behavior |
|---|---|
| No card named | Same hits as before |
| "Level 7" (unquoted short or digit name) | No match |
| `"7"` / `“7”` | Matches the card 7 |
| Two names, overlapping ("Mirror Force Launcher" in the question) | Longest wins: Launcher only |
| Card named but it has no rulings | card_rulings unchanged (fused + cutoff) |
| More named chunks than `per_source` | Capped, best fused score first |
| Named chunk farther than the cutoff | Kept |
| `name_match=False` / `--no-name-match` | Same as before |

## Out of scope
- card_text noise from rule questions (a stricter cutoff for unnamed questions).
- Fuzzy, partial or alias names ("Ash" for "Ash Blossom & Joyous Spring").
- Relabeling ruling questions so the named card's own text counts as relevant.

## Targets
- `eval --no-name-match`: metrics equal to `filler-030.json`.
- `eval` (on):
  - card_text MRR >= 0.95; recall and hit_rate not lower
  - overall noise <= 0.80
  - "Called by the Grave" card text retrieved for `called-by-grave-maxx-c`
  - rule-only and off-topic questions have identical hits
- `eval --answers` x2: `verdict_ok` >= 0.90, `cites_expected` >= 0.97, `not_covered` 1.00,
  `invalid_citations` 0.00.

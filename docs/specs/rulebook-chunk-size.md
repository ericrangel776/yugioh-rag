# Spec: Smaller rulebook chunks (SPELL SPEED retrieval miss)

## Goal
`respond-to-counter-trap` never retrieves the rulebook section SPELL SPEED, even though the
section contains the answer ("Only another Spell Speed 3 card may be used to respond to these
cards"). That section is one 1484-character chunk that mixes an intro, the Spell Speed table and
leftover chain-diagram text, so its embedding is diluted. It ranks #3 in BM25 but #17 in vector
search, which puts it at #5 after fusion, one place outside the top 4. Split rulebook sections
at **800** characters instead of 1500 so the Spell Speed table becomes its own chunk.

## Measurements behind the decisions (22 rulebook-labeled questions; offline simulation that reproduces the real eval)
| Change | hit_rate | recall | MRR | rulebook noise | counter-trap |
|---|---|---|---|---|---|
| today (1500) | 0.955 | 0.909 | 0.886 | 0.622 | miss |
| embed title + text | 0.955 | 0.909 | 0.879 | - | miss |
| stem BM25 tokens | 0.955 | 0.909 | 0.886 | - | miss |
| chunks 1000 | 0.955 | 0.932 | 0.852 | 0.554 | rank 4 |
| **chunks 800** | **1.0** | **0.977** | 0.886 | **0.524** | **rank 2** |
| chunks 600 | 0.955 | 0.909 | 0.799 | 0.529 | rank 4 |

At 800, the only other change is `tribute-not-destroyed`, which moves from rank 1 to rank 2.
Rulebook chunks go from 81 to 119.

## Decisions (from the interview)
- Fix: **800-char rulebook chunks**. Not title embedding, stemming, or a bigger rulebook `k`.
- Scope: **rulebook only**. Card text and rulings keep `DEFAULT_MAX_CHARS` (1500).
- Config: a **constant** `RULEBOOK_MAX_CHARS = 800`; no flag or env var.
- Overfitting guard: 800 was chosen on the same 22 questions it is judged on, so add **6 held-out
  rulebook questions first** (ids prefixed `holdout-`, drafted below, reviewed by the user as part
  of this spec). Measure them on the current 1500 index **before** changing anything. Don't edit
  them after seeing results.
- Held-out questions are marked by **id prefix only**: no schema or report change.
- Pass bar: no offline loss, plus two `--answers` runs (see Verification).

## Out of scope
- Title embedding, stemming, query rewriting, or per-source `k` changes.
- Chunk sizes for card_text or card_rulings, and changing `DEFAULT_MAX_CHARS`.
- Removing diagram text in the rulebook parser.
- A `split` field or a held-out row in the eval report.
- Sweeping other sizes in this change (edit the constant later if needed).

## Held-out questions (append to `eval/questions.jsonl`)
Drafted from sections no current question covers; the wording avoids the sections' own phrases.
```
{"id": "holdout-quick-effect-opponent-turn", "question": "Can a monster's effect ever be activated during my opponent's turn?", "expected": [{"source": "rulebook", "title": "Quick Effect"}], "verdict": "yes", "notes": "Quick Effects (Spell Speed 2) can be activated on the opponent's turn."}
{"id": "holdout-xyz-face-down-material", "question": "Can I use face-down monsters as Xyz Material?", "expected": [{"source": "rulebook", "title": "Materials needed for an Xyz Summon"}], "verdict": "no", "notes": "Xyz Materials must be face-up."}
{"id": "holdout-equip-leaves-field", "question": "What happens to an Equip Spell when the monster it's attached to leaves the field?", "expected": [{"source": "rulebook", "title": "Equip Spell Cards"}], "notes": "Its Equip Cards are destroyed."}
{"id": "holdout-two-field-spells", "question": "Can I have two Field Spells on my side of the field at the same time?", "expected": [{"source": "rulebook", "title": "Field Spell Cards"}], "verdict": "no", "notes": "1 Field Spell per player; the previous one goes to the GY."}
{"id": "holdout-pendulum-extra-deck", "question": "When I Pendulum Summon, can monsters come from my Extra Deck?", "expected": [{"source": "rulebook", "title": "HOW TO PENDULUM SUMMON"}], "verdict": "yes", "notes": "Face-up Pendulum Monsters in the Extra Deck, Levels between the Scales."}
{"id": "holdout-ritual-tribute-source", "question": "For a Ritual Summon, do the Tributes have to come from my hand?", "expected": [{"source": "rulebook", "title": "HOW TO RITUAL SUMMON"}], "verdict": "no", "notes": "Tributes can come from the hand or the field."}
```

## Design
- `src/yugioh_rag/ingestion/rulebook.py`: add `RULEBOOK_MAX_CHARS = 800` (with a comment pointing
  to this spec). In `rulebook_chunks`, call `split_text(section.text, RULEBOOK_MAX_CHARS)` instead
  of `split_text(section.text)`. Ids stay `rulebook:{slug}:{i}`; long sections get more `:i` pieces.
- `src/yugioh_rag/ingestion/chunking.py`, `rulings.py`, `cards.py`: unchanged.
- Data: `uv run yugioh-rag ingest` rewrites `data/processed/chunks.jsonl`. `uv run yugioh-rag index`
  updates incrementally: changed `:0` texts are re-embedded, new `:1..` added, removed ids deleted.
  No index format change. Eval labels are section titles, so any piece of a section counts.
- `eval/questions.jsonl`: append the 6 held-out questions (step 1).

## Edge cases
| Case | Behavior |
|---|---|
| Section at most 800 chars | One chunk, same text, id `:0` (unchanged) |
| Section over 800 chars | Split at paragraph, then line, then sentence boundaries by `split_text`; every piece at most 800 |
| A single sentence over 800 chars | `split_text` already hard-splits; no change |
| Card text / rulings | Still 1500 |
| Old index with 1500-char chunks | `index` updates incrementally; `--rebuild` not required |
| Held-out label typo | `eval` exits 1 listing the label (`validate_labels`) |
| Section that only shrinks to `:0` | Its text hash changes, so `index` re-embeds it |

## Steps (full check after each: `uv run ruff check . && uv run mypy && uv run pytest -q`; commit each)
Branch `feat/rulebook-chunk-size` from `main`.
1. **Held-out questions.** Append the 6 lines above to `eval/questions.jsonl` as written. Run
   `uv run yugioh-rag eval --out eval/runs/chunks-1500.json` on the **current** index; labels must
   validate. Record the held-out results (one-off script: hit and first relevant rank per
   `holdout-` id). Commit (`feat: add held-out rulebook eval questions`).
2. **Constant + split.** `RULEBOOK_MAX_CHARS = 800`, used in `rulebook_chunks`. Tests in
   `tests/ingestion/test_rulebook.py`:
   - a section with paragraphs totalling over 800 chars gives several chunks, each at most 800
     chars, with ids `:0`, `:1`, ... and the same title/metadata
   - a section of at most 800 chars gives one chunk with the same text as before
   - `RULEBOOK_MAX_CHARS == 800`

   Existing tests pass unchanged.
3. **Re-ingest and re-index.** `uv run yugioh-rag ingest`, then `uv run yugioh-rag index`. Expect
   about 119 rulebook chunks (`ingest` prints the rulebook count). `data/` is gitignored, so there
   is nothing to commit.
4. **Docs.** `CLAUDE.md` Stack: one line saying rulebook sections are chunked at 800 chars
   (card text and rulings at 1500). Commit.
5. **Measure** (see Verification), then push and open a PR with before/after tables. If a target
   is missed, stop and report the numbers. Don't try other sizes without asking.

## Verification
- Full check passes after every step.
- Offline: `uv run yugioh-rag eval --out eval/runs/chunks-800.json`, compared with
  `chunks-1500.json` (same question set):
  - `respond-to-counter-trap` has SPELL SPEED in its hits
  - overall and rulebook `hit_rate` / `recall` not lower
  - held-out (`holdout-` ids): hit count and mean recall not lower than at 1500
  - card_text / card_rulings metrics unchanged
  - Report MRR and noise. A known borderline HNSW flake near 0.30 can move one hit, so rerun once
    before calling a single-hit difference real.
- Answers: `uv run yugioh-rag eval --answers --out eval/runs/chunks-800-answers-{1,2}.json`
  (about 40 DeepSeek calls each, needs `LLM_API_KEY`): `verdict_ok` >= 0.90, `cites_expected` >= 0.97,
  `not_covered` 1.00, `invalid_citations` 0.00, `answer_errors` 0. The held-out questions with a
  verdict are included in `verdict_ok`. Report them separately, because there's no older baseline
  for them.
- Manual: `uv run yugioh-rag search "What can be chained in response to a Counter Trap Card?" --source rulebook`
  shows a SPELL SPEED chunk in the top 4.

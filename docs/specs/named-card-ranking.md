# Spec: Rank a named card's chunks among themselves (and measure it with evidence snippets)

## Goal
When a question names a card, `Retriever.search` keeps only that card's chunks for card_text and
card_rulings (`docs/specs/card-names.md`), up to k per source. It picks which k by the chunks'
**global** fused score: vector and BM25 ranks computed over the whole source (10,336
card_rulings chunks since `docs/specs/rulings-coverage.md`). For a card with many chunks, global
BM25 favors long Q&A chunks that repeat the card name, and short chunks with the actual answer lose.

Failing case (PR #10): `rulings-ghost-belle-damage-step`, "Can Ghost Belle & Haunted Mansion be
activated during the Damage Step?". The card has 18 rulings chunks, all inside the global top-50
candidates. Chunk 0 holds "It can be activated even during the Damage Step", but the kept 4 are
chunks 16, 15, 12, 17, so both answer runs said "not covered".

Fix: choose a named card's k chunks by RRF of vector and BM25 rankings computed **among the named
chunks only**. Add an optional `evidence` field to eval questions so retrieval can show whether
the chunk with the answer was retrieved; title labels can't, since every chunk of a card shares
its title.

## Measurements behind the decisions (real index, 59 questions, bge-small)
Simulated with the scripts used for this spec (kept hits swapped for the within-card top-k):
- 8 questions name a card that has more than k (4) card_rulings chunks. Within-card RRF changes the
  kept set for 7 of them.
- Evidence snippets (list under "Eval questions"): **12 of 13 found today, 13 of 13 within-card**.
  The only change is Ghost Belle. `ash-damage-step` and `ash-gold-sarcophagus` keep their
  evidence chunk (Ash chunks 0 and 5).
- Within-card vector-only ranking also puts Ghost Belle chunk 0 first. RRF was chosen to keep the
  keyword signal for exact terms ("Damage Step", card names in Q&A).

## Decisions
From the interview:
- Mechanism: **within-card RRF**, i.e. `rrf([vector ranking, BM25 ranking])` where both rankings
  cover only the named chunks of that source. Not vector-only, and not a larger k for named cards.
- Measurement: **evidence snippets** in `eval/questions.jsonl`, scored by `eval`.

Not asked; the smallest change, stated as assumptions:
- Within-card RRF decides **which** k named chunks are kept and nothing else. Each kept `Hit`
  keeps today's fields: `score`, `vector_rank` and `bm25_rank` are the global ones (`score` 0.0
  and ranks `None` when outside the global candidates). The final list order is today's
  `(not name_match, -score, chunk.id)`. So `search` output, the prompt's source order and MRR change
  only through which chunks are kept.
- It applies per named source (card_text and card_rulings), to the **union** of all named cards'
  chunks in that source, the same set `named` is today.
- With `--source` limiting the run, evidence is **not scored** (reported as n/a). Snippets can live
  in any source, and half-scoring would mislead.

## Out of scope
- Off-topic rulings chunks outranking the right hit in unnamed searches (the remaining MRR gap
  from PR #10: Chain Summoning, Multiple Destruction, Retort, Monster Token).
- Changing k, the 0.30 cutoff, the prompt, chunk sizes, or splitting Q&A chunks differently.
- Cross-encoder or LLM reranking.
- Evidence for every question. Only the questions listed below get it; more can be added later.
- Fuzzy evidence matching. Matching is exact after normalization.

## Design

### `src/yugioh_rag/retrieval/search.py`
- At init, when `name_match` is on, store each named chunk's BM25 tokens once:
  `self._named_tokens: dict[str, list[str]]` (chunk id → `tokenize(title + " " + text)`, the
  same tokens the source-wide BM25 uses).
- New private method:
  ```python
  def _rank_named(self, query_vec: list[float], tokens: list[str],
                  named: list[str], distance: dict[str, float]) -> list[str]:
      """`named` ordered by RRF of vector distance and BM25, both computed among `named` only."""
  ```
  - Vector ranking: every named id by cosine distance, ascending, ties by id. Distances already
    in `distance` (global top-50) are reused. The rest come from `_distances_from_embeddings`,
    and the method adds them to `distance` so the cutoff code and `Hit.distance` see them.
  - BM25 ranking: `BM25Okapi` over the named ids' stored tokens, built per call (named sets are
    small). Keep only scores > 0, ties by id, like `_bm25_ranking`. Empty `tokens` or a corpus of
    empty token lists → BM25 ranking `[]`.
  - Return `sorted(named, key=lambda i: (-local[i], i))` with `local = rrf([vector, bm25])`.
- In `search`, replace
  `top = sorted(named, key=lambda i: (-fused.get(i, 0.0), i))[:k]`
  with `top = self._rank_named(query_vec, tokens, named, distance)[:k]`.
  Everything after it stays: the `IndexReadError` check, named hits skip the cutoff, `Hit`
  construction with global `fused`/ranks, and the final sort.
- When `len(named) <= k`, the result set is the same as today (all named chunks); only the
  method runs. No special case.

### `src/yugioh_rag/evaluation.py`
- `_KEYS` gains `"evidence"`. `EvalQuestion` gains `evidence: tuple[str, ...] = ()`.
- Parsing: `evidence` is optional. If present it must be a non-empty list of non-blank strings,
  else `ValueError` ("'evidence' must be a non-empty list of strings"). Not allowed on off-topic
  questions (`expected == []`), like `verdict`.
- `normalize_evidence(text)`: `" " + normalize_title(text.replace("’", "'")) + " "`. A snippet is
  found in a text when `normalize_evidence(snippet) in normalize_evidence(text)`. The padding
  makes matches whole-word ("not" doesn't match inside "cannot").
- `RetrievalResult` gains `evidence_found: list[str]` and `evidence_missing: list[str]` (default
  empty), and the property `evidence_ok -> bool | None` (None when the question has no evidence,
  else `not evidence_missing`). A snippet counts as found if **any** returned hit's chunk text
  contains it, whatever the source.
- `score_retrieval(question, hits, *, score_evidence: bool = True)` fills them when
  `score_evidence` is true. `run_eval` passes `score_evidence=sources is None` and carries
  `evidence` (and `notes`) into the `scoped` question; today `scoped` drops `notes`.
- `validate_evidence(questions, chunks) -> list[str]`: one error per snippet found in no indexed
  chunk: `"<id>: evidence not in any chunk: '<snippet>'"`. That catches typos and snippets split
  across two chunks.
- Metrics: `EvalReport.metrics()` adds `evidence` (share of questions with `evidence_ok` True among
  those with evidence; `None` when there are none or evidence wasn't scored) and
  `evidence_questions` (the count).
- `format_report`: when `evidence_questions > 0`, one line after the per-source rows:
  `evidence       12/13 found` (or `evidence       n/a (--source)`). In `--verbose`, each question
  with a missing snippet gets `    evidence missing: '<snippet>'`.
- `report_to_json`: each question gets `evidence_found` and `evidence_missing`; `metrics` gets
  `evidence` and `evidence_questions`.

### `src/yugioh_rag/cli.py`
- `_cmd_eval`: run `validate_evidence(questions, retriever.chunks)` next to `validate_labels`
  and report its errors the same way (stderr, exit 1, before any search).

### Eval questions (`eval/questions.jsonl`)
Add `evidence` to these 13 questions. Every snippet was checked against `chunks.jsonl` while
writing this spec:

| id | evidence |
|---|---|
| rulings-maxx-c-banished | `you can still apply its effect and draw` |
| rulings-veiler-flipped-face-down | `even if it is flipped face-up again later that turn` |
| rulings-veiler-exiled-force | `Tributes itself to activate its effect, then its effect is negated` |
| rulings-imperm-already-negated | `you cannot activate "Infinite Impermanence" by targeting it` |
| rulings-nibiru-winda | `for a total of 2 Special Summons` |
| rulings-nibiru-summoner-monk | `remains in your hand without being Special Summoned` |
| rulings-droll-chain | `You do not activate this effect in Chain to an effect wherein your opponent adds` |
| rulings-ghost-belle-damage-step | `It can be activated even during the Damage Step` |
| rulings-torrential-face-down | `This card cannot be activated when a monster is Normal Set`; `Special Summoned face-down by an effect like` |
| rulings-book-of-moon-sakuretsu | `the attacking monster is not destroyed` |
| ash-damage-step | `It cannot be activated during the Damage Step` |
| ash-gold-sarcophagus | `When your opponent activates "Gold Sarcophagus", you cannot activate the effect of "Ash Blossom` |
| solemn-judgment-cost | `Paying half your Life Points is a cost to activate this card` |

## Edge cases
| Case | Behavior |
|---|---|
| Named card with ≤ k chunks in a source | all its chunks kept, same as today |
| Several named cards | one within-set ranking over the union of their chunks in that source |
| Named chunk outside the global vector top-50 | distance fetched from stored embeddings; ranked normally |
| Question with only stopwords besides the name | BM25 ranking `[]`; vector ranking alone decides |
| Single named chunk (most card_text) | kept; BM25 over 1 document may score ≤ 0 and is ignored |
| `--no-name-match` | unchanged: `_rank_named` never runs |
| Named hits and the 0.30 cutoff | still exempt, as today |
| Question without `evidence` | `evidence_ok` None; not counted |
| `evidence: []`, non-string, or blank | `load_questions` ValueError with path:line |
| `evidence` on an off-topic question | ValueError |
| Snippet in no indexed chunk | `eval` exits 1 listing it, before searching |
| `eval --source ...` | evidence not scored; report says `n/a (--source)`; JSON `evidence: null` |
| Curly apostrophes in chunk or snippet | normalized to `'` before matching |

## Steps
1. Branch from `main` once PR #10 is merged: `git checkout -b feat/named-card-ranking`.
2. **Evidence in eval** (`evaluation.py`, `cli.py`). Tests in `tests/test_evaluation.py` and
   `tests/test_cli_eval.py`:
   - parse: valid list; `[]`, a non-list, a blank string and a non-string item each raise; evidence
     on an off-topic question raises.
   - `normalize_evidence` matching: case, punctuation and curly-apostrophe differences match;
     `"not"` does not match inside `"cannot"`.
   - `score_retrieval`: found in a hit of another source counts; two snippets with one missing
     give `evidence_ok` False; no evidence gives None; `score_evidence=False` leaves both lists empty.
   - `run_eval` with `sources=[...]` leaves evidence unscored, and the scoped question keeps `notes`.
   - metrics, ASCII line (`12/13 found`, `n/a (--source)`, no line without evidence), verbose
     missing lines, JSON fields.
   - `validate_evidence` reports a snippet in no chunk; the CLI exits 1 and prints it.
   Commit `feat: evidence snippets in eval questions`.
3. Add the 13 `evidence` fields. Run `uv run yugioh-rag eval --out eval/runs/named-before.json`
   on the **current** search code. Expect `evidence 12/13 found`, with Ghost Belle missing.
   Commit `test: add evidence to rulings eval questions`.
4. **Within-card ranking** (`search.py`). Tests in `tests/retrieval/test_retriever.py` with the
   `FakeEmbedder` from `tests/retrieval/conftest.py` and a temp index built like the
   `index_dir` fixture:
   - a named card with 6 chunks, where global BM25 favors long chunks that repeat the name and the
     chunk matching the query best is short: that chunk is kept with k=4, and it was not kept before
     (assert on ids).
   - kept hits still carry global `score`/`vector_rank`/`bm25_rank`, and the final order rule is
     unchanged.
   - two named cards: ranking covers the union.
   - named set ≤ k: all kept.
   - a named chunk outside the global candidates (`candidates=2`) gets a distance and can be kept.
   - query with only the card name and stopwords: no crash; vector order decides.
   - unnamed sources and `name_match=False` give the same hits as before (compare against a
     run with the old selection on the same fixture).
   Commit `feat: rank a named card's chunks among themselves`.
5. Full check: `uv run ruff check . && uv run mypy && uv run pytest -q`.
6. **After eval**: `uv run yugioh-rag eval --out eval/runs/named-after.json`, then
   `eval --answers --out eval/runs/named-after-answers-1.json` and `-2.json`. Compare with the
   targets. If a target misses, stop and report; don't tune anything else in this spec.
7. Docs: one line in `CLAUDE.md` Stack (named cards' chunks are ranked among themselves) and the
   `eval` description (evidence snippets). Commit `docs: note named-card ranking and evidence`.

## Targets
Compared with `eval/runs/rulings-all-relabel.json` and `rulings-relabel-answers-{1,2}.json`.

Retrieval (`eval`):
- `evidence` **13/13** (today 12/13).
- Overall hit_rate 1.00, recall ≥ 0.981, MRR ≥ 0.81. Existing 49 questions MRR ≥ 0.818.
  Rulebook metrics unchanged (0.964 recall, 0.882 MRR). card_rulings hit_rate and recall 1.00.
- `offtopic_hits` ≤ 1.4 (named hits don't occur on off-topic questions, so this shouldn't move).

Answers (`eval --answers`, two runs):
- `rulings-ghost-belle-damage-step` verdict_ok in **both** runs.
- `cites_expected` ≥ 0.97, `invalid_citations` 0.00, `not_covered` 1.00, `verdict_ok` ≥ 0.95
  (today 0.95; the expected result is 1.00).

## Verification
```
uv run ruff check . && uv run mypy && uv run pytest -q
uv run yugioh-rag search "Can Ghost Belle & Haunted Mansion be activated during the Damage Step?" --source card_rulings --full
        # one of the 4 chunks shown contains "It can be activated even during the Damage Step"
uv run yugioh-rag eval --out eval/runs/named-after.json                  # evidence 13/13 found
uv run yugioh-rag eval --source card_rulings                             # evidence n/a (--source)
        # (with --source rulebook the evidence questions are skipped, so no evidence line)
uv run yugioh-rag eval --answers --out eval/runs/named-after-answers-1.json
uv run yugioh-rag eval --answers --out eval/runs/named-after-answers-2.json
```

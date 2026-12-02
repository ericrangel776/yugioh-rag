# Spec: Rulebook k=5 (SPELL SPEED retrieval miss, second attempt)

## Goal
`respond-to-counter-trap` never retrieves the rulebook section SPELL SPEED. At 1500-char chunks
it ranks #5 in the rulebook after fusion, one place outside the top 4. Return **5 rulebook hits
by default** instead of 4. Card text and card rulings stay at 4.

## Why not smaller chunks (first attempt, `rulebook-chunk-size.md`)
800-char rulebook chunks fixed counter-trap (rank 2) and raised rulebook recall from 0.929 to
0.946. They also turned `holdout-quick-effect-opponent-turn` into a miss: the short Quick Effect
section fell to #5 (RRF 0.0298 vs 0.0299 for #4) once neighboring sections were split into more
focused pieces. Held-out went from 6/6 to 5/6, and two reruns gave the same result. The change was
reverted on `feat/rulebook-chunk-size` (commits `02ce72e`, `7a45290`).

## Measurements behind the decision (1500-char chunks, same index state)
"Simulated" wraps the real `Retriever`, calling it with k=5 for the rulebook and k=4 for the card
sources, then merging with the same sort as `Retriever.search`. With k=4 for every source it
reproduces the real eval, except one irrelevant card_text hit in `equal-atk-battle` that the real
CLI also flips between two identical runs (HNSW candidate-edge flake).

| Change | hit_rate | recall | MRR | noise | rb hit_rate | rb recall | rb MRR | rb noise | offtopic_hits | held-out | counter-trap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today (k=4) | 0.977 | 0.955 | 0.853 | 0.790 | 0.964 | 0.929 | 0.875 | 0.711 | 0.8 | 6/6 | miss |
| k=5 all sources (real) | 1.0 | 0.977 | 0.857 | 0.813 | 1.0 | 0.964 | 0.882 | 0.755 | **1.0** | 6/6 | rank 6 |
| **rulebook 5, cards 4 (simulated)** | **1.0** | **0.977** | 0.857 | 0.804 | **1.0** | **0.964** | 0.882 | 0.755 | **0.8** | 6/6 | **rank 6** |

With rulebook k=5, counter-trap is the only question whose rank or recall changes. Card metrics
don't move. The rise in off-topic hits with k=5 everywhere came from the card sources, so they stay at 4.

## Decisions
- Fix: **rulebook k=5 by default**. Cards keep 4. Chunk sizes unchanged (1500).
- `--k N` (search/ask/chat/eval): when given, **N for every source**, as today. When omitted, the
  per-source defaults apply. Old experiment commands keep their meaning.
- Config: a **constant** `DEFAULT_PER_SOURCE = {"rulebook": 5, "card_text": 4, "card_rulings": 4}`
  in `retrieval/search.py`. No env var and no extra flag.
- Overfitting note: k=5 was chosen after seeing the held-out results (under 800-char chunks and
  the k=5 probe), so the 6 `holdout-` questions are no longer a clean test of this choice. This is
  reported in the PR and not hidden. Adding fresh held-out questions is out of scope here.

## Out of scope
- Chunk sizes, title embedding, stemming, query rewriting, reranking.
- A per-source CLI flag (e.g. `--rulebook-k`), or an env var for k.
- Changing the 0.30 distance cutoff or name matching.
- Fresh held-out questions (see the overfitting note).

## Design
- `retrieval/search.py`: add `DEFAULT_PER_SOURCE: Mapping[Source, int]` (comment pointing to this
  spec). `Retriever.search(query, *, per_source: int | None = None, sources=None)`: `None` means
  `DEFAULT_PER_SOURCE[source]` for each source, and an int means that k for every source. An int
  below 1 still raises `ValueError`.
- `answer.py`: the `Searcher` protocol and `Answerer(per_source: int | None = None)` follow the
  same rule. Validation only applies to ints.
- `evaluation.py`: `run_eval(per_source: int | None = None)` and `EvalReport.per_source: int | None`.
  The report header reads `k=4 per source` for an int and `k=rulebook 5, card_text 4, card_rulings 4`
  for the default (searched sources only).
- `cli.py`: `--k` gets `default=None` with help "Hits per source (default: rulebook 5, others 4)."
  `args.k` is passed through unchanged. Eval JSON `meta.per_source` is the int when `--k` is given,
  otherwise the default mapping for the searched sources.
- No index, chunk, or eval-label changes. No re-ingest or re-index.

## Edge cases
| Case | Behavior |
|---|---|
| No `--k` | rulebook 5, card_text 4, card_rulings 4 |
| `--k 4` | 4 for every source (today's behavior exactly) |
| `--k 0` / negative | argparse error, as today (`_positive_int`) |
| `per_source=0` in code | `ValueError`, as today |
| `--source card_text` without `--k` | 4 card_text hits; the rulebook default is unused |
| Named card in the question | name matching is unchanged; the card sources' k is still 4 |
| Rulebook hits past the 0.30 cutoff | dropped as today; no backfill, so a 5th hit only appears when it's close enough |

## Steps (full check after each: `uv run ruff check . && uv run mypy && uv run pytest -q`; commit each)
Branch `feat/rulebook-k` from `main`, then cherry-pick `629750b` (held-out questions). The
`feat/rulebook-chunk-size` branch stays as a record and isn't merged.
1. **Retriever default.** `DEFAULT_PER_SOURCE` + `per_source: int | None` in `Retriever.search`.
   Tests in `tests/retrieval/test_retriever.py`:
   - default gives up to 5 rulebook hits and up to 4 per card source
   - `per_source=3` gives up to 3 for every source
   - `DEFAULT_PER_SOURCE == {"rulebook": 5, "card_text": 4, "card_rulings": 4}`
   Commit (`feat: default to 5 rulebook hits per search`).
2. **Answer, eval, CLI.** Thread `int | None` through `Searcher`, `Answerer`, `run_eval`,
   `EvalReport`, the report header, and `--k`. Tests: header text for both forms, JSON
   `meta.per_source` for both forms, and `--k 2` still passes 2.
   **Intended test updates** (they assert the old default of 4, which changes on purpose):
   `tests/test_cli_eval.py:155` and `:221`, `tests/test_cli_ask.py:100`,
   `tests/retrieval/test_cli_retrieval.py:213` now expect `None` / the mapping. Nothing else is
   loosened. Commit (`feat: per-source k defaults in ask, chat, eval`).
3. **Docs.** `CLAUDE.md` Commands/Stack: `--k` defaults to rulebook 5, others 4, and `--k N` sets
   all sources. Commit.
4. **Measure** (see Verification), then push and open a PR with before/after tables. If a target
   is missed, stop and report the numbers.

## Verification
- Full check passes after every step.
- Offline: `uv run yugioh-rag eval --out eval/runs/rulebook-k5.json`, compared with
  `eval/runs/revert-1500.json` (same index, k=4 for every source):
  - `respond-to-counter-trap` has SPELL SPEED in its hits
  - overall and rulebook `hit_rate` / `recall` not lower
  - held-out: 6/6 hits, mean recall 1.0
  - card_text / card_rulings metrics unchanged (one-hit HNSW flake allowed; rerun once before calling a difference real)
  - `offtopic_hits` not higher than 0.8
  - Report MRR and noise.
- `uv run yugioh-rag eval --k 4` matches `revert-1500.json` (the override still works).
- Answers: `uv run yugioh-rag eval --answers --out eval/runs/rulebook-k5-answers-{1,2}.json`
  (needs `LLM_API_KEY`): `verdict_ok` >= 0.90, `cites_expected` >= 0.97, `not_covered` 1.00,
  `invalid_citations` 0.00, `answer_errors` 0. Report the held-out verdicts separately.
- Manual: `uv run yugioh-rag search "What can be chained in response to a Counter Trap Card?" --source rulebook`
  shows SPELL SPEED among the 5 hits.

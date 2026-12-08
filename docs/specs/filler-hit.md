# Spec: Filler-hit fix (cosine distance cutoff)

## Goal
Every search returns `per_source` (4) hits from each source, however unrelated, so answers get
the same filler rulings (Called by the Grave, Ash Blossom, "A Case for K9") and off-topic
questions still get 12 sources. Add an **absolute cosine-distance cutoff** in
`Retriever.search` that drops hits too far from the query, so filler stops reaching the LLM.
Judged by the eval from `docs/specs/eval.md` against `eval/runs/baseline*.json`.

## Measurements behind the decisions (43 eval questions, real index, bge-small, cosine)
Simulated by filtering the current top-4-per-source hits (no backfill):

| Filter | noise | offtopic_hits | rulings (rel, filler) | relevant hits lost |
|---|---|---|---|---|
| none (baseline) | 0.89 | 12.0 | 16, 156 | 0 |
| distance <= 0.30 | 0.80 | 0.8 | 16, 26 | 1 (`tribute-not-destroyed`, rulebook, 0.322) |

- BM25 presence does **not** separate relevant from filler (~99% of filler hits have a BM25 rank),
  so it is not used.
- Off-topic hits left at 0.30: `offtopic-chess` (1 card_text), `offtopic-mtg-mulligan`
  (1 rulebook, 2 card_text). No on-topic question ends up with zero hits.
- Many card_text "filler" hits are near-duplicate cards (distances overlap with relevant ones),
  so card_text noise stays high; that is a labeling/ranking problem, not this spec's.

## Decisions (from the interview)
- Mechanism: **absolute cosine-distance cutoff**, default **0.30**. Not relative-to-best, not both.
- Where: **inside `Retriever.search`**, so `search`, `ask`, `chat`, and `eval` all see the same hits.
- Config: default in `config.py`, env var **`YUGIOH_RAG_MAX_DISTANCE`**, CLI flag
  **`--max-distance`** on `search`, `ask`, `chat`, `eval`. The value `off` disables the cutoff.
- All hits cut: return `[]`; `Answerer` already returns `NO_CONTEXT_ANSWER` with no LLM call.
- **No backfill**: take the fused top-k per source, then drop hits over the cutoff.
- Visibility: `Hit.distance`; `search` prints it; eval `--out` JSON records it per hit and the
  cutoff in `meta`. The eval ASCII table and the `ask`/`chat` footer do not change.

## Out of scope
- Relative (best + delta) or per-source thresholds, dynamic quotas, backfill.
- Fetching more card rulings, card-name boosting, reranking, prompt changes.
- Re-indexing (no index format change; Chroma already uses cosine space).
- A threshold sweep command (a shell loop over `eval --max-distance X --out ...` is enough).
- Relabeling `eval/questions.jsonl` (e.g. near-duplicate card_text hits counted as noise).
- Changing the eval ASCII report or the `ask` footer.

## Design

### `src/yugioh_rag/config.py`
```python
DEFAULT_MAX_DISTANCE: float | None = 0.30


@dataclass(frozen=True)
class Settings:
    ...
    max_distance: float | None = DEFAULT_MAX_DISTANCE  # None = cutoff disabled


def parse_max_distance(name: str, raw: str) -> float | None: ...
```
- `parse_max_distance`: strip; `""` -> `DEFAULT_MAX_DISTANCE`; `off` (case-insensitive) -> `None`;
  else `float(raw)`, must be `> 0` (else `ValueError(f"{name} must be a number > 0 or 'off', got {raw!r}")`).
  Invalid number -> same message. Used for both the env var and the CLI flag (the CLI passes
  `"--max-distance"` as `name`), so both behave identically.
- `load_settings` reads `YUGIOH_RAG_MAX_DISTANCE` through it. `config.py` stays the only module
  reading env vars.

### `src/yugioh_rag/retrieval/search.py`
```python
@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    vector_rank: int | None
    bm25_rank: int | None
    distance: float | None = None  # cosine distance to the query (1 - cos); None only for fakes


class Retriever:
    def __init__(
        self,
        index_dir: Path,
        embedder: Embedder,
        *,
        candidates: int = 50,
        max_distance: float | None = None,
    ) -> None: ...
    @property
    def max_distance(self) -> float | None: ...
```
- `max_distance` is a constructor argument, so the `Searcher` protocol, `Answerer`, and
  `run_eval` signatures do not change. Library default `None` (off) keeps existing retriever
  tests valid; the CLI passes the configured value (default 0.30).
  `max_distance is not None and max_distance <= 0` -> `ValueError`.
- `_vector_ranking` also returns distances: query Chroma with `include=["distances"]` and
  return `(ids, {id: distance})`.
- Per source, after computing the fused top-k (`top`):
  1. Distance for each id in `top` from the vector query. For ids **not** in the vector list
     (BM25-only hits), fetch embeddings with `self._collection.get(ids=[...], include=["embeddings"])`
     and compute `1 - cos(query_vec, emb)` in pure Python (`math.fsum`, `math.sqrt`; no numpy import).
     Distances are computed whether or not the cutoff is on, so `search` can always show them.
  2. If `max_distance` is set, drop hits with `distance > max_distance` (`<=` keeps).
  3. Build `Hit(..., distance=d)`.
- Sorting across sources is unchanged (`-score`, `chunk.id`).

### `src/yugioh_rag/cli.py`
- `_add_retrieval_options` adds
  `--max-distance` (`type=str`, default `None`, help: "Drop hits with cosine distance above this
  (default 0.30 or YUGIOH_RAG_MAX_DISTANCE; 'off' disables).")`. `search` gets it too (it has its
  own `--k`/`--source`; add the flag there or switch it to the shared helper, whichever is the
  smaller diff).
- Resolve: flag given -> `parse_max_distance("--max-distance", value)`, `ValueError` -> stderr,
  exit 1 (before loading the index); else `settings.max_distance`.
- `_load_retriever(settings, max_distance)` passes it to `Retriever(...)`. All callers
  (`search`, `_make_answerer`, `eval`) pass the resolved value.
- `_format_hit`: append `  dist {hit.distance:.3f}` (or `dist -` when `None`) after `bm25 ...`.
- `search` with all hits cut prints the existing `No results.`, exit 0.
- `eval` meta gets `"max_distance": <float or null>`.
- An invalid `YUGIOH_RAG_MAX_DISTANCE` fails in `load_settings` like the existing
  `YUGIOH_RAG_REQUEST_DELAY` error (same handling path: `parser.error`, exit 2).

### `src/yugioh_rag/evaluation.py`
- `RetrievalResult` gains `distances: list[float | None] = field(default_factory=list)`, parallel
  to `hits` (keeps the existing `(source, title, relevant)` tuples and their unpacking unchanged).
- `score_retrieval` fills it from `hit.distance`.
- `report_to_json`: each hit dict gets `"distance"` (rounded to 4 places, or `null`).
  When `distances` is empty (old fakes), write `null`.
- `format_report` unchanged.

### Other files
- `.env.example`: under "Retrieval settings" add `# YUGIOH_RAG_MAX_DISTANCE=0.30   # 'off' disables`.
- `CLAUDE.md`: add `[--max-distance X]` to the `search`/`ask`/`chat`/`eval` command lines and one
  line in Stack: "hits farther than cosine distance 0.30 from the query are dropped".

### Data flow
```
query -> embed -> per source: vector (ids + distances), BM25 -> RRF -> top-k
      -> distances for BM25-only ids (collection.get embeddings)
      -> drop distance > max_distance -> Hit(..., distance) -> sort -> [] possible
      -> Answerer: [] -> NO_CONTEXT_ANSWER (no LLM call) | eval: offtopic_hits / noise
```

## Edge cases
| Case | Behavior |
|---|---|
| Every hit over the cutoff | `search` returns `[]`; CLI `search` prints `No results.`; `ask` prints `NO_CONTEXT_ANSWER`, no LLM call |
| Some of a source's top-k cut | Fewer hits from that source; no backfill from lower ranks |
| Distance exactly equal to cutoff | Kept (`<=`) |
| BM25-only hit (not in vector top `candidates`) | Distance computed from its stored embedding; filtered like any other |
| `--max-distance off` / `YUGIOH_RAG_MAX_DISTANCE=off` (any case) | Cutoff disabled; hits identical to today, with `distance` filled |
| `--max-distance 0`, negative, or `abc` | `--max-distance must be a number > 0 or 'off', got '...'`, exit 1, index not loaded |
| Invalid env var value | Same message with the env var name, exit 2 (`parser.error`, like `YUGIOH_RAG_REQUEST_DELAY`) |
| Flag and env var both set | Flag wins |
| `Retriever(max_distance=0)` in code | `ValueError` |
| Value above 2 (max cosine distance) | Allowed; effectively off |
| Fake `Hit` without distance (tests) | `distance=None`; `search` prints `dist -`; eval JSON `null`; never filtered (fakes don't filter) |
| On-topic eval question with all hits cut | Counts as a miss (hit_rate 0, recall 0) as today; `_got` handles empty |
| Off-topic eval question with all hits cut | `offtopic_hits` contribution 0, adds no noise entries |
| `--answers` + all hits cut | `NO_CONTEXT_ANSWER`, `says_not_covered` true, `model` None |

## Steps
Create branch `feat/filler-hit` from `main` (after the `feat/eval` work is merged; if not merged
yet, branch from `feat/eval` and say so in the PR). Run the full check after every step.

1. **Config.** `DEFAULT_MAX_DISTANCE`, `Settings.max_distance`, `parse_max_distance`, wiring in
   `load_settings`. Tests in `tests/test_config.py`: default 0.30, env value, `.env` value,
   `off`/`OFF` -> None, `0`/`-1`/`abc` -> ValueError with the name, blank -> default.
2. **`Hit.distance` + distances in search (no cutoff yet).** `_vector_ranking` returns distances;
   BM25-only distance via `collection.get`. Tests in `tests/retrieval/test_retriever.py`: every hit
   has a float distance in `[0, 2]`; a vector-ranked hit's distance matches `1 - cos` computed from
   the `FakeEmbedder` vectors; a BM25-only hit (make `candidates=1` so most hits are BM25-only) still
   gets the right distance. Existing tests pass unchanged.
3. **Cutoff.** `max_distance` constructor arg + property + filter. Tests: with a cutoff between
   two known distances only the nearer hit survives; `<=` keeps an exact match; a tiny cutoff
   returns `[]`; `None` returns the same chunks as before; per-source counts can drop below `k`
   with no backfill; `max_distance=0` raises.
4. **CLI.** `--max-distance` on `search`/`ask`/`chat`/`eval`, resolution, `_load_retriever`
   argument, `dist` in `_format_hit`, eval meta. Tests (existing fake-retriever patterns in
   `tests/retrieval/test_cli_retrieval.py`, `tests/test_cli_ask.py`, `tests/test_cli_eval.py`):
   flag value reaches the `Retriever` constructor; default comes from settings; `off` -> None;
   bad value exits 1 before the retriever is built; `search` prints `dist 0.123`; all-cut `search`
   prints `No results.`; eval `--out` meta has `max_distance`.
5. **Eval JSON distances.** `RetrievalResult.distances`, `score_retrieval`, `report_to_json`.
   Tests in `tests/test_evaluation.py`: distances recorded in order; `null` for `None`;
   `format_report` output unchanged (existing assertions pass as-is).
6. **Docs.** `.env.example`, `CLAUDE.md`.
7. **Measure.** Run the manual checks below, paste baseline vs new summaries into the PR description.
   If the targets are missed, stop and report the numbers; do not tune the default without asking.

## Verification
- Full check, must pass: `uv run ruff check . && uv run mypy && uv run pytest -q`
- No network in tests (Chroma with `FakeEmbedder` in `tmp_path`, fakes elsewhere).
- Manual (needs `data/index/`; `--answers` needs `LLM_API_KEY`, ~40 calls):
  - `uv run yugioh-rag eval --max-distance off --out eval/runs/filler-off.json` -> metrics equal
    `eval/runs/baseline.json` (proves `off` = old behavior).
  - `uv run yugioh-rag eval --out eval/runs/filler-030.json` -> **targets**:
    `offtopic_hits <= 1.0` (was 12.0, expected ~0.8), overall `recall >= 0.92` (was 0.947),
    overall noise lower than 0.89 (expected ~0.80), `card_rulings` noise <= 0.65 (was 0.91, expected ~0.62).
  - `uv run yugioh-rag eval --answers --out eval/runs/filler-030-answers.json` -> `cites_expected`
    >= 0.97 and `verdict_ok` >= 0.80 (baseline values), `not_covered` 1.00, `invalid_citations` 0.00.
  - `uv run yugioh-rag search "best pizza in Chicago"` -> `No results.` (or at most 1-2 hits).
  - `uv run yugioh-rag search "Ash Blossom" --k 2` -> each line shows `dist 0.xxx`.
  - `uv run yugioh-rag ask "What is the best pizza in Chicago?"` -> `NO_CONTEXT_ANSWER`, no LLM call.
  - `YUGIOH_RAG_MAX_DISTANCE=abc uv run yugioh-rag search x` -> exit 2 with the env var message.
  - `uv run yugioh-rag search x --max-distance 0` -> exit 1 with the flag message.

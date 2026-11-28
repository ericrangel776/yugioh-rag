# Spec: Retrieval (local embeddings, Chroma index, hybrid search)

## Goal
Turn `data/processed/chunks.jsonl` into a local, searchable index and add a Python API plus
`index` / `search` commands that return the most relevant chunks for a question. Search is
hybrid: BM25 keyword ranking and vector ranking merged with Reciprocal Rank Fusion. Results
come per source, so rulebook and rulings context is not drowned out by ~14.6k card texts.
The `ask` pipeline (a later spec) will call this API.

## Out of scope
- LLM calls, prompts, answers (`llm-provider` and `answer` specs).
- Card-name detection or boosting in the query (its own spec, measured with the eval set).
- The evaluation set and `eval` command (next spec).
- Rerankers / cross-encoders, query rewriting, GPU support.
- Several rulebook editions at once, TCG/OCG filtering.
- A server or UI. Search is a library call and a CLI command.

## Decisions (from the interview)
- Embeddings: **fastembed** with **`BAAI/bge-small-en-v1.5`** (384 dims, CPU, downloaded once).
  The model name is a setting.
- Vector store: **Chroma** `PersistentClient` in `data/index/`, cosine distance, telemetry off.
- Keyword search: **rank-bm25** (`BM25Okapi`), built in memory from the indexed chunks.
- Fusion: **Reciprocal Rank Fusion**, `score = Σ 1/(60 + rank)` over the two rankings (ranks 1-based).
- Balance: **per-source quotas**. Each source is searched and fused separately, and the top
  `per_source` hits (default 4) from each are returned. `--source` restricts to some sources.
- Indexing: **incremental** by text hash. `--rebuild` forces a full rebuild, and a different
  embedding model always forces one.
- Dependencies already added and approved: `chromadb`, `fastembed`, `rank-bm25`.

## Design

### Data layout (gitignored)
```
data/processed/chunks.jsonl   # input (from `ingest`)
data/index/                   # Chroma persistent dir, collection "chunks"
data/models/                  # fastembed model cache (add to .gitignore)
```
The model cache goes in `data/models/` because fastembed's default cache is in the OS temp
folder, which Windows may clean.

### Config: `src/yugioh_rag/config.py`
Add to `Settings`:
```python
embed_model: str   # env YUGIOH_RAG_EMBED_MODEL, default "BAAI/bge-small-en-v1.5"
```
Paths are derived, not new settings: `data_dir / "index"`, `data_dir / "models"`.
Add `# YUGIOH_RAG_EMBED_MODEL=BAAI/bge-small-en-v1.5` to `.env.example`. A blank value means the default.

### `src/yugioh_rag/retrieval/embed.py`
The only module that imports `fastembed` (same rule as vendor SDKs in `llm/`).
```python
class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...

class FastEmbedder:
    def __init__(self, model_name: str, cache_dir: Path) -> None: ...  # lazy-loads TextEmbedding
```
- Passages go through `TextEmbedding.passage_embed`, queries through `query_embed`, so each
  model's own query/passage prefixes are applied. Convert numpy arrays to `list[float]`.
- Loading fails (unknown model, no network on first download): raise `EmbedderError` with
  the model name and cause.

### `src/yugioh_rag/retrieval/index.py`
```python
COLLECTION = "chunks"
RESERVED_KEYS = ("source", "title", "text_hash")   # added to each chunk's Chroma metadata

@dataclass
class IndexStats:
    added: int; updated: int; deleted: int; unchanged: int; rebuilt: bool

class IndexNotFoundError(Exception): ...

def open_client(index_dir: Path) -> ClientAPI: ...        # PersistentClient, anonymized_telemetry=False
def load_chunks(path: Path) -> list[Chunk]: ...           # Chunk.from_json per line
def text_hash(chunk: Chunk) -> str: ...                   # sha1 of title + "\n" + text
def build_index(chunks: Sequence[Chunk], embedder: Embedder, index_dir: Path, *,
                rebuild: bool = False, batch_size: int = 256) -> IndexStats: ...
def load_indexed_chunks(index_dir: Path) -> tuple[str, list[Chunk]]: ...  # (model name, chunks)
```
- `load_chunks`: missing file: `FileNotFoundError`. A malformed line: `ValueError` naming the
  line number. Duplicate ids: `ValueError`. Reuse `Chunk.from_json` from
  `src/yugioh_rag/ingestion/models.py`.
- Collection metadata stores `embed_model`, and the collection uses cosine distance. If the
  stored model differs from `embedder.model_name`, or `rebuild=True`, delete and recreate
  the collection (`rebuilt=True`, logged).
- Incremental diff: read all existing `ids` and `text_hash` values. New id: add. Same id
  with a different hash: update (upsert). Id no longer in the chunks: delete. Same hash:
  unchanged, not embedded.
- Write in batches of `min(batch_size, client.get_max_batch_size())`: embed the batch, then
  `upsert(ids, embeddings, documents=text, metadatas=chunk.metadata + reserved keys)`.
  An interrupted run leaves a partial index, and the next run fills the gaps through the
  same hash diff.
- A chunk whose metadata already uses a reserved key: `ValueError` (ingestion never does this).
- `load_indexed_chunks`: rebuilds `Chunk`s from documents + metadata (reserved keys removed,
  `source`/`title` restored). No collection: `IndexNotFoundError`.

### `src/yugioh_rag/retrieval/search.py`
```python
@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float              # RRF score
    vector_rank: int | None   # 1-based within its source; None if not in that list
    bm25_rank: int | None

def tokenize(text: str) -> list[str]: ...    # lowercase, re [a-z0-9]+, drop a small built-in stopword list
def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]: ...

class Retriever:
    def __init__(self, index_dir: Path, embedder: Embedder, *, candidates: int = 50) -> None: ...
    def search(self, query: str, *, per_source: int = 4,
               sources: Sequence[Source] | None = None) -> list[Hit]: ...
```
- `__init__` loads the indexed chunks once (`load_indexed_chunks`) and builds one `BM25Okapi`
  per source over `tokenize(title + " " + text)`. If the index's model differs from
  `embedder.model_name`: `IndexMismatchError` ("index built with X; run `yugioh-rag index`").
- `search`, for each requested source with chunks:
  1. Vector: `collection.query(query_embeddings=[embed_query(q)], n_results=min(candidates, n), where={"source": s})`.
  2. BM25: top `candidates` ids by score, keeping only scores > 0.
  3. Fuse with `rrf`, take the top `per_source`.
  Then return all hits sorted by score (descending, ties broken by chunk id) so the order is deterministic.
- Blank query or `per_source < 1`: `ValueError`.

### `src/yugioh_rag/cli.py`
Add two subcommands. Keep the existing `fetch`/`ingest` code unchanged.
- `yugioh-rag index [--chunks PATH (default <data_dir>/processed/chunks.jsonl)] [--rebuild]`
  prints `added / updated / deleted / unchanged`, whether it rebuilt, the model, and the
  index path. Exit 1 if chunks are missing or invalid, or the embedder fails (message suggests `ingest`).
- `yugioh-rag search QUERY [--k N (default 4, per source)] [--source {rulebook,card_text,card_rulings}]... [--full]`
  prints numbered hits:
  ```
  1. [rulebook] Chain Links (page 34, printed 66)  rrf 0.0325  vec #2  bm25 #1
     <first 240 chars of text, one line>…
     <url if present>
  ```
  `--full` prints the whole text. No index: exit 1 telling you to run `yugioh-rag index`. If
  `chunks.jsonl` is newer than the index directory, print a warning that the index may be stale.
  A blank query is an argparse error (exit 2). No hits: print "No results." and exit 0.

### Other files
- `.gitignore`: add `data/models/`.
- `pyproject.toml`: `[[tool.mypy.overrides]]` with `ignore_missing_imports = true` only for
  modules without type hints (check `fastembed`, `rank_bm25` in step 1, and `chromadb` if needed).
- `CLAUDE.md`: Commands (`index`, `search`), Stack line (Chroma + fastembed + rank-bm25 chosen),
  and the rule that only `retrieval/embed.py` imports fastembed.

### Data flow
```
index:  chunks.jsonl -> load_chunks -> diff by text_hash vs Chroma
        -> embed_passages(new/changed) -> upsert; delete removed ids
search: query -> per source: [Chroma vector top-N] + [BM25 top-N] -> RRF -> top k
        -> merge sources, sort by score -> list[Hit]
```

## Edge cases
| Case | Behavior |
|---|---|
| `chunks.jsonl` missing | `index` exits 1: "run `yugioh-rag ingest` first" |
| `chunks.jsonl` empty | `index` exits 1: no chunks to index; existing index left untouched |
| Malformed line / duplicate id | `index` exits 1 naming the line or id; nothing written |
| Re-run with no changes | Nothing embedded; all counted `unchanged` |
| Chunk text changed / removed | Re-embedded (`updated`) / deleted (`deleted`) |
| `YUGIOH_RAG_EMBED_MODEL` changed | Full rebuild, logged; `search` with a mismatched index errors |
| Index run interrupted | Partial index; the next run fills the gaps |
| First run offline (model not cached) | `EmbedderError`, exit 1 naming the model |
| No index at `search` | Exit 1: "run `yugioh-rag index`" |
| `chunks.jsonl` newer than index | `search` warns that the index may be stale, then searches |
| Blank query | argparse error, exit 2 (`ValueError` in the API) |
| Query made only of stopwords | BM25 returns nothing; vector results alone are fused |
| Source with 0 chunks, or excluded by `--source` | Contributes no hits |
| Source with fewer chunks than `candidates`/`k` | Returns what exists |
| Non-ASCII / punctuation in query (`&`, quotes) | Tokenized to `[a-z0-9]+`; vector side unchanged |
| Chunk metadata uses a reserved key | `ValueError` at index time |

## Steps
1. **Check library APIs (manual, not in the test suite) + config.** In a scratch script: confirm
   `TextEmbedding(model_name, cache_dir=...)`, `passage_embed` / `query_embed` and their return
   types, Chroma `PersistentClient` + `Settings(anonymized_telemetry=False)`, how to set cosine
   distance in chromadb 1.5, `get_max_batch_size`, and which libs lack type hints. **If any API
   differs from this spec, stop and update the spec.** Then add `embed_model` to `config.py`,
   `.env.example`, `.gitignore`, and the mypy overrides. Tests: `tests/test_config.py` (default, override, blank).
2. **Embedder.** `embed.py`. Tests (`tests/retrieval/test_embed.py`): `FastEmbedder` with
   `TextEmbedding` monkeypatched: passes `cache_dir`, uses passage vs query methods,
   returns `list[float]`, wraps load errors. Add `FakeEmbedder` in `tests/retrieval/conftest.py`
   (deterministic hashed bag-of-words vectors, so related texts are close).
3. **Search primitives.** `tokenize` and `rrf` in `search.py`. Tests: stopwords dropped,
   punctuation split, RRF math on a hand-computed example, an id in one list only, empty rankings.
4. **Index.** `index.py`. Tests with `FakeEmbedder` + Chroma in `tmp_path`: first build adds all;
   re-run unchanged; changed text updated; removed id deleted; model change rebuilds;
   `--rebuild`; reserved key raises; `load_indexed_chunks` round-trips chunks exactly;
   missing/empty/malformed/duplicate inputs.
5. **Retriever.** Tests on a small fixture set (a few chunks per source): quotas per source,
   `sources` filter, results sorted by score with deterministic ties, a keyword-only query
   finds the exact chunk via BM25, model mismatch raises, blank query raises.
6. **CLI.** `index` and `search` subcommands. Tests call `main([...])` with
   `FastEmbedder`/`Retriever` monkeypatched: exit codes, missing index, stale warning,
   output format, `--source`, `--k`, `--full`, blank query exit 2.
7. **Docs.** Update `CLAUDE.md` (Commands, Stack, the embed import rule).

## Verification
Automated (no network, no model download):
```
uv run ruff check . && uv run mypy && uv run pytest -q
```
Manual end to end (real model, real data):
1. `uv run yugioh-rag index`: downloads bge-small once into `data/models/` and reports
   ~14,767 added. Note the time.
2. Run it again: everything `unchanged`, finishes in seconds.
3. `uv run yugioh-rag search "when can I activate a Quick-Play Spell"`: the rulebook hits
   include the Quick-Play / Spell Speed section.
4. `uv run yugioh-rag search "Damage Step" --source rulebook`: the Damage Step section is #1 or #2.
5. `uv run yugioh-rag search "Ash Blossom & Joyous Spring"`: its card text is the top card_text hit.
6. `uv run yugioh-rag search "3-Hump Lacooda draw 3 cards" --source card_rulings`: its rulings are #1.
7. Set `YUGIOH_RAG_EMBED_MODEL=BAAI/bge-base-en-v1.5` and run `search`: mismatch error, exit 1.

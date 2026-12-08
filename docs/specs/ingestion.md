# Spec: Ingestion of the rulebook, card text, and card rulings

## Goal
Turn three sources into one file of retrieval-ready chunks, `data/processed/chunks.jsonl`:
the official rulebook PDF, card text for every card (YGOPRODeck), and card rulings
(Yugipedia). Fetching (network) and ingesting (local, deterministic) are separate
commands, so ingestion can be re-run and tested offline. Embedding and indexing come in
a later retrieval spec.

## Out of scope
- Embeddings, Chroma, search, and LLM calls.
- Downloading the rulebook PDF automatically. The user saves it to `data/raw/rulebook.pdf` by hand.
- Fetching rulings for all ~13k cards by default. Fetching is capped with `--limit` / `--cards`.
- OCR and table extraction from the PDF; images; card artwork.
- Non-English sources (OCG/Japanese rulings, the Konami FAQ database).
- Incremental ingest. Every `ingest` rebuilds the output from scratch.

## Decisions (from the interview)
- Rulebook: local official PDF, parsed with **pypdf**.
- Card text: **YGOPRODeck** API (all cards, one request).
- Rulings: **Yugipedia** MediaWiki API, wikitext cleaned with **mwparserfromhell**. Keep source URLs because the content is CC BY-SA.
- HTTP: **httpx**. CLI: stdlib **argparse** console script `yugioh-rag`.
- Chunking by natural unit: one chunk per rulebook section, per card, and per card's rulings, split by paragraphs once a chunk passes 1500 chars.
- Re-runs: `fetch` skips cached files unless `--refresh`; `ingest` always rewrites its output atomically.
- New dependencies (approved): `httpx`, `pypdf`, `mwparserfromhell`.

## Design

### Data layout (all gitignored)
```
data/raw/rulebook.pdf               # placed by the user
data/raw/cards/cardinfo.json        # YGOPRODeck response, saved as-is
data/raw/rulings/<slug>.json        # one file per card (see format below)
data/processed/chunks.jsonl         # ingest output
```
Add `data/raw/` and `data/processed/` to `.gitignore` (`data/index/` is already there).

Rulings file format:
```json
{"card": "Ash Blossom & Joyous Spring", "page": "Card Rulings:Ash Blossom & Joyous Spring",
 "url": "https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring",
 "missing": false, "wikitext": "...", "fetched_at": "2026-11-12T20:00:00Z"}
```
If the card has no rulings page: `"missing": true`, `"wikitext": ""` (cached so it is not re-requested).

### External APIs
- YGOPRODeck: `GET https://db.ygoprodeck.com/api/v7/cardinfo.php` returns `{"data": [card, ...]}`.
  Fields used: `id, name, type, frameType, desc, race, attribute, atk, def, level, linkval`
  (any of the stat fields may be absent).
- Yugipedia: `GET https://yugipedia.com/api.php` with params
  `action=parse, page="Card Rulings:<name>", prop=wikitext, format=json, formatversion=2, redirects=1`.
  Success: `{"parse": {"title": ..., "wikitext": "..."}}`. Missing page: `{"error": {"code": "missingtitle"}}`.
- Every request sends `User-Agent` from settings, uses a 30s timeout, and waits
  `request_delay_seconds` (default 1.0) between Yugipedia requests.

### Files and interfaces
`src/yugioh_rag/config.py`
```python
@dataclass(frozen=True)
class Settings:
    data_dir: Path  # env YUGIOH_RAG_DATA_DIR, default Path("data")
    user_agent: str  # env YUGIOH_RAG_USER_AGENT, default "yugioh-rag/0.1 (personal project)"
    request_delay_seconds: float  # env YUGIOH_RAG_REQUEST_DELAY, default 1.0


def load_settings() -> Settings: ...  # invalid float -> ValueError naming the variable
```
Add the three variables to `.env.example` with their defaults commented out.

`src/yugioh_rag/ingestion/models.py`
```python
Source = Literal["rulebook", "card_text", "card_rulings"]


@dataclass(frozen=True)
class Chunk:
    id: str  # f"{source}:{slug}:{index}", deterministic
    source: Source
    title: str  # section heading or card name
    text: str
    metadata: dict[str, str]  # e.g. card_id, card_name, page, url, license

    def to_json(self) -> str: ...
    @classmethod
    def from_json(cls, line: str) -> "Chunk": ...


def slugify(
    name: str,
) -> str: ...  # lowercase, non-alnum -> "-", trimmed, plus "-" + first 8 hex of sha1(name)
```

`src/yugioh_rag/ingestion/chunking.py`
```python
def split_text(text: str, max_chars: int = 1500) -> list[str]: ...
```
Normalize whitespace. Split on blank lines and greedily pack paragraphs up to `max_chars`.
A single paragraph longer than `max_chars` is split at sentence ends (`. `), then hard-cut
if needed. Returns `[]` for blank input and never returns empty strings.

`src/yugioh_rag/ingestion/fetch.py`
```python
CARDINFO_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
YUGIPEDIA_API = "https://yugipedia.com/api.php"


@dataclass
class FetchReport:
    fetched: int
    cached: int
    missing: int
    failed: list[str]


def make_client(settings: Settings) -> httpx.Client: ...
def fetch_card_db(client: httpx.Client, raw_dir: Path, refresh: bool = False) -> Path: ...
def select_card_names(
    cardinfo_path: Path, limit: int | None, names_file: Path | None
) -> list[str]: ...
def fetch_rulings(
    client: httpx.Client,
    names: list[str],
    raw_dir: Path,
    *,
    refresh: bool = False,
    delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchReport: ...
```
- Retry 429 and 5xx up to 3 times with backoff (`delay * 2**attempt`, via the injected `sleep`).
  After that, add the name to `failed` and continue with the next card.
- Write each file atomically (`.tmp` then `Path.replace`).
- `select_card_names`: a `names_file` (one name per line, blank and `#` lines ignored) wins
  over `limit`. Otherwise use the first `limit` names from cardinfo in file order. Unknown names
  from the file are still fetched (Yugipedia decides), with a logged warning.

`src/yugioh_rag/ingestion/rulebook.py`
```python
@dataclass(frozen=True)
class Section:
    title: str
    text: str
    start_page: int  # 1-based


def sections_from_pages(outline: list[tuple[str, int]], page_texts: list[str]) -> list[Section]: ...
def load_rulebook(pdf_path: Path) -> list[Section]: ...
def rulebook_chunks(sections: list[Section]) -> list[Chunk]: ...
```
- `load_rulebook` reads page text and the flattened top- and second-level outline
  (`reader.outline` and `reader.get_destination_page_number`), then calls the pure
  `sections_from_pages`.
- A section covers pages from its start to the next entry's start (exclusive). The last
  section runs to the end. Sort the outline by page; for duplicate start pages, keep the
  later entry. Text before the first entry becomes a section titled `"Introduction"`.
- No outline (the case for the official rulebook, found when ingesting it): detect headings
  from font styles instead. Each page's text comes from pypdf layout mode, two-page spreads
  are cut at the gutter, and a recursive XY-cut puts columns, sub-columns, and diagram labels
  in reading order. Runs styled as headings (9-10pt Matrix ExtraBold, 13pt+ Matrix Bold, Belwe
  Bold; not chapter tabs, numbers, sentences, or callouts) are matched to the nearest line
  with the same letters, and every heading line starts a section (`sections_from_lines`).
  Rotated diagram labels, which layout mode drops, are re-inserted as their own paragraph next
  to the nearest block; rotated chapter tabs on the page edges are dropped. Pages where 30%+
  of lines are overprinted text (the back cover) are skipped. Text is NFKC-normalized so
  ligatures like "ﬁ" become "fi".
- No outline and no headings detected: one section per page, titled `"Page N"`.
- Chunk metadata: `page` (start PDF page), `section`, plus when known:
  - `printed_page`: the page number printed in the book where the section starts. The
    rulebook prints two pages per PDF page, so its own cross-references ("see page 46")
    use these numbers. Read from each page side's footer; footers are trusted only if
    they agree with the most common numbering offset, and gaps inside the numbered range
    are filled from that offset (`printed_page_numbers`).
  - `edition`: e.g. `"10"`, from `--rulebook-edition` if given, else "Version N" on the
    cover, else a `V10` token in the PDF title. Not found: warn and leave it out.
- Rulebook chunk ids include the edition (`rulebook:v10-<page>-<title>-<hash>:<n>`) so
  several editions can be indexed side by side later. Ingest still takes one PDF.

`src/yugioh_rag/ingestion/cards.py`
```python
def card_text_chunks(cardinfo_path: Path) -> list[Chunk]: ...
```
Text format:
```
<name>
<type> | <attribute> | <race> | Level/Rank <n> | Link-<n> | ATK <a> / DEF <d>   (omit absent parts)

<desc>
```
Metadata: `card_id`, `card_name`, `card_type`, `url` = `https://ygoprodeck.com/card/?search=<id>`.

`src/yugioh_rag/ingestion/rulings.py`
```python
def clean_wikitext(wikitext: str) -> str: ...
def rulings_chunks(rulings_dir: Path) -> list[Chunk]: ...
```
`clean_wikitext` uses `mwparserfromhell` `strip_code(normalize=True, collapse=True)`. Keep
list items as separate lines prefixed with `- `, and drop leftover references (`<ref>`) and
navigation templates. (Found in step 3: Q&A rulings are `{{Ruling|Q=...|A=...|cite=...}}`
templates, which `strip_code` would delete. Render each one as a `- Q: <q> A: <a>` line before
stripping; all other templates are dropped.) Skip `missing` files and files whose cleaned text is empty. Each chunk
text starts with `"Rulings for <card>:\n"`. Metadata: `card_name`, `url`,
`license` = `"CC BY-SA 4.0 (Yugipedia)"`, and `fetched_at` (when the page snapshot was downloaded;
left out if the raw file has none).

`src/yugioh_rag/ingestion/pipeline.py`
```python
@dataclass
class IngestStats:
    rulebook: int
    card_text: int
    card_rulings: int
    skipped_files: list[str]


def run_ingest(raw_dir: Path, out_path: Path, rulebook_path: Path | None = None) -> IngestStats: ...
```
- Collect chunks from all three sources. A missing source logs a warning and contributes 0.
- If all three are empty, raise `NoSourcesError` and leave any existing output untouched.
- A malformed JSON file is logged, added to `skipped_files`, and skipped; the run continues.
- Duplicate chunk ids are a bug: raise `ValueError`.
- Write JSONL in UTF-8 (`ensure_ascii=False`) to a temp file in the same folder, then `replace` it into place.

`src/yugioh_rag/cli.py`
```python
def main(argv: list[str] | None = None) -> int: ...
```
- `yugioh-rag fetch [--limit N (default 20)] [--cards FILE] [--refresh] [--skip-cards]`:
  fetches cardinfo (unless cached or `--skip-cards`), then rulings. Prints the FetchReport.
  Exit code 1 if `failed` is non-empty, else 0.
- `yugioh-rag ingest [--rulebook PATH (default <data_dir>/raw/rulebook.pdf)]
  [--rulebook-edition EDITION] [--out PATH]`: prints the counts per source (with the
  rulebook edition) and the output path. Exit code 1 on `NoSourcesError`.
- In `pyproject.toml`: `[project.scripts] yugioh-rag = "yugioh_rag.cli:main"`. `main` is
  wrapped so that `sys.exit(main())` works.
- Use `print` for CLI output only; modules use `logging`.

### Data flow
```
fetch:  YGOPRODeck -> data/raw/cards/cardinfo.json
        cardinfo/--cards -> names -> Yugipedia -> data/raw/rulings/*.json
ingest: rulebook.pdf -> sections -> split_text -> Chunks ┐
        cardinfo.json -> per-card text -> split_text   -> Chunks ├-> chunks.jsonl (atomic)
        rulings/*.json -> clean_wikitext -> split_text -> Chunks ┘
```

## Edge cases
| Case | Behavior |
|---|---|
| `rulebook.pdf` missing | Warn, 0 rulebook chunks, continue |
| PDF has no outline | Headings detected from font styles; none found: one section per page ("Page N") |
| Two-page spreads, multi-column pages | Cut at the gutter, then XY-cut into blocks in reading order |
| Rotated text | Diagram labels kept as their own paragraph; chapter tabs on page edges dropped |
| Overprinted page (back cover) | Skipped and logged |
| Page with no extractable text | Contributes nothing; a section that ends up empty is dropped |
| `cardinfo.json` missing at ingest | Warn, 0 card text chunks |
| `cardinfo.json` missing at fetch with `--skip-cards` and no `--cards` | Error: need a card list, exit 2 (argparse error) |
| Card with no `desc` or empty `desc` | Chunk still created from name and stats line |
| Card name with `&`, `/`, `"`, `#`, non-ASCII | Sent as an encoded query param; filename via `slugify` (hash suffix avoids collisions) |
| Yugipedia `missingtitle` | Cached as `missing: true`, counted in `missing`, no chunk |
| Redirected page | Followed via `redirects=1`; store the final title in `page` |
| 429 / 5xx | Retry 3x with backoff, then mark failed and continue |
| Network error / timeout | Same as 5xx |
| Other 4xx / unexpected JSON | No retry; mark failed and continue |
| Cached file exists, no `--refresh` | Not requested; counted in `cached` |
| Malformed raw JSON at ingest | Logged, listed in `skipped_files`, run continues |
| Text longer than 1500 chars | Split into `:0`, `:1`, ... chunks, all with the same title and metadata |
| All sources empty | `NoSourcesError`, exit 1, previous output kept |
| `--limit 0` | Fetch no rulings (cardinfo only) |
| `--cards` file empty or missing | argparse error, exit 2 |
| Rulebook edition not detected | Warn; chunks have no `edition` and ids no `v<N>-` prefix |
| Page side without a printed number (cover, inside cover) | No `printed_page` |

## Future ideas (not built)
- Older rulebook editions side by side: ids already carry the edition; ingest would need
  to accept several PDFs (e.g. `data/raw/rulebooks/*.pdf`).
- A `format` field on every chunk (TCG, OCG, Speed Duel, ...), e.g. tagging rulings by
  their Yugipedia section ("OCG Rulings" vs "TCG Rulings"), so answers can be filtered
  by game format.

## Steps
1. **Dependencies and config.** `uv add httpx pypdf mwparserfromhell`. Implement `config.py`
   and update `.env.example` and `.gitignore`. Tests: `tests/test_config.py` (defaults,
   env overrides via `monkeypatch`, invalid delay raises).
2. **Models and chunking.** `models.py` and `chunking.py`. Tests: `tests/ingestion/test_chunking.py`
   (blank input, short text, paragraph packing, long paragraph sentence split, hard cut, no
   empty pieces) and `test_models.py` (JSON round trip, `slugify` stability and collisions).
3. **Verify the live APIs once** (manual; not part of the test suite). Fetch YGOPRODeck for
   one card (`?name=Ash%20Blossom%20%26%20Joyous%20Spring`) and Yugipedia for the same card
   plus a nonexistent name. Trim the responses and save them as fixtures under
   `tests/fixtures/`. **If either response shape differs from this spec, stop and update
   the spec before continuing.**
4. **Fetch.** `fetch.py`. Tests: `tests/ingestion/test_fetch.py` using `httpx.MockTransport`
   and a fake `sleep`: success writes a file; cached file is skipped; `--refresh` refetches;
   `missingtitle` gives `missing: true`; 429 then 200 succeeds after retrying; repeated 500
   ends up in `failed` and the loop continues; User-Agent header is sent; `select_card_names`
   handles limit, names file, comments and blanks.
5. **Card text.** `cards.py`. Tests with a 3-card fixture: a monster (full stats), a Link
   monster (no DEF, has linkval), and a spell (no stats); one card with an empty `desc`.
6. **Rulings.** `rulings.py`. Tests: wikitext fixture from step 3 gives clean list lines with
   no `{{`, `[[`, or `<ref`; missing file skipped; long rulings split; metadata carries the URL
   and license.
7. **Rulebook.** `rulebook.py`. Test `sections_from_pages` purely (outline ranges, intro
   section, duplicate starts, no outline, empty pages). Test `load_rulebook`'s outline
   reading with a blank-page PDF built in the test via `pypdf.PdfWriter`
   (`add_blank_page` + `add_outline_item`) in `tmp_path`.
8. **Pipeline.** `pipeline.py`. Tests: combines sources from a `tmp_path` raw dir; missing
   sources give zero counts; all missing raises and leaves existing output untouched;
   malformed JSON is skipped; output lines parse back with `Chunk.from_json`; ids are unique.
9. **CLI.** `cli.py` and the `[project.scripts]` entry. Tests call `main([...])` with
   monkeypatched pipeline and fetch functions: exit codes, argument errors, printed counts.
   Update `CLAUDE.md` (the "Run the app" line and the Commands section).

## Verification
Automated (no network):
```
uv run ruff check . && uv run mypy && uv run pytest -q
```
Manual end to end (real data):
1. Save the official rulebook PDF to `data/raw/rulebook.pdf`.
2. `uv run yugioh-rag fetch --limit 20`. Expect cardinfo saved, 20 rulings handled
   (fetched + missing = 20), `failed` empty, exit 0. Running it again: all 20 counted as `cached`.
3. Create `cards.txt` with `Ash Blossom & Joyous Spring` and `Called by the Grave`, then run
   `uv run yugioh-rag fetch --cards cards.txt --skip-cards`.
4. `uv run yugioh-rag ingest`. Prints non-zero counts for all three sources.
5. Spot checks on `data/processed/chunks.jsonl`:
   - A `card_rulings` chunk titled "Ash Blossom & Joyous Spring" reads as clean text with no wiki markup.
   - A `card_text` chunk for "Called by the Grave" has the correct effect text.
   - Rulebook chunks have real section titles (e.g. about the Chain or Damage Step) with page numbers.
   - No chunk is longer than 1500 chars, and no chunk is empty.

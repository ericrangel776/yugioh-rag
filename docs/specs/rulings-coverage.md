# Spec: Rulings coverage (fetch every Yugipedia rulings page)

## Goal
The index holds text for 14,664 cards but rulings for only **22** of them (the first 20 cards
alphabetically, half of which have no rulings page, plus a few hand-picked cards). Almost every
real ruling question about another card can only be answered from card text. Add
`fetch --all-rulings`, which lists Yugipedia's **Card Rulings** namespace (7,858 pages on
2026-12-02) and downloads every page in batches of 50 (about 175 requests, a few minutes). Ingestion
labels each chunk with its OCG/TCG section and drops superseded rulings.

## Out of scope
- Changing `SYSTEM_PROMPT` (e.g. "prefer TCG when OCG and TCG disagree"). The labels are in the
  chunk text; a prompt rule can be its own spec, judged by `eval --answers`.
- Changing what plain `fetch`, `--limit` or `--cards` do. The default stays 20 cards, one request each.
- Incremental refresh by revision timestamp, and deleting local files for pages removed upstream.
  `--refresh` re-downloads everything.
- Keeping "Previously Official Rulings" in any form.
- Fuzzy or nickname card matching ("Ash"), retrieval tuning (k, cutoff, reranking), chunk sizes.
- OCG/TCG filtering at search time (no `--region` flag, no metadata filter).
- Pages in other namespaces (card text stays from YGOPRODeck).

## Decisions (from the interview)
- Card set: **every page that exists**, found by listing namespace 3008 (`Card Rulings`,
  redirects excluded), then fetched 50 titles per request. No "missing" lookups.
- CLI: a **new `--all-rulings` flag** on `fetch`. Without it, `fetch` behaves exactly as today.
- OCG vs TCG: **keep both, label each chunk** with its level-2 section heading.
- "Previously Official Rulings": **dropped**, along with "References". (Today this content is
  already lost by accident: it sits inside a `{{Previously Official Rulings|...}}` template, and
  `_render_templates` removes every template except `{{Ruling}}`. This spec makes the drop explicit
  and keyed on the heading.)
- Prompt: **unchanged**.
- Eval: **~10 new reviewed ruling questions + no-regress** targets (below).

## Design

### Data flow
```
fetch --all-rulings
  list_rulings_pages()      allpages, ns 3008, nonredirects, follow `continue`   (~16 requests)
  fetch_all_rulings()       skip cached files; batches of 50 via prop=revisions    (~158 requests)
    -> data/raw/rulings/<slugify(card)>.json      (same record shape and path as today)
ingest
  ruling_file_chunks()      clean_sections() -> one split per kept level-2 section
    -> chunk text "Rulings for <card> (<section>):\n..."   metadata["section"] = <section>
index / search / ask / eval: unchanged code
```

### `src/yugioh_rag/ingestion/fetch.py`
New constants:
```python
RULINGS_NAMESPACE = 3008
RULINGS_PREFIX = "Card Rulings:"
BATCH_SIZE = 50  # MediaWiki's limit on titles per query for normal clients
```

New field on `FetchReport` (default keeps the per-card path unchanged):
```python
listed: int = 0  # pages found by list_rulings_pages (all-rulings mode only)
```

New functions:
```python
def list_rulings_pages(client: httpx.Client, *, delay: float, sleep: Sleep) -> list[str]:
    """Full titles ('Card Rulings:X') of every non-redirect page in namespace 3008, in API order.

    GET action=query&list=allpages&apnamespace=3008&apfilterredir=nonredirects&aplimit=max
    &format=json&formatversion=2, merging the response's whole `continue` dict into the next
    request's params until there is no `continue`. Sleeps `delay` between requests.
    Raises FetchError on a bad response shape (no query.allpages list), via _get_with_retry.
    Duplicate titles are removed, order kept.
    """


def fetch_all_rulings(
    client: httpx.Client,
    raw_dir: Path,
    *,
    refresh: bool = False,
    delay: float = 1.0,
    sleep: Sleep = time.sleep,
) -> FetchReport:
    """List every rulings page, then download the ones not cached, BATCH_SIZE per request."""
```
`fetch_all_rulings` details:
- Card name = title with `RULINGS_PREFIX` removed. File path =
  `rulings_dir(raw_dir) / f"{slugify(card)}.json"`, the same path the per-card fetch uses, so files
  from an earlier `fetch --cards`/`--limit` run count as cached.
- `report.listed = len(titles)`. Cached files (unless `refresh`) add to `report.cached` and are
  not requested.
- Each batch: GET `action=query&prop=revisions&rvprop=content&rvslots=main&titles=A|B|...`
  `&format=json&formatversion=2`. Content is at `pages[i].revisions[0].slots.main.content`.
  Map response pages back by `title`. Sleep `delay` before every request except the first
  (listing requests count), like `fetch_rulings`.
- Per page in the response:
  - has content: write the record via `write_json_atomic`, `report.fetched += 1`. The record has the
    same shape as `_fetch_one_ruling`'s:
    `{"card", "page", "url": _page_url(title), "missing": False, "wikitext", "fetched_at"}`.
  - `"missing": true` (deleted between listing and fetch): write a missing record (as
    `_fetch_one_ruling` does), `report.missing += 1`.
  - `"invalid": true`, or no content (e.g. the response was cut short): `report.failed.append(card)`
    with a warning. The next run retries it, because nothing was cached for it.
  - A requested title that is absent from the response: failed, same as above.
- If a batch request raises `FetchError`, every card in that batch goes to `report.failed` and the
  next batch still runs.
- A `FetchError` from `list_rulings_pages` propagates. Nothing is fetched.
- Factor the record-building shared with `_fetch_one_ruling` into one small helper
  (`_ruling_record(card, title, wikitext, missing)`) and use it in both. Don't change anything else
  in the per-card path.

### `src/yugioh_rag/ingestion/rulings.py`
```python
DROPPED_SECTIONS = frozenset({"previously official rulings", "references"})  # compared lowercased


def clean_sections(wikitext: str) -> list[tuple[str, str]]:
    """(level-2 heading, plain body) per kept section, in page order.

    Text before the first level-2 heading gets heading "". Deeper headings (=== Q&A Rulings ===)
    stay inside their level-2 section as a plain line, as today. Sections whose heading is in
    DROPPED_SECTIONS, and all their sub-sections, are dropped. Sections with no body are dropped.
    """


def clean_wikitext(wikitext: str) -> str:
    """Unchanged contract: blocks of 'heading\\nbody' joined by blank lines, built on clean_sections."""
```
- Reuse the existing reference removal, `_render_templates`, and line cleanup. The only parser
  change is tracking heading level (`len(match.group(1)) == 2` starts a new section).
- `ruling_file_chunks`: for each `(section, body)`:
  - `prefix = f"Rulings for {card} ({section}):\n"` if `section` else `f"Rulings for {card}:\n"`
  - pieces = `split_text(body, DEFAULT_MAX_CHARS - len(prefix))`. The section heading is no longer
    repeated as the body's first line, since the prefix carries it.
  - ids stay `card_rulings:{slug}:{i}`, with `i` counting across all sections of the card.
  - metadata adds `"section": section` only when non-empty. Chroma metadata values must be
    str/int/float/bool, so leave the key out rather than storing "".
- The `title` stays `card`, so eval labels and card-name matching are unaffected.

### `src/yugioh_rag/cli.py`
- `fetch` gets `--all-rulings` ("Fetch every Yugipedia rulings page (~8k), 50 per request").
  Put `--all-rulings`, `--limit` and `--cards` in one `add_mutually_exclusive_group()`, so combining
  them is an argparse error (exit 2).
- `--all-rulings` works with `--skip-cards` without a card database (it doesn't need one) and with
  `--refresh`.
- In `_cmd_fetch`, when `args.all_rulings`: call `fetch_all_rulings(client, raw_dir,
  refresh=args.refresh, delay=settings.request_delay_seconds)`. On a listing `FetchError`, print
  `Could not list rulings pages: <error>` to stderr and return 1. Summary line:
  `Rulings: listed N, fetched F, cached C, missing M, failed X`, then the failed names. Exit 1 if
  any failed, as today. The per-card summary line stays exactly as it is.

### Docs
- `CLAUDE.md` Commands: add `--all-rulings` to the fetch line, e.g.
  `uv run yugioh-rag fetch [--limit N | --cards FILE | --all-rulings] [--refresh] [--skip-cards]`.
- No README in the repo, so nothing else to update.

### Eval questions (`eval/questions.jsonl`)
Append ~10 questions with ids prefixed `rulings-`, drafted **after** the fetch from real page
content:
- Cards that were **not** in the old 22. Prefer well-known staples (e.g. Maxx "C", Infinite
  Impermanence, Effect Veiler, Nibiru, the Primal Being, Droll & Lock Bird, Dark Ruler No More,
  Pot of Prosperity, Ghost Ogre & Snow Rabbit), whichever have a relevant ruling.
- The answer must be in an **OCG Rulings or TCG Rulings** section and **not** clear from the card
  text alone (the question would get a wrong or "not covered" answer without the ruling).
- Every question names its card. Use the exact card name; quote it the way users do.
- `expected`: `[{"source": "card_rulings", "title": "<exact card name>"}]`, plus the card_text
  label only if the card text is also needed. Add `verdict` for yes/no questions (aim for ~6). Put
  the ruling sentence in `notes`.
- **The user reviews and approves these before any eval run is recorded.**

## Edge cases
| Case | Behavior |
|---|---|
| `--all-rulings` with `--cards` or `--limit` | argparse error, exit 2, no network |
| `--all-rulings --skip-cards`, no card DB on disk | allowed; rulings only |
| Listing request fails after retries / bad shape | stderr `Could not list rulings pages: ...`, exit 1, no files written |
| Batch request fails after retries | that batch's cards listed as failed; other batches continue; exit 1 |
| Page deleted between listing and fetch (`missing`) | missing record written, counted `missing` |
| Page `invalid`, absent from response, or no content | counted failed, nothing written (retried next run) |
| File already cached (from either fetch mode) | skipped, counted `cached`; `--refresh` re-fetches |
| Run interrupted (Ctrl-C) | files written so far are complete (atomic); rerun resumes via cache |
| Page with only "Previously Official Rulings" (e.g. 8-Claws Scorpion) | zero chunks; the card falls back to card text |
| Page with content before the first `==` heading | that text becomes a section with heading "" and prefix `Rulings for X:` |
| `=== Q&A Rulings ===` under `== OCG Rulings ==` | stays in the OCG section, chunk prefix says `(OCG Rulings)` |
| Long section split into several chunks | every piece carries the `(<section>)` prefix |
| Empty / missing record | zero chunks (unchanged) |
| Old `missing` records from per-card fetches of cards with no page | untouched; still zero chunks |
| Rulings page title not in the card DB (OCG-only card) | ingested anyway; its title joins card-name matching like any card_rulings title |

## Steps
1. Branch: `git checkout -b feat/rulings-coverage`.
2. **Section-aware rulings cleaning** (`rulings.py`): `clean_sections`, `DROPPED_SECTIONS`,
   `clean_wikitext` built on it, section prefix and metadata in `ruling_file_chunks`.
   Tests in `tests/ingestion/test_rulings.py`:
   - OCG and TCG sections become separate chunks with `(OCG Rulings)` / `(TCG Rulings)` prefixes
     and `metadata["section"]`.
   - `== Previously Official Rulings ==` with a sub-heading and plain bullets (not only the
     template form) is dropped, along with its sub-section, and a following `== TCG Rulings ==` is kept.
   - `=== Q&A Rulings ===` stays inside its parent section.
   - Content before the first heading gives prefix `Rulings for X:` and no `section` key.
   - A long section split into several pieces: every piece has the section prefix and is
     <= `DEFAULT_MAX_CHARS`; ids are consecutive across sections.
   - Update existing assertions that the new prefix changes (don't weaken them).
   Verify: `uv run pytest tests/ingestion/test_rulings.py -q`.
3. **Batch fetch** (`fetch.py`): constants, `FetchReport.listed`, `_ruling_record`,
   `list_rulings_pages`, `fetch_all_rulings`. Tests in `tests/ingestion/test_fetch.py` with
   `httpx.MockTransport` (no network):
   - listing follows `continue` across 2 responses and sends `apnamespace=3008`,
     `apfilterredir=nonredirects`
   - 120 titles -> 3 batch requests (50/50/20), `titles` joined with `|`
   - cached files are not requested; `refresh=True` requests them
   - `missing` page -> missing record; `invalid` / absent / no-content page -> failed, no file
   - a batch that 500s past retries -> its cards failed, next batch still fetched
   - listing failure raises `FetchError`
   - sleep is called between requests (injected fake `sleep`, no real waiting)
   - the written record's shape equals the per-card record's (`card`, `page`, `url`, `missing`,
     `wikitext`, `fetched_at`)
   Verify: `uv run pytest tests/ingestion/test_fetch.py -q`.
4. **CLI flag** (`cli.py`): mutually exclusive group, `_cmd_fetch` branch, summary line.
   Tests in `tests/test_cli.py` (mock `fetch_all_rulings` / `make_client` at the module boundary):
   `--all-rulings` calls it and prints the summary; `--all-rulings --cards f` and
   `--all-rulings --limit 5` exit 2; listing `FetchError` -> exit 1 with the message;
   `--all-rulings --skip-cards` with no card DB doesn't error.
   Verify: `uv run pytest tests/test_cli.py -q`.
5. Full check: `uv run ruff check . && uv run mypy && uv run pytest -q`. Commit in small pieces
   (`feat: label rulings chunks by section`, `feat: batch-fetch every rulings page`,
   `feat: fetch --all-rulings`).
6. **Real fetch** (network): `uv run yugioh-rag fetch --all-rulings --skip-cards`. Record
   listed/fetched/cached/missing/failed and the wall time. Rerun it once: expect `fetched 0`,
   with every listed page cached (fewer if pages failed the first time).
7. **Draft eval questions** from the fetched raw pages (see "Eval questions"). Append them to
   `eval/questions.jsonl`. **Stop and ask the user to review them.** Commit
   (`feat: add rulings eval questions`) only after approval.
8. **Before evidence:** with the old index still in place, run `uv run yugioh-rag eval`. It should
   exit 1 and list the new `rulings-` labels as matching no indexed chunk (the cards had no
   rulings). Save the output to `eval/runs/rulings-before.txt`.
9. **Rebuild data:** `uv run yugioh-rag ingest`, then `uv run yugioh-rag index`. Record the
   card_rulings chunk count (before: 22) and index time. The 22 old rulings chunks re-embed
   because their text changed; that's expected.
10. **After eval:** `uv run yugioh-rag eval --out eval/runs/rulings-all.json`, then
    `uv run yugioh-rag eval --answers --out eval/runs/rulings-all-answers-1.json` and `-2.json`.
    Check against the targets below. If a target misses, stop and report. Don't tune k, the cutoff
    or the prompt in this spec.
11. Docs: CLAUDE.md fetch line. Commit `docs: document fetch --all-rulings`. Run the full check
    again.

## Targets (compare with `eval/runs/rulebook-k5.json` and `rulebook-k5-answers-{1,2}.json`)
Retrieval (`eval`):
- The 49 existing questions: hit_rate 1.0; recall >= 0.977; MRR >= 0.85; card_rulings
  hit_rate/recall/MRR 1.0; rulebook metrics unchanged (0.964 recall, 0.882 MRR).
- New `rulings-` questions: every one finds its card_rulings label (first_relevant_rank 1 or 2).
- `offtopic_hits` is reported and not gated (more rulings chunks may fall inside 0.30). The
  answer-side `not_covered` must stay 1.00.

Answers (`eval --answers`, two runs):
- `cites_expected` >= 0.97, `invalid_citations` 0.00, `not_covered` 1.00, `verdict_ok` >= 0.90
  over all questions (today 0.933).
- New `rulings-` questions: verdict_ok on at least all but one of the verdict questions, in each run.

## Verification
```
uv run ruff check . && uv run mypy && uv run pytest -q           # all green
uv run yugioh-rag fetch --all-rulings --cards x.txt              # exit 2 (mutually exclusive)
uv run yugioh-rag fetch --all-rulings --skip-cards               # listed ~7.8k, failed 0
uv run yugioh-rag fetch --all-rulings --skip-cards               # fetched 0 (all cached)
uv run yugioh-rag ingest && uv run yugioh-rag index              # card_rulings chunks >> 22
uv run yugioh-rag search "Maxx C chain Called by the Grave" --source card_rulings --full
                                                                 # chunks show "(OCG Rulings)" prefixes
uv run yugioh-rag ask "Can Effect Veiler be activated during the Damage Step?" --show-context
uv run yugioh-rag eval --out eval/runs/rulings-all.json          # targets above
uv run yugioh-rag eval --answers --out eval/runs/rulings-all-answers-1.json
uv run yugioh-rag eval --answers --out eval/runs/rulings-all-answers-2.json
```
Also check by hand that no indexed chunk contains "Previously Official":
`grep -c "Previously Official" data/processed/chunks.jsonl` -> 0.

# Web demo logging

## Goal
Make the `yugioh_rag` package's INFO log lines show up in the Streamlit process, under
`uv run yugioh-rag web` and on Streamlit Cloud (`deploy/streamlit/streamlit_app.py`). Today only
the parent CLI process calls `logging.basicConfig(level=INFO)`. The Streamlit process that
`yugioh-rag web` starts never does, so `remote_index.ensure_index`'s `downloading the search index`
and `search index ready at ...` lines are dropped (Python's default is WARNING). Those lines are
how a cold start on Streamlit Cloud gets diagnosed. Recorded as a deviation in
`docs/specs/private-index.md` (Result).

## Decisions
Taken from the brief that asked for this fix, so there was no interview:
- Configure the `yugioh_rag` package logger only. The root logger is never touched, so Streamlit's
  own loggers and third-party libraries keep their levels.
- `httpx` stays at WARNING. It logs one INFO line per request, which is noise.
- The token is never logged. Nothing new logs a URL, header or setting value.

## Out of scope
- The CLI's own logging (`cli.main`), and log levels for any other command.
- New log lines, structured or JSON logging, and a log-level setting or env var.
- Streamlit's own logger config (`[logger]` in `.streamlit/config.toml`).

## Design
`src/yugioh_rag/web.py` (the only module that imports streamlit):

```python
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"  # the CLI's format
LOG_HANDLER_NAME = "yugioh_rag.web"


def setup_logging() -> None:
    """Show this package's INFO lines in the Streamlit process. Safe to call on every rerun."""
```

- Get `logging.getLogger("yugioh_rag")` and set its level to INFO.
- If none of its handlers is named `LOG_HANDLER_NAME`, add a `StreamHandler` to stderr with that
  name and `LOG_FORMAT`. Streamlit reruns `main()` on every interaction, and the name check means
  reruns never add a second handler.
- Set `propagate = False`. The package's lines are then printed exactly once, even if something
  later adds a handler to the root logger.
- Set `logging.getLogger("httpx")` to WARNING.
- `main()` calls `setup_logging()` first, before `_load_services()`. The download happens inside
  `_load_services()`, so the handler is in place by then. Both entrypoints (`yugioh-rag web` runs
  `streamlit run web.py`, and Cloud runs `streamlit_app.py`) go through `main()`.

## Edge cases
- **Streamlit reruns** (every click or question): `setup_logging()` runs again and adds nothing.
- **Failed index load, then a retry on the next visit**: same as above. One handler only.
- **Tests that run the page with AppTest** run `main()` inside the pytest process. An autouse
  fixture in `tests/test_web.py` saves the `yugioh_rag` and `httpx` logger state (level,
  handlers, propagate) and restores it after each test, so no handler leaks into later tests or
  breaks `caplog` elsewhere.
- **Token**: `ensure_index` logs no URL or header, and its errors use only the exception type
  name. `httpx` stays at WARNING, so its request lines (which include the URL, never the header)
  are not printed either.

## Steps
1. Add `setup_logging()` and the call in `main()`.
2. Tests in `tests/test_web.py`, no network:
   - `setup_logging()`, then a real `ensure_index` download through `httpx.MockTransport` into
     `tmp_path`. stderr (capsys) has `INFO yugioh_rag.remote_index: downloading the search index`
     and `search index ready`, and not the token.
   - Calling `setup_logging()` twice leaves exactly one handler named `LOG_HANDLER_NAME`, with the
     package at INFO and `httpx` at WARNING.
   - Running the page twice with AppTest leaves exactly one such handler.
3. Update `deploy/streamlit/README.md`, "Check the download locally": look for the two log lines
   instead of saying they are not printed.

## Verification
- `uv run ruff check . && uv run mypy && uv run pytest -q` passes.
- Real run in Git Bash (`.env` holds the index URL, SHA and token):
  `rm -rf /tmp/yugioh-rag-logcheck && YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-logcheck uv run yugioh-rag web --port 8518`.
  Open the page. The server output shows `downloading the search index`, then
  `search index ready at ...`, and never the token. Delete the folder afterwards.

## Result
- Full check: ruff, mypy clean; `pytest -q` 977 passed. The three new tests fail with
  `setup_logging()` disabled.
- Real run (2026-12-06), from the main checkout so its `.env` is used, with this branch's code:
  `YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-logcheck uv run --project <worktree> yugioh-rag web --port 8518`.
  The first page visit printed `INFO yugioh_rag.remote_index: downloading the search index`, then
  `INFO yugioh_rag.remote_index: search index ready at ...\yugioh-rag-logcheck\index`. No line
  matched `github_pat`, `ghp_`, `bearer` or `authorization`, and no `httpx` lines. The temp
  folder was deleted afterwards.
- Not checked here: Streamlit Cloud's log panel (web-demo step 8).

# Spec: LLM provider + `ask` / `chat` (answers with citations)

## Goal
Close the RAG loop: retrieve chunks with the existing `Retriever`, send them as numbered
sources to an LLM, and print a grounded answer that cites its sources inline (`[2]`). The LLM
sits behind one provider interface; DeepSeek is the first provider (via the `openai` SDK, since
DeepSeek's API is OpenAI-compatible), and adding another means one module plus a registry entry.
Users get `yugioh-rag ask QUESTION` for one question and `yugioh-rag chat` for a loop that keeps
the index loaded.

## Out of scope
- Streaming output. `complete()` returns the whole answer.
- Conversation history. In `chat`, every question is standalone (retrieval and prompt use only
  the new question).
- The evaluation set and `eval` command (next spec).
- Providers other than DeepSeek (the registry only makes them easy to add).
- Exposing base URL or temperature as settings (constants in code; temperature 0).
- Query rewriting, rerankers, card-name boosting, token-budget context packing.
- A server or UI.

## Decisions (from the interview)
- Scope: provider interface + DeepSeek provider + `ask` + `chat`, in one spec.
- HTTP client: **`openai` SDK** (new dependency, approved). Imported only in `llm/deepseek.py`.
- Citations: sources are numbered `[1]..[n]` in the prompt; the model cites inline; the CLI prints
  a Sources list under the answer and warns about citations to numbers that do not exist.
- No answer in context: the model must say the rules/rulings found do not cover it, not answer
  from memory.
- No streaming. Context = retriever default, 4 per source (up to 12 chunks, each <= 1500 chars).
  `--k` and `--source` mirror `search`.
- Settings: `LLM_PROVIDER` (default `deepseek`), `LLM_API_KEY`, `LLM_MODEL` (blank = provider
  default, `deepseek-chat`). Base URL is a constant in `llm/deepseek.py`.
- `.env`: a tiny loader in `config.py` reads `./.env` if present; real env vars win. No dependency.
- `chat`: REPL, standalone questions, no history.

## Design

### Dependency
`uv add openai` (pin whatever version uv resolves, `>=` that version, like the other deps).

### `src/yugioh_rag/config.py` (change)
```python
ENV_FILE = Path(".env")          # module-level so tests can monkeypatch it
DEFAULT_LLM_PROVIDER = "deepseek"

@dataclass(frozen=True)
class Settings:
    data_dir: Path
    user_agent: str
    request_delay_seconds: float
    embed_model: str = DEFAULT_EMBED_MODEL
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_api_key: str = field(default="", repr=False)   # never shown in repr/logs
    llm_model: str = ""                                # "" = provider's default

def read_env_file(path: Path) -> dict[str, str]: ...
def load_settings(env_file: Path | None = None) -> Settings: ...   # None -> ENV_FILE
```
- `read_env_file`: missing file -> `{}`. Per line: strip; skip blank lines and lines starting
  with `#`; drop a leading `export `; split on the first `=`; key stripped, value stripped and one
  pair of matching surrounding quotes (`"..."` or `'...'`) removed. A non-blank, non-comment line
  without `=`, or with an empty key, raises `ValueError(f"{path}:{lineno}: expected KEY=VALUE")`.
  Read as UTF-8 (tolerate a BOM: `encoding="utf-8-sig"`).
- `load_settings`: all lookups (existing `YUGIOH_RAG_*` ones included) go through one helper
  `_get(name, file_vars) -> str`: the real env var if set and non-blank, else the `.env` value,
  else `""`. It never writes to `os.environ`. `_read_float` takes the raw string from `_get`.
- `llm_provider` is lowercased and stripped; blank -> `deepseek`. It is **not** validated here
  (the registry does that, so `fetch`/`ingest`/`search` keep working with a bad provider name).

### `src/yugioh_rag/llm/base.py` (new)
```python
Role = Literal["system", "user", "assistant"]

@dataclass(frozen=True)
class Message:
    role: Role
    content: str

@dataclass(frozen=True)
class Completion:
    text: str
    model: str                     # model name the API reports
    input_tokens: int | None
    output_tokens: int | None

class LLMError(Exception):         """Request failed: network, timeout, API error, empty reply."""
class LLMAuthError(LLMError):      """The API key was rejected (401/403)."""
class LLMConfigError(LLMError):    """Unknown provider or missing API key; raised before any request."""

class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...     # e.g. "deepseek"
    @property
    def model(self) -> str: ...    # configured model
    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion: ...
```

### `src/yugioh_rag/llm/deepseek.py` (new; the only module that imports `openai`)
```python
BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2

class DeepSeekProvider:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, *,
                 client: OpenAI | None = None) -> None: ...
    name -> "deepseek"; model -> configured model
    def complete(self, messages, *, max_tokens=1024) -> Completion: ...
```
- `client` defaults to `OpenAI(api_key=..., base_url=BASE_URL, timeout=TIMEOUT_SECONDS,
  max_retries=MAX_RETRIES)`; tests inject a fake object with `.chat.completions.create`.
- `complete` calls `create(model=..., messages=[{"role", "content"}...], temperature=0,
  max_tokens=max_tokens)`.
- Error mapping: `openai.AuthenticationError` / `openai.PermissionDeniedError` -> `LLMAuthError`;
  any other `openai.APIError` (connection, timeout, rate limit, 5xx) -> `LLMError(str(exc))`
  with `from exc`. No choices, or `message.content` `None`/blank -> `LLMError("empty response")`.
- `usage` may be `None` -> token counts `None`.

### `src/yugioh_rag/llm/__init__.py` (change: add the registry)
```python
def make_provider(settings: Settings) -> LLMProvider: ...
PROVIDER_NAMES: tuple[str, ...] = ("deepseek",)
```
- Unknown `settings.llm_provider` -> `LLMConfigError("unknown LLM_PROVIDER 'x'; choose one of: deepseek")`.
- Blank `settings.llm_api_key` -> `LLMConfigError("LLM_API_KEY is not set; add it to .env (see .env.example)")`.
- Each provider is built by a small function that imports its module **inside** the function,
  so importing `yugioh_rag.llm` does not import `openai`. `llm_model or DEFAULT_MODEL`.
- Re-export `Message`, `Completion`, `LLMProvider`, `LLMError`, `LLMAuthError`, `LLMConfigError`.

### `src/yugioh_rag/answer.py` (new)
```python
SYSTEM_PROMPT: str        # see below
NO_CONTEXT_ANSWER = "No relevant rules, card text, or rulings were found in the index for this question."

class Searcher(Protocol):           # Retriever already satisfies it
    def search(self, query: str, *, per_source: int = 4,
               sources: Sequence[Source] | None = None) -> list[Hit]: ...

@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    sources: list[Hit]              # source [n] is sources[n-1]
    cited: list[int]                # valid citation numbers, sorted, unique
    invalid_citations: list[int]    # cited numbers outside 1..len(sources), sorted, unique
    completion: Completion | None   # None when the LLM was not called (no hits)

def source_label(hit: Hit) -> str          # "[rulebook] Title (page 12, printed 10)"; reuse in CLI
def format_context(hits: Sequence[Hit]) -> str
def build_messages(question: str, hits: Sequence[Hit]) -> list[Message]
def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]

class Answerer:
    def __init__(self, searcher: Searcher, provider: LLMProvider, *,
                 per_source: int = 4, sources: Sequence[Source] | None = None) -> None: ...
    def answer(self, question: str) -> Answer: ...
```
- `SYSTEM_PROMPT` (exact wording may be polished, but keep every rule):
  > You are a Yu-Gi-Oh! rules assistant. Answer the question using only the numbered sources
  > provided. Cite each claim with its source number in square brackets, e.g. [2] or [1][3].
  > If the sources do not contain the answer, say that the rules and rulings found do not cover
  > it; do not answer from memory. Card text says what a card does, rulings explain how it
  > resolves, and the rulebook covers general mechanics. Give the direct answer first, then a
  > short explanation.

  The last sentence was later replaced by verdict-first wording; see `docs/specs/verdict-first.md`.
- `format_context`: one block per hit, separated by a blank line:
  `[n] <source_label(hit)>` on the first line, then the full chunk text.
- `build_messages` -> `[Message("system", SYSTEM_PROMPT), Message("user", f"Sources:\n\n{context}\n\nQuestion: {question}")]`.
- `parse_citations`: regex `\[(\d+(?:\s*[,;]\s*\d+)*)\]`, so `[2]`, `[1][3]`, `[1, 3]` all count.
  `[0]` and numbers > n are invalid.
- `Answerer.answer`: blank question -> `ValueError`. Calls `searcher.search(question,
  per_source=..., sources=...)`. No hits -> `Answer(text=NO_CONTEXT_ANSWER, sources=[], cited=[],
  invalid_citations=[], completion=None)` **without** calling the provider. Otherwise
  `provider.complete(build_messages(...))`, parse citations, return. `LLMError` propagates.
  `per_source < 1` -> `ValueError` in `__init__`.

### `src/yugioh_rag/cli.py` (change)
New subcommands:
```
yugioh-rag ask QUESTION [--k N] [--source S]... [--show-context]
yugioh-rag chat [--k N] [--source S]...
```
- `--k` (default 4) and `--source` behave exactly as in `search`. `--show-context` prints the
  full text of each source under the Sources list (for debugging retrieval).
- Shared setup helper, used by `ask` and `chat`, in this order (fail fast, cheapest first):
  1. `make_provider(settings)`; `LLMConfigError` -> message on stderr, exit 1. (So a missing key
     is reported before the embedding model or index is loaded.)
  2. Stale-index warning: move the existing check in `_cmd_search` into `_warn_if_stale(settings)`
     and call it from `search`, `ask`, and `chat` (pure move, same message).
  3. `Retriever(index_dir, _embedder(settings))` with the same error handling as `search`
     (`IndexNotFoundError`, `IndexMismatchError`, `EmbedderError` -> stderr, exit 1).
- `_print_answer(answer, show_context)` writes to stdout (with the same `reconfigure(errors="replace")`
  as `search`):
  ```
  <answer text>

  Sources:
   * [1] [rulebook] Chain Links (page 41, printed 39)
     [2] [card_rulings] Ash Blossom & Joyous Spring
         https://...
  model: deepseek-chat · tokens 2140 in / 182 out
  ```
  `*` marks cited sources; the URL line only when `metadata["url"]` exists; the token part is
  omitted when counts are `None`; the whole Sources/model block is omitted when the LLM was not
  called (no hits). Invalid citations -> stderr
  `Warning: the answer cites [7], which is not one of the 5 sources.`
- `ask` errors: blank QUESTION -> `parser.error`. `LLMAuthError` -> `"<provider> rejected
  LLM_API_KEY."`, exit 1. Other `LLMError` -> `"LLM request failed: <msg>"`, exit 1. Success -> 0.
- `chat`: prints `Ask a rules question (blank line to skip, "exit" or Ctrl-D/Ctrl-Z to quit).`,
  then loops on `input("> ")`. Blank input -> prompt again. `exit`/`quit` (case-insensitive),
  `EOFError`, or `KeyboardInterrupt` -> print a newline, exit 0. Each question -> `Answerer.answer`
  -> `_print_answer`, then a blank line. `LLMAuthError` -> message, exit 1 (every later question
  would fail too). Other `LLMError` -> message on stderr, keep looping.
- Update the module docstring and parser description to list the new commands.

### Docs / config files
- `.env.example`: `LLM_PROVIDER=deepseek`, `LLM_API_KEY=`, commented `# LLM_MODEL=deepseek-chat`;
  drop "not chosen yet"; note that `.env` in the working directory is read automatically.
- `CLAUDE.md`: Commands gets `ask` and `chat`; Stack says "LLM provider: DeepSeek via the `openai`
  SDK, behind `llm.LLMProvider`"; Architecture adds `answer.py`; Conventions: "Only
  `llm/deepseek.py` imports `openai`."

## Edge cases
| Case | Behavior |
|---|---|
| `LLM_API_KEY` blank/missing | `ask`/`chat` exit 1 with the `.env` hint, before loading the index. Other commands unaffected. |
| `LLM_PROVIDER=foo` | `ask`/`chat` exit 1 listing valid providers. Other commands unaffected. |
| `.env` missing | Fine; env vars and defaults only. |
| `.env` malformed line | `load_settings` raises `ValueError` with `path:line` -> existing `parser.error` path (exit 2). |
| Real env var and `.env` both set | Real env var wins (unless blank). |
| `.env` with BOM, quotes, `export`, comments | Parsed correctly. |
| Key printed anywhere | Never: `repr=False` on the field; error messages never include it. |
| Blank question (`ask ""`) | `parser.error` (exit 2), like `search`. |
| No index / model mismatch / embedder failure | Same messages and exit 1 as `search`. |
| Retrieval returns no hits | Print `NO_CONTEXT_ANSWER`; LLM not called; no Sources block. |
| Model cites `[9]` with 5 sources | Answer printed as is; stderr warning; `[9]` in `invalid_citations`. |
| Model cites nothing | Allowed (e.g. "not covered" answers); no `*` marks. |
| Wrong key (401) | "deepseek rejected LLM_API_KEY.", exit 1 (in `chat` too). |
| Network error / timeout / 429 / 5xx | SDK retries twice, then "LLM request failed: ...", exit 1 (`ask`) or continue (`chat`). |
| API returns empty content / no choices | `LLMError("empty response")`, handled as above. |
| `usage` missing | Token counts `None`; footer shows only the model. |
| Non-cp1252 chars on Windows console | `errors="replace"`, as in `search`. |
| `chat`: blank line / `exit` / Ctrl-D / Ctrl-C | Reprompt / quit 0 / quit 0 / quit 0. |

## Steps
Create branch `feat/ask` first. Run the full check after each step.

1. **Config + `.env`.** Add the fields, `ENV_FILE`, `read_env_file`, `_get`, `load_settings(env_file)`.
   Add an autouse fixture in `tests/conftest.py` that monkeypatches `yugioh_rag.config.ENV_FILE`
   to a non-existent path under `tmp_path`, so a developer's real `.env` never leaks into tests;
   also `delenv` the three `LLM_*` vars there. Tests in `tests/test_config.py`: defaults, file
   parsing (comments, blank, `export`, quotes, BOM), env-wins, blank env falls back to file,
   malformed line error with line number, key absent from `repr(settings)`.
2. **Provider interface + DeepSeek.** `uv add openai`. Add `llm/base.py`, `llm/deepseek.py`,
   registry in `llm/__init__.py`. Tests in `tests/llm/` (new package) with a fake client object:
   request shape (model, temperature 0, max_tokens, message dicts), `Completion` fields, `usage=None`,
   empty content -> `LLMError`, `openai.AuthenticationError` -> `LLMAuthError`,
   `openai.APIConnectionError` -> `LLMError` (build real SDK exceptions with an `httpx.Request`/
   `httpx.Response`), registry: unknown provider, blank key, custom `LLM_MODEL`, default model.
   Add a guard test that scans `src/` and fails if any file other than `llm/deepseek.py`
   contains `import openai` or `from openai`.
3. **`answer.py`.** Tests in `tests/test_answer.py` with a `FakeSearcher` and a `FakeProvider`
   (records messages, returns a canned `Completion` or raises): `format_context` numbering and
   labels, `build_messages` roles/content, `parse_citations` (`[2]`, `[1][3]`, `[1, 3]`, `[0]`,
   out of range, duplicates, none), no hits -> provider not called, `per_source`/`sources`
   passed through, blank question and `per_source=0` -> `ValueError`, `LLMError` propagates.
4. **CLI `ask`.** Extract `_warn_if_stale`; add the setup helper, `_print_answer`, `ask`.
   Tests in `tests/test_cli_ask.py` reusing the `FakeRetriever` pattern from
   `tests/retrieval/test_cli_retrieval.py` and monkeypatching `cli.make_provider`: happy path
   output (answer, `*` marks, URL, footer), invalid-citation warning on stderr, no hits,
   missing key exits 1 **without** constructing the retriever, auth error, generic `LLMError`,
   index missing, `--k`/`--source` passed through, `--show-context`, blank question exit 2.
   Existing `search` tests must still pass unchanged.
5. **CLI `chat`.** Tests feeding input via `monkeypatch.setattr("builtins.input", ...)` from a
   list (raising `EOFError` at the end): two questions answered with one retriever construction,
   blank line skipped, `exit` quits 0, `KeyboardInterrupt` quits 0, `LLMError` on one question
   then the next succeeds, `LLMAuthError` exits 1.
6. **Docs.** `.env.example`, `CLAUDE.md` (Commands, Stack, Architecture, Conventions).
7. **Manual smoke test** with a real key (see Verification). Not automated: it uses the network.

## Verification
- Full check, must pass:
  `uv run ruff check . && uv run mypy && uv run pytest -q`
- No network in tests: every LLM call goes through a fake client/provider (the guard test also
  keeps `openai` confined to `llm/deepseek.py`).
- Manual end to end (needs `data/index/` built and `LLM_API_KEY` in `.env`):
  - `uv run yugioh-rag ask "Can I activate a Trap Card the same turn I Set it?"` -> a "no" answer
    citing a rulebook source, with a Sources list and a model/tokens footer.
  - `uv run yugioh-rag ask "What does Ash Blossom & Joyous Spring do?" --source card_text --source card_rulings`
    -> answer citing card text/rulings only.
  - `uv run yugioh-rag ask "What is the best pizza topping?"` -> says the sources do not cover it.
  - `LLM_API_KEY= uv run yugioh-rag ask "test"` with no key in `.env` -> exit 1, `.env` hint, fast
    (no model load).
  - `uv run yugioh-rag chat` -> two questions, then `exit`.
  - If `deepseek-chat` is rejected as a model name, check DeepSeek's docs for the current id and
    update `DEFAULT_MODEL` (one constant).

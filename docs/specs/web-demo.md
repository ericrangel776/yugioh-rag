# Spec: Public web demo (Streamlit Community Cloud) and README showcase

## Goal
A recruiter should be able to try the assistant from a link in about a minute, with nothing to
install, and should see real results right away even if the app is still waking up. Build a small
Streamlit chat app over the existing `Answerer`/`Conversation`, host it free on Streamlit
Community Cloud, and add a showcase (live link, screenshot/GIF, example answers) to the top of the
README. The rulebook stays private, and the DeepSeek spend is capped.

## Decisions
From the interview (2026-12-04):
- **Live demo on Streamlit Community Cloud** plus a **README showcase**. Hugging Face Gradio/Docker
  Spaces now need a paid plan ("require a paid plan to create: PRO for personal accounts",
  huggingface.co/docs/hub/spaces-overview). The free 512 MB hosts are too small: a loaded
  `Retriever` peaks at about 600 MiB (measured 2026-12-04, Windows working set).
- **The rulebook is included** but never public. The prebuilt index is a release asset in a
  separate **private** GitHub repo, downloaded at startup with a read-only token. Visitors see what
  the CLI shows: titles, pages, links and the model's answer. Chunk text is never displayed.
- **Your DeepSeek key, capped**: a per-visitor hourly limit, a global daily limit, and question
  length capped. Past a limit, the app shows the retrieved sources without calling the LLM. You
  also set a spend limit in the DeepSeek account. (2026-12-06: DeepSeek is prepaid with no
  documented spend-limit setting, so the limit is a small balance on a demo-only key; see
  `deploy/streamlit/README.md` §4.)
- **The repo goes public** once this is merged, with history kept as is (author email visible).
  The visibility change needs your final OK at that point.
- **Streamlit is an optional extra** (`demo`). The core install is unchanged, and only `web.py`
  imports `streamlit`.

Not asked; stated as assumptions (change any in review):
- Limits default to **10 questions per visitor per hour** and **200 per day in total**. At about
  3k input tokens per question, 200 a day stays well under a dollar a day at DeepSeek's prices.
  Counters live in memory and reset when the app restarts.
- Questions are capped at **300 characters**.
- **The index is hosted as a GitHub release asset**, not on Hugging Face. That means no new account
  and no new dependency (`httpx` is already one), plus a SHA-256 check.
- **Chat keeps follow-up history** (the `Conversation`, last 3 turns) per browser session, with a
  "New conversation" button. A follow-up costs one extra small LLM call and counts as one
  question.
- **Deployment layout**: Community Cloud reads the dependency file in the entrypoint's folder
  before the repo root (`uv.lock` comes first at root, and its handling of extras is undocumented).
  So the entrypoint is `deploy/streamlit/streamlit_app.py`, next to a `requirements.txt` that
  `uv export` generates from `uv.lock` (exact pins, without the project itself). The entrypoint puts
  `src/` on `sys.path`. CI fails if that file drifts from `uv.lock`.

## Out of scope
- Any change to retrieval, prompts or eval. The demo uses the default settings, and round 3 is
  unaffected.
- Accounts, login, OAuth, analytics, or persisting chats or counters across restarts.
- Streaming tokens, mobile-specific layout.
- Konami assets: the Yu-Gi-Oh logo, card art, the card-name font, or copies of official card
  frames. The theme evokes a card game with original colors and typography only.
- A GitHub Pages site. The showcase is the README.
- Hiding the commit author email (a history rewrite).
- Shrinking memory to fit 512 MB hosts.

## Design

### Settings (`src/yugioh_rag/config.py`, still the only reader of env/settings)
New `Settings` fields:
| field | env var | default |
|---|---|---|
| `demo_hourly_limit: int` | `YUGIOH_RAG_DEMO_HOURLY_LIMIT` | 10 |
| `demo_daily_limit: int` | `YUGIOH_RAG_DEMO_DAILY_LIMIT` | 200 |
| `index_url: str` | `YUGIOH_RAG_INDEX_URL` | "" (no download) |
| `index_token: str` (`repr=False`) | `YUGIOH_RAG_INDEX_TOKEN` | "" |
| `index_sha256: str` | `YUGIOH_RAG_INDEX_SHA256` | "" (required when `index_url` is set) |

The limits are positive integers, so 0 or a negative value raises `ValueError`.
`load_settings(env_file=None, *, extra_vars: Mapping[str, str] | None = None)`: `extra_vars` (string
values from `st.secrets`) rank between real env vars and `.env`. That way the app works even if a
Cloud secret is not exported to `os.environ` (one forum report says this happens).

### `src/yugioh_rag/demo.py` (no streamlit import; fully unit-tested)
- `MAX_QUESTION_CHARS = 300`.
- `class UsageLimiter(hourly: int, daily: int, clock: Callable[[], float] = time.time)`,
  thread-safe (`threading.Lock`; Streamlit runs sessions in threads):
  - `acquire(client: str) -> Literal["ok", "client", "daily"]`: a sliding one-hour window per
    client, plus a total that resets at the UTC day boundary. It counts the question when it
    returns "ok", so two sessions at once can't overshoot the daily cap. (Changed during
    implementation from a read-only `check` plus `record` after success, which could overshoot.)
  - `refund(client: str) -> None`: gives the question back when the LLM call fails, so failed
    calls are free.
  - `remaining_today() -> int`.
- `client_key(headers: Mapping[str, str], ip: str | None, session_id: str) -> str`: the first
  `X-Forwarded-For` entry, else `ip`, else `session:<id>`. A spoofed header only changes which
  bucket a visitor lands in. The global daily limit is the real cost cap.
- `validate_question(text: str) -> str | None`: returns an error message for a blank or too-long
  question, otherwise `None`.
- `sources_markdown(answer: Answer) -> str`: one line per source, in order, marked when cited:
  `**[2]** rulebook · Battle Phase (page 21)` or a linked card title for card_text and
  card_rulings (the same URLs as the CLI). It never includes chunk text.
- `sources_only_markdown(hits: Sequence[Hit], reason: str) -> str`: the reply when a limit is hit
  or the LLM fails.

### `src/yugioh_rag/remote_index.py` (no streamlit import)
- `ensure_index(index_dir: Path, url: str, token: str, sha256: str, *, client: httpx.Client) -> bool`:
  - If `index_dir` already holds `chroma.sqlite3`, it returns `False` and downloads nothing, so
    local dev uses `data/index`.
  - Otherwise it does `GET url` with `Accept: application/octet-stream`, an `Authorization: Bearer`
    header when a token is set, and `follow_redirects=True`. httpx drops `Authorization` when the
    redirect goes to the signed storage host.
  - It streams the download to a temp file and checks the SHA-256. On a mismatch it raises
    `IndexDownloadError`.
  - It extracts the `.tar.gz` with `tarfile`'s `filter="data"`, which rejects absolute paths, `..`
    and links. Extraction goes to a temp dir next to `index_dir`, then an atomic rename, and it
    returns `True`.
- `IndexDownloadError(Exception)`. Its messages never include the token.

### `src/yugioh_rag/web.py` (the only module importing `streamlit`)
- `main() -> None`, a Streamlit script body:
  - `st.set_page_config`, then a title and a one-paragraph explanation with the GitHub link.
  - Loading: `@st.cache_resource` builds the shared services once per process. That covers
    `ensure_index`, the `Retriever` (default settings), `make_provider`, the `Answerer` and the
    `UsageLimiter`, all under a spinner that reads "Waking up: loading the rules index…".
  - Each browser session keeps its own `Conversation` in `st.session_state`.
  - The UI is `st.chat_input`, the chat history as `st.chat_message`, and each answer followed by
    an expander "Sources (n)".
  - 4 example-question buttons, taken from the README demo questions.
  - A "New conversation" button calls `Conversation.reset()`.
  - Sidebar: how it works (3 bullets), data attribution (Yugipedia CC BY-SA 4.0 with links,
    YGOPRODeck, "Rulebook © Konami; not affiliated with Konami"), the limits, and the questions
    left today.
  - If `LLM_API_KEY` is missing, the app runs in retrieval-only mode and says so in a banner.
- `deploy/streamlit/streamlit_app.py`: adds `<repo>/src` to `sys.path`, then
  `from yugioh_rag.web import main; main()`.

### Theme: "Chain Resolution", chosen 2026-12-06 (replaces "Duel table" below)
- Concept: the conversation is a chain. Each question is "Chain link NN" with a red diamond node
  on a vertical spine; each answer is "Resolution NN" in a cut-corner panel with a large
  RULING YES/NO stamp. Daily questions left show as a life-point style counter (`0187`) in the
  masthead. Original shapes and type only: still no Konami logo, card art, card fonts or frames.
- Tokens (in `src/yugioh_rag/web.css` as CSS variables): ink `#0B0C0F`, panel `#13151A`, bone
  `#EDE7DC` (text, YES, rulebook), muted `#928D86`, one accent red `#EF4135` (chain links, NO,
  rulings). Card sources are outlined bone. Type: Big Shoulders Display (titles, verdicts,
  counter), IBM Plex Sans (body), IBM Plex Mono (labels), all OFL, loaded through
  `.streamlit/config.toml`. Every text pair passes WCAG AA (lowest: red on panel, 4.76:1).
- Shape: top-left and bottom-right corners cut (`clip-path`), square elsewhere.
- **Changed decision:** the CSS now targets Streamlit's `data-testid` attributes (chat message,
  avatar, expander, chat input, sidebar) to draw the spine and panels. These can change between
  Streamlit versions; the version is pinned by `uv.lock` and `deploy/streamlit/requirements.txt`,
  and if a selector stops matching the page falls back to plain Streamlit styling, not a broken
  layout. Recheck the page in a browser after any Streamlit upgrade.

### Theme: "Duel table" (dark), chosen 2026-12-04 (superseded)
- `.streamlit/config.toml` at the repo root (Community Cloud and `streamlit run` from the repo
  root both read it) holds the `[theme]` settings:
  - `base = "dark"`, `backgroundColor = "#0E1117"`, `secondaryBackgroundColor = "#1A1F2E"`,
    `textColor = "#E8E6E3"`, `primaryColor = "#C9A227"` (antique gold).
  - A serif display font for headings, an OFL font such as Cinzel. Load it by whatever means the
    installed Streamlit supports (checked in step 1 with `streamlit config show`). If headings
    can't take a custom font through config, use a small CSS rule instead.
- Source badges by type, in the sources panel: RULEBOOK in gold `#C9A227`, RULING in teal
  `#2DB3A0`, CARD in amber `#E08A2E`. Small rounded pills with dark text, rendered as HTML in
  `sources_markdown`. Titles are escaped (`html.escape`), so a card name can't inject markup.
- Custom CSS stays small: one `<style>` block for the badge classes and the heading font, scoped to
  our own class names (`.yr-badge`, `.yr-title`). No selectors on Streamlit's internal DOM, which
  changes between versions.
- Title "YU-GI-OH RULES ASSISTANT" in the heading font and gold, with the tagline "Ask a rules
  question. Answers cite the rulebook, card text and official rulings." under it. The footer says
  "Unofficial fan project, not affiliated with Konami".
- Contrast: the body text and the badge text on their backgrounds meet WCAG AA (4.5:1). Checked in
  step 4 with a contrast calculation, recorded in Result.

### CLI (`src/yugioh_rag/cli.py`)
`yugioh-rag web [--port N]` runs `sys.executable -m streamlit run <path of web.py's runner>`.
If streamlit is not installed, it prints `Install the demo extra: uv sync --extra demo` to stderr
and exits 1.

### Packaging, CI, docs
- `pyproject.toml`: `[project.optional-dependencies] demo = ["streamlit>=1.68"]`, then `uv lock`.
- `deploy/streamlit/requirements.txt`: generated with
  `uv export --extra demo --no-dev --no-emit-project --no-hashes -o deploy/streamlit/requirements.txt`.
- `.github/workflows/ci.yml`:
  - `uv sync --locked --extra demo`.
  - A step that re-runs the export into a temp file and `diff`s it against the committed
    `requirements.txt`.
- `.gitignore`: `.streamlit/secrets.toml`.
- `.env.example`: the new variables, commented.
- `deploy/streamlit/README.md`: the deploy runbook (below).
- README:
  - A "Try it" block under the intro: the live link, a screenshot or GIF, and the line "If the
    app is asleep, click the wake-up button; the first load takes about a minute".
  - A "Run the web demo locally" line.
  - The new settings in Configuration.
- CLAUDE.md: the `web` command, the new modules in Architecture, and "Only `web.py` imports
  `streamlit`" under Conventions.

## Edge cases
| case | behavior |
|---|---|
| blank question / over 300 chars | inline message, no search, no LLM call, not counted |
| no hits | `NO_CONTEXT_ANSWER`, no LLM call, not counted |
| visitor over the hourly limit | sources-only reply: "You've reached the demo limit of 10 questions per hour…" |
| daily limit reached | sources-only reply for everyone until UTC midnight, and the sidebar shows 0 left |
| `LLMError` (timeout, 5xx), or a rewrite failure on a follow-up | sources-only reply with "The language model is unavailable right now"; history unchanged; not counted |
| `LLMAuthError` / missing key | retrieval-only mode banner; the key is never shown |
| index download fails / SHA mismatch | `st.error` with a generic message, details in the logs (no token), and the app stops (`st.stop()`) |
| index already on disk (local dev) | no download |
| app restarts | counters reset, which is acceptable for a demo (documented) |
| two sessions at once | the shared `Retriever` is read-only; the limiter is locked |
| tar entry with `..` or an absolute path | rejected by `filter="data"`; `IndexDownloadError` |

## Steps
1. **Dependency and settings.** Add the `demo` extra, `uv lock`, the `Settings` fields and
   `extra_vars`, and `.env.example`, with tests in `tests/test_config.py`. Verify: the full check,
   and `uv run python -c "import streamlit"`. Also check whether streamlit ships `py.typed`; if
   mypy strict complains, add a narrow `[[tool.mypy.overrides]]` for `streamlit.*` only.
2. **`demo.py`** with tests in `tests/test_demo.py`: a fake clock for the hour window and the UTC
   day rollover, threads hitting `check`/`record`, `client_key` fallbacks, question validation, and
   source markdown (cited marks, links, no chunk text). Verify with the full check.
3. **`remote_index.py`** with tests in `tests/test_remote_index.py`, using `httpx.MockTransport`
   and no network: the existing index is skipped, the token is sent, a redirect is followed, a SHA
   mismatch raises without leaving files, a traversal tar is rejected, and the token never
   appears in error text. Verify with the full check.
4. **`web.py`, the entrypoint and `yugioh-rag web`.**
   - Tests in `tests/test_web.py` use `streamlit.testing.v1.AppTest` with fake services injected
     through a module-level factory that the test monkeypatches. Cases: a question gets an answer
     with cited sources; a limit hit gets a sources-only reply; a blank question gets a message;
     New conversation clears the history.
   - Also a `tests/llm/test_registry.py`-style test that only `web.py` imports streamlit, and a
     CLI test for the missing-streamlit message.
   - Verify with the full check, then run `uv run yugioh-rag web` locally and **look at it in
     Chrome**: ask the README questions, a follow-up, an off-topic question, and a 301-character
     question. Check the theme: the gold title, the badge colors, and readable contrast.
5. **CI and the requirements export.** Commit the exported `deploy/streamlit/requirements.txt` and
   add the sync step to CI. Verify that the PR's CI passes.
6. **Prepare the private index** (with your OK, using `gh` on your account). **Done
   2026-12-06**; spec, checks and result in `docs/specs/private-index.md`:
   - Create a private repo `yugioh-rag-data`.
   - Upload `index.tar.gz` (about 92 MB) to a release, and print its SHA-256 and asset API URL.
   - You create a fine-grained token with read-only Contents access to that repo only.
7. **Docs.** Write `deploy/streamlit/README.md`, the README "Try it" section (with a local
   screenshot until the live link exists), and the CLAUDE.md updates. Then the PR.
8. **Deploy (you, in the Streamlit Cloud web UI, after the PR is merged and the repo is public):**
   - New app from `main`, entrypoint `deploy/streamlit/streamlit_app.py`, Python 3.12 or 3.13
     under Advanced settings, and a custom subdomain.
   - Secrets: `LLM_API_KEY`, `YUGIOH_RAG_INDEX_URL`, `YUGIOH_RAG_INDEX_TOKEN`,
     `YUGIOH_RAG_INDEX_SHA256`.
   - Cap the DeepSeek spend: a demo-only key and a small prepaid balance, no auto-recharge
     (`deploy/streamlit/README.md` §4).
9. **Verify live** (me, in Chrome): the cold start completes, the README questions answer with
   sources, the limit message appears after lowering `YUGIOH_RAG_DEMO_HOURLY_LIMIT` to 2
   temporarily, and the memory stays under the Cloud limit (check the app logs and "Manage app").
   **Header check** (added by `demo-hardening.md`): log the real `X-Forwarded-For` shape once,
   by temporarily logging the number of entries and which one is the connection's own address
   in `web._client` (never the full addresses). Confirm how many proxies append an entry, set
   `YUGIOH_RAG_TRUSTED_PROXIES` to that number in the secrets if it isn't 1, then remove the log
   line. Two browsers on different networks must then count separately against the hourly limit.
   Then the final README link and GIF go in a small follow-up PR, a `v0.1.0` tag and GitHub
   release, and repo topics.

## Verification
- Every code step: `uv run ruff check . && uv run mypy && uv run pytest -q` passes (show output).
- Local UI: `uv sync --extra demo && uv run yugioh-rag web`, checked in Chrome (step 4).
- Requirements in sync: `uv export --extra demo --no-dev --no-emit-project --no-hashes | diff -
  deploy/streamlit/requirements.txt` prints nothing (and in CI).
- Live: step 9 in Chrome. Record the cold-start time and the peak memory in this spec's Result.

## Risks
- **Memory on Community Cloud**: the docs say 690 MB to 2.7 GB (Feb 2024 figures, "may change"),
  and we need about 750 MB. If the app dies with "Oh no", the fallback is the paid/cheap hosts
  from the interview. Record that and stop. Don't start a memory refactor without a new spec.
- **Visitor IP on Cloud is unverified** (`st.context.ip_address` may be the proxy). Step 9 checks
  it. If every visitor shares one key, the hourly limit becomes global. That is still safe for
  cost, so we note it and keep the daily cap as the guard.

## Header check (step 9), 2026-12-07
- Logged once on Community Cloud (counts and address kinds only): X-Forwarded-For has 2 entries,
  both private; the connection address is loopback; no `X-Real-IP`, `Forwarded` or
  `X-Forwarded-Proto`. The visitor's public address reaches the app nowhere, so no
  `YUGIOH_RAG_TRUSTED_PROXIES` value can find it, and every visitor shared one hourly bucket.
- Decision (user, 2026-12-07): count per browser session. `client_key` now skips internal
  addresses (private, carrier-grade NAT, loopback, link-local, unspecified; IPv4-mapped IPv6
  unmapped first), so on Cloud it falls through to `session:<id>`. A visitor can reset the hourly
  limit by opening a new session; the 30-question session cap, the 8-second gap and the daily cap
  still apply, and the daily cap and the DeepSeek balance stay the cost guards (as in Risks).
  `YUGIOH_RAG_TRUSTED_PROXIES` stays 1; it still matters on hosts that pass a public address.
- Also found: a push to `main` shows "Updated app!" in the logs but keeps running the old
  `src/yugioh_rag/*.py`, because Streamlit only reloads modules under the entrypoint's folder
  (`deploy/streamlit/`). Code changes need **Reboot app** (now in the deploy guide).

## Result (step 9, live check), 2026-12-08 UTC
Live at https://yugioh-rules-assistant.streamlit.app/ (Streamlit Community Cloud, Python 3.13).
- **First deploy**: "The demo couldn't load its search index"; the logs showed HTTP 401 from the
  index download (a wrong `YUGIOH_RAG_INDEX_TOKEN` secret). Fixed by the user; the error message
  and the logs named the cause, and the token never appeared in the logs.
- **Cold start**: about 50 s from "Uvicorn server started" (03:33:04) to the index downloaded,
  unpacked and loaded and the embedding model fetched (03:33:51).
- **Answers**: the first-turn attack, Monster Tokens and Ash Blossom examples each answered with
  a RULING NO badge, citation chips and a source list. An off-topic question (banana bread) was
  refused without an LLM call.
- **Limits** (with `YUGIOH_RAG_DEMO_HOURLY_LIMIT = 2` and a reboot): in one session, questions 1
  and 2 were answered and question 3 got "You've reached the demo limit of 2 questions per hour"
  with sources only. A second session (new tab) was answered in full, so sessions count
  separately. The counter went 200 -> 198 -> 197: the blocked question wasn't counted.
- **Logs**: no errors after startup; no token, `sk-` key or `Bearer` header anywhere.
- **Memory**: not measurable. "Manage app" shows no memory figure; the app never restarted or
  showed "Oh no" across several reboots and the tests above, so it fits Cloud's limit.
- Settings and secrets only take effect on **Reboot app** (the services, limiter included, are
  built once per process), like code changes (see the header check above).

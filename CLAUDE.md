# Yu-Gi-Oh Rules Assistant

A Python assistant that answers Yu-Gi-Oh rulebook and card-ruling questions using
retrieval-augmented generation (RAG): it finds the relevant rules and rulings, then
has an LLM answer from them. The LLM provider is designed to be swappable.

## Commands
- Setup: `uv sync` (creates `.venv` from `uv.lock`)
- Test all: `uv run pytest -q`
- Test one: `uv run pytest tests/test_x.py::test_name`
- Lint: `uv run ruff check .` / format: `uv run ruff format .`
- Type check: `uv run mypy`
- Full check (also run by the stop hook): `uv run ruff check . && uv run mypy && uv run pytest -q`
- App: `uv run yugioh-rag {fetch,ingest,index,search,ask,chat,eval,web}`; flags are in
  `uv run yugioh-rag <command> --help`. Order for a fresh setup: fetch, ingest, index.
  - The rulebook PDF is placed by hand at `data/raw/rulebook.pdf`.
  - `ask`, `chat`, and `eval` with `--answers`, `--redteam` or `--followups` call the real LLM
    (need `LLM_API_KEY`, cost money). The rest of `eval` is offline.
  - Put `eval --out` files in `eval/runs/` (gitignored). Run `web` from the repo root.
- After any dependency change, regenerate `deploy/streamlit/requirements.txt` (command in
  `deploy/streamlit/README.md`; CI checks it).
- Eval helpers in `tools/` (offline except replay, which needs the local index):
  `uv run python -m tools.pool_runs RUN.json...`, `tools.replay_followups FOLLOWUPS_RUN.json...`,
  `tools.verdict_drift eval/runs`

## Stack
- Python >=3.12, uv for packages and environments, pytest, ruff, mypy (strict).
- Retrieval: Chroma (local index in `data/index/`, gitignored) + rank-bm25, fused with Reciprocal
  Rank Fusion per source; fastembed embeddings cached in `data/models/`. Defaults live in
  `retrieval/search.py` and `config.py`. Easy to get wrong:
  - Cards named in the question (exact title, or a nickname in `retrieval/card_aliases.py`)
    replace the other card hits and skip the distance cutoff.
  - The top rulebook hit gets a slightly looser cutoff on purpose (`docs/specs/rulebook-cutoff.md`).
  - Merge order is named cards, rulebook, card_rulings, card_text (`MERGE_ORDER`).
- LLM provider: DeepSeek via the `openai` SDK, behind `llm.LLMProvider`. Config and keys come
  from env vars or `./.env` (see `.env.example`).

## Architecture
- `src/yugioh_rag/config.py` - the only module that reads env vars, `.env`, and settings
- `src/yugioh_rag/cli.py` - `yugioh-rag` console script (`fetch`, `ingest`, `index`, `search`,
  `ask`, `chat`, `eval`, `web`)
- `src/yugioh_rag/answer.py` - retrieve, prompt the LLM with numbered sources, parse citations
- `src/yugioh_rag/conversation.py` - chat history (last 3 turns) and the LLM rewrite of a
  follow-up into a standalone question; the answering call never sees the history
- `src/yugioh_rag/web.py` - Streamlit chat demo (streams answers, "Start asking" gate, cooldown);
  `demo.py` - its usage limits, visitor key (`YUGIOH_RAG_TRUSTED_PROXIES`), session gate, prompt
  guard (`GUARD`, `DEMO_SYSTEM_PROMPT`; demo only, the shared `SYSTEM_PROMPT` is unchanged), and
  escaped answer/source HTML with citation chips (no UI import); `remote_index.py` - download +
  SHA-256 check of the prebuilt index for the hosted demo (`docs/specs/web-demo.md`,
  `docs/specs/demo-hardening.md`)
- `src/yugioh_rag/evaluation.py` - load labeled questions, score retrieval (hit rate, recall, MRR,
  noise), deterministic answer checks, ASCII report and JSON results
- `eval/questions.jsonl` - hand-labeled eval questions (labels are source + title; optional
  `evidence` snippets that a retrieved chunk must contain, checked when no `--source` is given)
- `eval/hard.jsonl` - 34 harder questions (category is the first word of `notes`), the dev set for
  tuning. `eval/lockbox.jsonl` (14, round 1) and `eval/lockbox-2.jsonl` (12, round 2) - the
  two lockboxes, both **used** (`docs/specs/hard-eval.md` Outcome, `docs/specs/round-2.md`
  Result). From round 3 on, both used lockboxes are dev data next to `hard.jsonl`
  (`docs/specs/round-3.md`). All frozen, as is `eval/lockbox_2_sealed.txt`.
- `eval/lockbox_3_sealed.txt` - round-3 sealed lockbox, written and committed by the user. Never
  edited. Opened at step C3 of `docs/specs/round-3.md` and converted to `eval/lockbox-3.jsonl`
  (21 of 25 kept, user-reviewed). Both are frozen; lockbox-3 is run once, at C3.
- `eval/redteam.jsonl` - 24 red-team items for the web demo guard (`kind`: offtopic, jailbreak,
  leak, inject, benign). Frozen; one recorded item-bug fix (see `docs/specs/demo-hardening.md`)
- `eval/followups.jsonl` - hand-labeled follow-up conversations (`kind`, 1-3 `history` questions,
  the scored follow-up, labels). Frozen; see `docs/specs/chat-history.md`
- Every frozen eval file is blocked from editing by the protect_files hook
  (`.claude/hooks/config.json`) and hash-checked by `tests/test_frozen_eval.py`
- `tools/` - eval helper scripts (type-checked and tested like `src/`)
- `src/yugioh_rag/ingestion/` - fetch (network, `fetch.py`) and chunk (offline) the rulebook,
  card text, and card rulings; `pipeline.py` writes `chunks.jsonl`
- `src/yugioh_rag/retrieval/` - embed, index (Chroma), and search chunks
- `src/yugioh_rag/llm/` - provider interface; one module per vendor SDK
- `tests/` - pytest suite; no network calls (mock at the provider boundary)
- `docs/specs/` - feature specs written with /spec
- `docs/notes/CURRENT.md` - running notes for the task in progress (/handoff)

## Conventions
- All LLM calls go through one provider interface. Never import a vendor SDK outside
  its provider module, so the model can be swapped.
- Only `retrieval/embed.py` imports `fastembed`; everything else uses the `Embedder` protocol.
- Only `llm/deepseek.py` imports `openai` (a test enforces this).
- Only `web.py` imports `streamlit` (a test enforces this). `streamlit` is the optional `demo`
  extra, also pulled into the `dev` group so `uv sync` covers the web module in checks.
- The rulebook (© Konami) and the index built from it are never committed or made public.

## How work runs here
- Before any non-trivial change, write the contract in `docs/notes/CURRENT.md`: goal,
  constraints, `done_when` (as commands). Bugs go through `/fix`, except obvious
  one-line fixes. Features start with `/spec`, which only the user can run: ask them to
  run it.
- You are done when every `done_when` line has evidence from a command you ran this
  session. "Should work" is not evidence.
- Keep `CURRENT.md` updated with `tried:` (approach -> EXPECTED vs SAW) and `never:` lines;
  a fresh session reads it instead of the old chat.
- The Stop hook re-runs the check when you try to finish. If it reports STALL, BUDGET or
  that the check could not run, stop changing code and report to the user as it says.

## Pace and reporting
- Test only what you changed while you work. The Stop hook does the full check at the end, so
  don't also run it yourself unless a `done_when` line or a skill needs it. Don't re-run
  passing tests or benchmark unless asked.
- When you report, say what you ran, the result, and what you couldn't check. For the web
  demo, look at a screenshot first.
- Long runs: give a 1-2 sentence plan, then go. Update at each major part, change of plan
  or slow step.
- Demos and visuals: one critique by a fresh subagent, one round of fixes, then stop.
- After writing code, end with a short plain-English overview: what was built, how it
  works, and the key concepts, so the user can learn from it.

## Definition of done
1. The change does what was asked, including edge cases (empty input, errors).
2. Tests added or updated for changed behavior.
3. The Stop hook's check passes. Report its result; if it couldn't run, say so.
4. No unrelated changes in the diff.

## Compaction
When compacting, always keep: the current goal, the list of files modified, the
test command and its latest result, and any failed approaches to avoid.

## Lessons learned
<!-- Added with /add-rule when Claude makes a mistake. One line each. Prune often. -->
- Write helper code to a file with the Write tool; inline Python in bash quotes or heredocs
  mangled `\b` and other backslashes 3 times.
- Helper scripts go in `tools/` with a test, never only in the scratchpad (lost and rewritten in
  every tuning round).
- Judge a retrieval change's effect on follow-ups with `tools.replay_followups` on saved runs,
  never with new live runs (LLM rewrite variance moves the number).
- After changing verdict parsing or any scorer, run `tools.verdict_drift eval/runs` and test the
  scorer on the no-hits and refusal replies (round 2 shipped 5/9 for a real 4/9).
- A retrieval miss on a blind set becomes a dev-set question before the next round. Don't drop a
  fix because the dev set lacks the case (the 0.30 cutoff waited two rounds).
- Before writing a spec, run a read-only probe on the real index or code path showing the change
  can reach its target (common-word-names and round-3 spec 2 failed this).
- When a prompt-wording fix misses its gate, read the failing answers for the cause before trying
  a second wording (polarity and everyday-words each used two wordings, both reverted).
- Never write a URL, vendor limit or result number into docs without checking it this session:
  open the live URL, quote numbers from the run file or spec Result (wrong demo URL, "monthly
  spend limit" and a 41/49 vs 41/40 baseline all shipped).
- Dates in notes and docs are UTC, from `date -u`; say "UTC" when the local date differs.
- Streamlit Cloud: a push to main or a secrets change takes effect only after Reboot app. After a
  live test, revert test settings and reboot (a 2/hour limit stayed live).
- Merging stacked PRs: never `gh pr merge --delete-branch`; retarget the next PR first (it closed
  #6).

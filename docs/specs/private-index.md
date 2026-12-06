# Private index release (web-demo step 6)

## Goal
Put the prebuilt search index somewhere the hosted demo can download it, without ever making it
public. The index holds rulebook text (© Konami). It goes up as a release asset in a new private
repo, `yugioh-rag-data`. A fine-grained, read-only token gives access to it, and a local run
proves that `remote_index.ensure_index` can fetch it, check it and load it before Streamlit Cloud
does (step 8 of `docs/specs/web-demo.md`).

## Decisions (from the interview)
- **Index freshness**: run an incremental `yugioh-rag index` before packaging. It must report
  `added 0 / updated 0 / deleted 0`. The retrieval eval then has to match the baseline.
- **Local proof**: put the token in `.env` (the user does this; Claude never reads `.env`). Then
  run `yugioh-rag web` with `YUGIOH_RAG_DATA_DIR` pointing at an empty temp folder, so the real
  download, checksum and unpack path runs. Ask one question in the browser.
- **No new code**: follow `deploy/streamlit/README.md` with the exact commands below. Fix any gap
  in the guide's text.
- **Token**: a fine-grained token with Contents read-only on `yugioh-rag-data` only, expiring in
  **90 days**. Record the expiry date so rotation isn't forgotten. **Changed 2026-12-06**: no
  expiration instead (see Result).

## Out of scope
- Any change under `src/` or `tests/`. If the local proof finds a bug in `remote_index.py` or
  `web.py`, stop and report it. It gets its own fix.
- Making `yugioh-rag` public, the DeepSeek spend cap, and the Streamlit Cloud deploy (web-demo
  steps 8–9).
- Committing the archive, the SHA-256 or the token anywhere in this repo, or uploading anything
  to `yugioh-rag-data` except the release asset and the README that `--add-readme` creates.
- Automated token rotation and reminders. The user sets their own calendar reminder.
- A full index rebuild, or bundling the embedding model in the archive. Cloud downloads the
  model from Hugging Face as it does today.

## Design
No code changes. The pieces that already exist:
- `src/yugioh_rag/remote_index.py`, `ensure_index(index_dir, url, token, sha256, *, client)`:
  - Skips the download if `index_dir/chroma.sqlite3` exists.
  - Otherwise it streams the URL with `Accept: application/octet-stream` and the token as a
    Bearer header, following redirects (httpx drops the header when the redirect leaves the
    origin).
  - It checks the SHA-256, then unpacks with `filter="data"` in a temp dir next to the index
    and moves `index/` into place.
  - The archive's top-level folder **must** be `index/`.
- `src/yugioh_rag/web.py`:
  - `build_services()` reads settings in this order: real env vars, Streamlit secrets, `.env`.
  - It calls `ensure_index(settings.data_dir / "index", ...)`, then loads the models from
    `settings.data_dir / "models"`.
  - When loading fails, it logs `the demo could not load its search index` and shows "The demo
    couldn't load its search index."
- Settings: `YUGIOH_RAG_INDEX_URL`, `YUGIOH_RAG_INDEX_TOKEN`, `YUGIOH_RAG_INDEX_SHA256`,
  `YUGIOH_RAG_DATA_DIR`.

The files this step creates or changes:
- **Outside the repo** (never committed):
  - `/tmp/yugioh-rag-release/index.tar.gz`. This is Git Bash's `/tmp`, which is
    `%LOCALAPPDATA%\Temp`. The repo root isn't used because `*.tar.gz` is not gitignored.
  - The temp data dirs `/tmp/yugioh-rag-remote` and `/tmp/yugioh-rag-badsha`.
- **GitHub** (`ericrangel776/yugioh-rag-data`, private):
  - The repo, with a README from `--add-readme`. A release needs a commit to tag, so the repo
    can't be empty.
  - Release `index-<YYYY-MM-DD>`, using the upload date, with the asset `index.tar.gz`.
- **`.env`** (the user edits it):
  - `YUGIOH_RAG_INDEX_URL` and `YUGIOH_RAG_INDEX_SHA256`. These aren't secret; Claude prints
    them to paste.
  - `YUGIOH_RAG_INDEX_TOKEN`, the secret, which only the user types.
  - The normal local demo keeps working, because `data/index/chroma.sqlite3` exists and the
    download is skipped.
- **`.claude/launch.json`** (untracked): a new `web-demo-remote` config:
  ```json
  {
    "name": "web-demo-remote",
    "runtimeExecutable": "bash",
    "runtimeArgs": ["-c", "YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-remote uv run yugioh-rag web --port 8518"],
    "port": 8518
  }
  ```
- **`deploy/streamlit/README.md`**: fix the gaps listed in step 7.
- **`docs/specs/web-demo.md`**: step 6 points here and is marked done.
- **This spec**: a `## Result` section that records the following. The asset ID and token are
  **not** recorded.
  - the release tag;
  - the archive size and SHA-256;
  - the commit and chunk count the index was built from;
  - the token's expiry date;
  - the check results.

## Edge cases
- **`index` reports changes** (added, updated or deleted > 0): the chunks changed since the last
  index run. The run brings the index up to date. Rerun the eval. If it still matches the
  baseline, continue and note it in the Result. If not, stop and ask.
- **A server holds the index open**, so `chroma.sqlite3-wal` or `-shm` files exist: stop every
  `web` / `chat` process first. The member list check in step 3 fails if any `-wal` or `-shm`
  file is packed.
- **Archive layout is wrong** (for example `./index/...`, or the files at the top level): `tar tzf`
  must show only `index/...` members, including `index/chroma.sqlite3`. Otherwise
  `ensure_index` rejects the archive. Rebuild it with `-C data index`.
- **`yugioh-rag-data` already exists**: stop and ask. Never reuse or overwrite a repo without the
  user's OK.
- **The release tag already exists** (a second upload on the same day): add a suffix,
  `index-<date>-2`. Never replace an existing asset.
- **Upload fails partway**: `gh release upload index-<date> index.tar.gz --clobber` on the same
  release, then recheck the size. `--clobber` is fine here because this asset was just created.
- **Wrong URL kind**: only the API `url` (`api.github.com/.../releases/assets/<id>`) works with a
  token on a private repo. `browser_download_url` gives 404, so check the printed URL starts
  with `https://api.github.com/`.
- **Asset readable without a token**: the anonymous request in step 4 must get 404. Anything else
  means the repo isn't private. Stop and make it private before going on.
- **Token missing, wrong or expired**: the page shows "couldn't load its search index" and the log
  says HTTP 404 or 401. The token never appears in the log; step 6 checks this.
- **Temp data dir not empty**: `ensure_index` refuses to touch a non-empty dir that has no index.
  Delete `/tmp/yugioh-rag-remote` before the first run, since Claude created it.
- **Checksum mismatch**: the page shows the load error, the log says the SHA-256 does not match,
  and no `index/` is left in the data dir. Step 6 checks this with a deliberately wrong value.
- **Port 8517 in use by the normal demo**: the remote proof uses 8518, so the two can't collide.

## Steps
Work on a branch `docs/private-index` off an up-to-date `main`. Each step ends with its check.

1. **Preflight.**
   - `git switch main && git pull && git switch -c docs/private-index`.
   - `gh auth status` must show `ericrangel776` with the `repo` scope.
   - Stop any running preview server (`preview_list` / `preview_stop`).
   - `ls data/index` must show no `*-wal` or `*-shm` files.
2. **Confirm the index is current.**
   - `uv run yugioh-rag index` must print `added 0 / updated 0 / deleted 0 / unchanged N`.
     Record N, the chunk count.
   - `uv run yugioh-rag eval` must match the baseline: hit rate 1.00, recall 0.98, MRR 0.90,
     evidence 13/13.
   - If either differs, follow the edge case above.
3. **Package.**
   ```bash
   rm -rf /tmp/yugioh-rag-release && mkdir -p /tmp/yugioh-rag-release
   tar czf /tmp/yugioh-rag-release/index.tar.gz -C data index
   tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -v '^index/' | wc -l      # must be 0
   tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -c '^index/chroma.sqlite3$'  # must be 1
   tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -cE '\-(wal|shm)$'          # must be 0
   ls -l /tmp/yugioh-rag-release/index.tar.gz                                     # about 92 MB
   sha256sum /tmp/yugioh-rag-release/index.tar.gz
   ```
4. **Create the private repo and the release. Ask the user first.**
   - Before running anything here, show the user: the repo name, that it is private, the tag, the
     file size and the release notes. Wait for a clear yes in chat. This creates things on the
     user's GitHub account.
   - Then run:
     ```bash
     gh repo view ericrangel776/yugioh-rag-data   # must fail: the repo must not exist yet
     gh repo create yugioh-rag-data --private --add-readme \
       --description "Private demo index (not for redistribution)"
     gh repo view ericrangel776/yugioh-rag-data --json visibility --jq .visibility   # PRIVATE
     gh release create index-<YYYY-MM-DD> /tmp/yugioh-rag-release/index.tar.gz \
       --repo ericrangel776/yugioh-rag-data --title "Search index" \
       --notes "Built from yugioh-rag main at <short sha>, <N> chunks. Not for redistribution."
     gh api repos/ericrangel776/yugioh-rag-data/releases/tags/index-<YYYY-MM-DD> \
       --jq '.assets[0] | .url, .size, .state'      # api.github.com URL, same byte size, uploaded
     curl -s -o /dev/null -w '%{http_code}\n' -H 'Accept: application/octet-stream' -L '<asset url>'
     # must print 404 (no token = no access)
     ```
   - Print the asset URL and SHA-256 for the user to paste into `.env`. Only print what this
     step produced: no token, no `.env` content.
5. **The user creates the token.**
   - Fine-grained token: Only select repositories, `yugioh-rag-data`. Permissions: Contents
     read-only, nothing else. Expiration: 90 days.
   - The user adds three lines to `.env`: `YUGIOH_RAG_INDEX_URL`, `YUGIOH_RAG_INDEX_SHA256` and
     `YUGIOH_RAG_INDEX_TOKEN`.
   - The user tells Claude the expiry date.
   - Claude waits for the user's "done". Claude doesn't read `.env` to check: step 6 is the check.
6. **Local proof, against the real asset.**
   - Add the `web-demo-remote` config to `.claude/launch.json`, then run
     `rm -rf /tmp/yugioh-rag-remote`.
   - `preview_start web-demo-remote`. Expect the following:
     - The server log shows `downloading the search index`, then `search index ready`.
     - The page loads. After "Start asking", the example button "Can Ash Blossom & Joyous Spring
       be activated during the Damage Step?" (`web.EXAMPLES`) gets a streamed answer with
       citation chips.
   - Afterwards, check the temp dir:
     - `/tmp/yugioh-rag-remote/index/chroma.sqlite3` and `/tmp/yugioh-rag-remote/models/` exist.
     - `ls -a /tmp/yugioh-rag-remote` shows no `.index-download-*` leftovers.
   - `preview_logs` with search `github_pat` must return nothing. The token is never logged.
   - Restart the server. The log must **not** show `downloading the search index`, which proves
     the skip path.
   - **Negative check**:
     - Stop the server, then run it once with a wrong checksum into a fresh dir. Real env vars
       beat `.env`, so set the bad value on the command line:
       `YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-badsha YUGIOH_RAG_INDEX_SHA256=000...0 uv run yugioh-rag web --port 8518`.
       Use a temporary launch config or a background Bash run.
     - Expect "The demo couldn't load its search index" on the page, `SHA-256 does not match` in
       the log, and no `/tmp/yugioh-rag-badsha/index/`.
   - Stop the servers, delete both temp data dirs and remove the temporary launch config.
     Keep `web-demo-remote`.
7. **Docs.**
   - `deploy/streamlit/README.md`:
     - §1: build the archive outside the repo (`/tmp/yugioh-rag-release/`; `*.tar.gz` isn't
       gitignored), stop running servers first, and add the three `tar tzf` checks.
     - §2: `gh repo create ... --add-readme` (a release needs a commit), use a dated tag, add the
       anonymous-404 check, and check the URL starts with `https://api.github.com/`.
     - §3: expiration 90 days; rotation means a new token, then updating the Cloud secret and
       `.env`, then **Reboot app**.
     - A new short section, "Check the download locally", with the temp-dir run from step 6.
   - `docs/specs/web-demo.md` step 6: mark it done and link to `docs/specs/private-index.md`.
   - Add a `## Result` section to this spec with the items listed in Design.
8. **Full check, commit and PR.**
   - `uv run ruff check . && uv run mypy && uv run pytest -q` must still be 974 passed, since no
     code changed.
   - `git status` must show only the two docs and this spec (`.claude/launch.json` and
     `docs/notes/` stay untracked).
   - Commit `docs: private index release and local download check (web-demo step 6)`, push, and
     open a PR.

## Verification
End to end, the step is done when all of these hold:
- `uv run yugioh-rag index` printed `added 0 / updated 0 / deleted 0`, and `uv run yugioh-rag
  eval` printed 1.00 / 0.98 / 0.90 with evidence 13/13.
- `gh repo view ericrangel776/yugioh-rag-data --json visibility` printed `PRIVATE`.
- The anonymous `curl` of the asset URL printed `404`.
- The `gh api .../releases/tags/<tag>` size equals `ls -l` of the local archive.
- The `web-demo-remote` run downloaded the index into an empty temp dir and answered a question
  with chips in the browser (screenshot). A restart skipped the download.
- The wrong-SHA run showed the load error and left no index behind.
- `preview_logs` search for `github_pat` returned nothing.
- `uv run ruff check . && uv run mypy && uv run pytest -q` passed with 974 tests.
- `git diff main --stat` lists only `deploy/streamlit/README.md`, `docs/specs/web-demo.md` and
  `docs/specs/private-index.md`.

## Result (2026-12-06)
- **Release**: `ericrangel776/yugioh-rag-data` (visibility `PRIVATE`), tag `index-2026-12-06`,
  asset `index.tar.gz`, state `uploaded`.
- **Archive**: 92,322,931 bytes (the `gh api` size matched `ls -l`). SHA-256
  `6cae6ba965c032f5f6d3495fa7f17debcc055f6c5ac8c97abf3d127baa61a0e1`. Members: `index/` only,
  one `index/chroma.sqlite3`, no `-wal`/`-shm`.
- **Built from**: `main` at `9009fc0`, 25,081 chunks.
- **Token**: fine-grained, Contents read-only on `yugioh-rag-data` only, **no expiration**. The
  first token was made with a 30-day expiry (2027-01-05). Rather than a 90-day one, the decision
  changed to a non-expiring token: an expiry would take the demo down on its next restart, and
  the token can only read a repo that holds nothing but the index, so revocation is the guard.
  GitHub removes tokens unused for a year; each cold start uses it. Rotation:
  `deploy/streamlit/README.md` §3.
- **Checks**:
  - `yugioh-rag index`: `added 0 / updated 0 / deleted 0 / unchanged 25081`.
  - `yugioh-rag eval`: hit rate 1.00, recall 0.98, MRR 0.90, evidence 13/13 (the baseline).
  - Anonymous `curl` of the asset URL: `404`. The URL starts with `https://api.github.com/`.
  - `web-demo-remote` into an empty temp dir: the index downloaded (127,979,520 bytes, the same
    as `data/index/chroma.sqlite3`) in about 9 s, the model downloaded into `models/`, no
    `.index-download-*` leftover. The Ash Blossom example answered with citation chips.
  - Restart: no download. The index file's creation time stayed at the first download; no
    `.index-download-*` folder appeared and the model was not fetched again.
  - Wrong SHA-256 into a fresh dir: the page showed "The demo couldn't load its search index",
    the log said `index archive SHA-256 does not match; refusing to use it`, and the dir stayed
    empty.
  - `preview_logs` search for `github_pat`: nothing, in both the good and the bad run.
- **Deviations**:
  - The preview launcher could not find `bash` on its PATH, so `web-demo-remote` in
    `.claude/launch.json` uses `C:/Program Files/Git/bin/bash.exe`. Git Bash's `/tmp` mapping and
    path conversion of the env var work as planned.
  - The `downloading the search index` / `search index ready` lines never appear in the server
    log. `yugioh-rag web` starts Streamlit in a subprocess, and only the parent CLI process
    calls `logging.basicConfig(level=INFO)`, so the `yugioh_rag` INFO lines are dropped (WARNING
    and up, such as the load error, still print). Streamlit Cloud will behave the same way. The
    download and skip were proven from the temp dir instead. Not fixed here (`src/` is out of
    scope); it needs its own small fix in `web.py`.

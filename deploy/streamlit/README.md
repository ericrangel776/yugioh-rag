# Deploying the web demo to Streamlit Community Cloud

The demo (`src/yugioh_rag/web.py`) runs on Streamlit Community Cloud from this repo. The
search index contains rulebook text (© Konami), so it is **never committed**. It is a release
asset in a separate private repo, downloaded at startup with a read-only token and checked
against a SHA-256. Design and decisions: `docs/specs/web-demo.md`.

Files here:
- `streamlit_app.py` - the Cloud entrypoint (puts `src/` on the path, calls `web.main()`).
- `requirements.txt` - exact pins exported from `uv.lock`. Cloud reads the entrypoint's folder
  before the repo root, so it uses this file and not `uv.lock`. Regenerate it after any
  dependency change (CI fails if it drifts):
  `uv export --extra demo --no-dev --no-emit-project --no-hashes -o deploy/streamlit/requirements.txt`

## 1. Package the index (from the repo root, after `yugioh-rag index`)

Stop every `yugioh-rag web` / `chat` process first: a server holding the index open leaves
`chroma.sqlite3-wal` / `-shm` files that must not be packed. Build the archive **outside the
repo** (`*.tar.gz` is not gitignored, and the archive holds rulebook text). In Git Bash, `/tmp` is
`%LOCALAPPDATA%\Temp`.

```bash
rm -rf /tmp/yugioh-rag-release && mkdir -p /tmp/yugioh-rag-release
tar czf /tmp/yugioh-rag-release/index.tar.gz -C data index                     # top-level folder must be index/
tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -v '^index/' | wc -l          # must be 0
tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -c '^index/chroma.sqlite3$'  # must be 1
tar tzf /tmp/yugioh-rag-release/index.tar.gz | grep -cE '\-(wal|shm)$'          # must be 0
ls -l /tmp/yugioh-rag-release/index.tar.gz                                     # about 92 MB
sha256sum /tmp/yugioh-rag-release/index.tar.gz                                 # -> YUGIOH_RAG_INDEX_SHA256
```

## 2. Upload it to a private repo

`--add-readme` matters: a release needs a commit to tag, so the repo can't be empty. Use the
upload date in the tag (`index-<YYYY-MM-DD>`; add `-2` for a second upload that day). Never
replace an existing asset; `--clobber` is only for retrying an upload that failed partway.

```bash
gh repo view OWNER/yugioh-rag-data      # must fail the first time: never reuse an existing repo
gh repo create yugioh-rag-data --private --add-readme --description "Private demo index (not for redistribution)"
gh repo view OWNER/yugioh-rag-data --json visibility --jq .visibility            # PRIVATE
gh release create index-<YYYY-MM-DD> /tmp/yugioh-rag-release/index.tar.gz --repo OWNER/yugioh-rag-data \
  --title "Search index" --notes "Built from yugioh-rag main at <short sha>, <N> chunks. Not for redistribution."
gh api repos/OWNER/yugioh-rag-data/releases/tags/index-<YYYY-MM-DD> --jq '.assets[0] | .url, .size, .state'
# -> https://api.github.com/repos/OWNER/yugioh-rag-data/releases/assets/<id>  (YUGIOH_RAG_INDEX_URL)
#    the same byte size as `ls -l`, and "uploaded"
curl -s -o /dev/null -w '%{http_code}\n' -H 'Accept: application/octet-stream' -L '<asset url>'
# must print 404: without a token the asset is not readable. Anything else: make the repo private.
```

Use the API `url`, which starts with `https://api.github.com/`, not `browser_download_url`:
only the API URL works with a token for a private repo.

## 3. Create a read-only token

GitHub, Settings, Developer settings, Personal access tokens, **Fine-grained tokens**:
- Repository access: **Only select repositories**, then `yugioh-rag-data`.
- Permissions: **Contents: Read-only**. Nothing else.
- Expiration: **90 days**. Note the date and set yourself a reminder. When the token expires the
  demo can't download the index, which matters after a restart (HTTP 401 in the logs).

To rotate it (before it expires, or if it may have leaked): create a new token the same way, put
it in the app's secrets (`YUGIOH_RAG_INDEX_TOKEN`) and in your local `.env`, then **Reboot app**.
Delete the old token.

## Check the download locally

Before deploying, run the real download, checksum and unpack path on your machine. Put
`YUGIOH_RAG_INDEX_URL`, `YUGIOH_RAG_INDEX_SHA256` and `YUGIOH_RAG_INDEX_TOKEN` in `.env` (your
normal local demo is unaffected: it finds `data/index` and never downloads). Then, in Git Bash,
point the data dir at an empty temp folder:

```bash
rm -rf /tmp/yugioh-rag-remote
YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-remote uv run yugioh-rag web --port 8518
```

Open http://localhost:8518 and ask a question. It must answer with citation chips. The first
visit starts the download, and the server output must show
`INFO yugioh_rag.remote_index: downloading the search index`, then
`INFO yugioh_rag.remote_index: search index ready at ...` (Streamlit Cloud shows the same lines
under Manage app). The token must never appear in it. Afterwards `/tmp/yugioh-rag-remote/` holds
`index/chroma.sqlite3` and `models/`, with no `.index-download-*` folder left. A restart must
not download again: no `downloading the search index` line, and the index file's creation time
stays the same.

To check the failure path, run once with a wrong checksum into another empty folder (real
environment variables win over `.env`):

```bash
YUGIOH_RAG_DATA_DIR=/tmp/yugioh-rag-badsha YUGIOH_RAG_INDEX_SHA256=0000000000000000000000000000000000000000000000000000000000000000 \
  uv run yugioh-rag web --port 8518
```

The page must say "The demo couldn't load its search index", the log must say the SHA-256 does
not match, and `/tmp/yugioh-rag-badsha/` must have no `index/`. Delete both temp folders when done.

## 4. Cap the LLM spend

DeepSeek billing is prepaid, and its docs describe no monthly spend limit or budget setting, so
the cap is the balance itself:
- On platform.deepseek.com, create an API key just for the demo (for example `streamlit-demo`)
  and use it only as the app's `LLM_API_KEY` secret. If it is abused, revoke that key alone.
- Top up a small amount (https://platform.deepseek.com/top_up), for example $5. Don't turn on
  any automatic recharge. At the default daily cap (200 questions of about 3k input and 300
  output tokens) the worst case is roughly $0.25 to $1 a day, depending on the model's price.
- When the balance runs out, DeepSeek returns HTTP 402 and the demo replies with the sources only
  ("The language model is unavailable right now"). Top up to restore answers; no reboot needed.

The app also caps usage itself: `YUGIOH_RAG_DEMO_HOURLY_LIMIT` (default 10 per visitor) and
`YUGIOH_RAG_DEMO_DAILY_LIMIT` (default 200 in total). Both reset when the app restarts, and a
changed value only takes effect after **Reboot app**: saving secrets doesn't restart the app.

A "visitor" is the address in `X-Forwarded-For` at position `-YUGIOH_RAG_TRUSTED_PROXIES`
(default 1: the entry the one proxy in front of the app appended). Entries before it come from
the client and are never trusted. Set it to the number of proxies that append an entry on the
host (`0` ignores the header and uses the connection address); `docs/specs/web-demo.md` step 9
says how to check it. Internal addresses (private, loopback, link-local) never count as a
visitor. On Community Cloud every address the app sees is internal (checked 2026-12-07), so
there a visitor is a browser session; leave the setting at 1.

The "Start asking" button, the 8-second cooldown and the 30-question cap per browser session are
friction only: a scripted browser can click the button and open new sessions. The daily cap and
the small DeepSeek balance are the real cost guards.

## 5. Deploy

On share.streamlit.io, choose **Create app**, then **Deploy a public app from GitHub**:
- Repository: this repo, branch `main`.
- Main file path: `deploy/streamlit/streamlit_app.py`.
- App URL: pick a custom subdomain, for example `yugioh-rules`.
- **Advanced settings**:
  - Python **3.12** or **3.13**. Changing it later means deleting and redeploying.
  - Secrets (TOML; root-level keys are also exported as environment variables):

```toml
LLM_API_KEY = "sk-..."
YUGIOH_RAG_INDEX_URL = "https://api.github.com/repos/OWNER/yugioh-rag-data/releases/assets/ID"
YUGIOH_RAG_INDEX_TOKEN = "github_pat_..."
YUGIOH_RAG_INDEX_SHA256 = "<sha256 from step 1>"
YUGIOH_RAG_DATA_DIR = "/tmp/yugioh-rag"   # writable scratch space for the index and model
```

The first start downloads the index (about 92 MB) and the embedding model (about 65 MB), then
loads the index into memory (about 600 MiB). Expect about a minute.

## Updating the code

After a merge to `main`, the logs show "Updated app!", but the app keeps running the old
`src/yugioh_rag/` code: Streamlit only reloads modules under `deploy/streamlit/`. Choose
**Reboot app** under **Manage app**. A reboot also resets the usage counters.

## Updating the index

Rebuild it, repeat steps 1 and 2 with a new release tag, update `YUGIOH_RAG_INDEX_URL` and
`YUGIOH_RAG_INDEX_SHA256` in the app's secrets, then **Reboot app**.

## Runbook

The live app is <https://yugioh-rules-assistant.streamlit.app/>. Check each step below on the live
app: ask one question and read the logs under **Manage app** (no errors, no secrets).

| When | Then |
|---|---|
| A merge to `main` changes `src/` | **Reboot app** (see Updating the code), then check. |
| A secret is added, changed or removed | **Reboot app**: saving secrets doesn't restart the app. |
| A live test used temporary settings (a low `YUGIOH_RAG_DEMO_HOURLY_LIMIT`, say) | Before you finish: remove them, **Reboot app**, and check the sidebar shows the normal hourly limit. A 2-per-hour test limit once stayed live because the reboot was skipped. |
| The app's name or URL changes in Streamlit | Update the "Try it" link in `README.md` and the Result in `docs/specs/web-demo.md`, then open the new URL. The README once shipped with the wrong one. |
| The index token is a week from expiring | Rotate it (step 3). Its expiry date is under GitHub, Settings, Developer settings, Fine-grained tokens. |
| Answers stop but sources still show | See Troubleshooting ("No answers, only sources"). |

## Troubleshooting

- **"Oh no." / the app restarts in a loop**: probably out of memory, since Community Cloud's
  limits are approximate. Check the logs under **Manage app**. The fallback hosts are listed in
  `docs/specs/web-demo.md`.
- **"The demo couldn't load its search index"**: the logs name the cause, for example HTTP 404
  (wrong URL or token scope), HTTP 401 (expired token) or a SHA-256 mismatch (wrong checksum
  secret). The token is never logged.
- **No answers, only sources**: `LLM_API_KEY` is missing or invalid, the daily cap was reached,
  or the DeepSeek balance ran out (HTTP 402 in the logs; top up). The sidebar shows the questions
  left today.
- **Default Streamlit colors instead of the dark "Chain Resolution" theme (near-black with a red
  accent)**: Cloud didn't read `.streamlit/config.toml` from the repo root. Copy it to
  `deploy/streamlit/.streamlit/config.toml`.

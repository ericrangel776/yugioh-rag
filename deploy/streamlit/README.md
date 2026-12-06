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

```bash
tar czf index.tar.gz -C data index        # top-level folder must be index/
sha256sum index.tar.gz                    # -> YUGIOH_RAG_INDEX_SHA256
```

## 2. Upload it to a private repo

```bash
gh repo create yugioh-rag-data --private --description "Private demo index (not for redistribution)"
gh release create index-2026-12-04 index.tar.gz --repo OWNER/yugioh-rag-data --title "Search index" --notes "Built from main at <commit>."
gh api repos/OWNER/yugioh-rag-data/releases/tags/index-2026-12-04 --jq '.assets[0].url'
# -> https://api.github.com/repos/OWNER/yugioh-rag-data/releases/assets/<id>  (YUGIOH_RAG_INDEX_URL)
```

Use the API `url`, not `browser_download_url`: only the API URL works with a token for a private
repo.

## 3. Create a read-only token

GitHub, Settings, Developer settings, Personal access tokens, **Fine-grained tokens**:
- Repository access: **Only select repositories**, then `yugioh-rag-data`.
- Permissions: **Contents: Read-only**. Nothing else.
- Set an expiration date and note it. When the token expires the demo can't download the index,
  which matters after a restart.

## 4. Cap the LLM spend

In the DeepSeek console, set a monthly spend limit or keep a small prepaid balance. The app also
caps usage itself: `YUGIOH_RAG_DEMO_HOURLY_LIMIT` (default 10 per visitor) and
`YUGIOH_RAG_DEMO_DAILY_LIMIT` (default 200 in total). Both reset when the app restarts.

A "visitor" is the address in `X-Forwarded-For` at position `-YUGIOH_RAG_TRUSTED_PROXIES`
(default 1: the entry the one proxy in front of the app appended). Entries before it come from
the client and are never trusted. Set it to the number of proxies that append an entry on the
host (`0` ignores the header and uses the connection address); `docs/specs/web-demo.md` step 9
says how to check it.

The "Start asking" button, the 8-second cooldown and the 30-question cap per browser session are
friction only: a scripted browser can click the button and open new sessions. The daily cap and
the DeepSeek spend limit are the real cost guards.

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

## Updating the index

Rebuild it, repeat steps 1 and 2 with a new release tag, update `YUGIOH_RAG_INDEX_URL` and
`YUGIOH_RAG_INDEX_SHA256` in the app's secrets, then **Reboot app**.

## Troubleshooting

- **"Oh no." / the app restarts in a loop**: probably out of memory, since Community Cloud's
  limits are approximate. Check the logs under **Manage app**. The fallback hosts are listed in
  `docs/specs/web-demo.md`.
- **"The demo couldn't load its search index"**: the logs name the cause, for example HTTP 404
  (wrong URL or token scope), HTTP 401 (expired token) or a SHA-256 mismatch (wrong checksum
  secret). The token is never logged.
- **No answers, only sources**: `LLM_API_KEY` is missing or invalid, or the daily cap was reached.
  The sidebar shows the questions left today.
- **Default Streamlit colors instead of the dark gold theme**: Cloud didn't read
  `.streamlit/config.toml` from the repo root. Copy it to `deploy/streamlit/.streamlit/config.toml`.

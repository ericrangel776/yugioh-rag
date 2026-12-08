---
name: release
description: Audit the repo, its history, its docs and the live demo, then tag a GitHub release. Use when the user asks to cut, tag or publish a release, or to audit before one.
argument-hint: "<version, e.g. v0.2.0>"
disable-model-invocation: true
---

# Release $ARGUMENTS

The v0.1.0 release shipped with a wrong demo URL, a doc number that didn't match its spec, and
GitHub secret scanning turned off; all were found only by an audit afterwards. Do the audit first.
Steps 1-6 only read. Ask the user before anything in step 7 or 8.

## 1. The code is green
- On `main`, up to date with `origin/main`, `git status` clean (list anything untracked).
- Run the full check from CLAUDE.md plus `uv run ruff format --check .`. Show the output.
- `gh run list --branch main --limit 1`: CI passed on the commit being tagged.

## 2. History holds no secrets or private data
The repo is public, and GitHub keeps every PR's commits (`refs/pull/*`) after a branch is deleted,
so scan a mirror, not just the local clone.
- `git clone --mirror` the repo into the scratchpad.
- `git log -p --all` there: grep added lines for key shapes (`sk-`, `ghp_`, `github_pat_`, `AKIA`,
  private-key headers, `api_key=`/`token=`/`secret=` with a long value). Only placeholders and
  test fakes may match.
- List every file ever added (`git log --all --name-only --diff-filter=A`): no `data/`, PDF,
  `chunks.jsonl`, Chroma index, `.env`, model files. List the 10 largest blobs.
- IP addresses and emails in added lines: only documentation ranges, private examples, and
  addresses the user chose to publish.

## 3. Docs match the code
Delegate to the `researcher` subagent: every CLI command and flag, env var and default, constant,
eval-set size and file path in README.md, CLAUDE.md, `.env.example` and the deploy guide, checked
against the code. Check every result number in the README against the spec Result section or the
run file it came from (`uv run python -m tools.pool_runs ...`). Verify each reported mismatch
yourself before calling it one.

## 4. The live demo is what the docs say
- Open every external URL in README.md and the deploy guide in the browser. The demo URL must
  load the app.
- If `src/` changed since the last reboot, the app needs **Reboot app** (ask the user). Ask one
  question on the live app and check the logs show no errors and no secrets.
- No test settings left in the app's secrets (deploy guide Runbook).

## 5. GitHub settings
- `gh repo view --json visibility`; the data repo (`yugioh-rag-data`) is still private.
- `gh api repos/OWNER/REPO --jq .security_and_analysis`: secret scanning and push protection
  enabled. `gh api repos/OWNER/REPO/vulnerability-alerts` returns 204 (Dependabot alerts on).
- Open secret-scanning and Dependabot alerts: none, or each one explained.

## 6. Branches
List merged and stale branches, local and remote, and other sessions' worktrees. Propose what to
delete; delete only what the user approves, never an unmerged branch they want kept.

## 7. Report and fix
Report findings as: blocking (secrets, private data, a broken demo), wrong (docs that don't match),
and nits. Fix the agreed ones on a branch and PR them (merge before tagging, so the tag holds them).
For each slip that a rule would have prevented, run `/add-rule`.

## 8. Tag and publish (ask first)
Show the user the version, the commit (must equal `origin/main`) and that notes are generated.
On a yes: `gh release create $ARGUMENTS --target <sha> --generate-notes`. Then check the tag points
at that commit, the notes list every merged PR since the last release, and there are no assets
holding private data. Record it in `docs/notes/CURRENT.md` with the UTC date.

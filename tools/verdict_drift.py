"""Re-score saved answers with today's `leading_verdict` and list every verdict that changes.

Usage (repo root): uv run python -m tools.verdict_drift eval/runs

Run it after any change to verdict parsing, so earlier results that the change would re-score
are found (the round-2 "No relevant rules" reply read as "no" was one). Reads `*.json` run
outputs only, and skips any file whose name mentions a sealed lockbox.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from yugioh_rag.evaluation import leading_verdict


def is_sealed(name: str) -> bool:
    return "sealed" in name or "lockbox_3" in name


def drift(data: Mapping[str, Any]) -> list[tuple[str, str | None, str | None, str]]:
    """(id, saved verdict, verdict now, answer start) for each answer whose verdict changes."""
    changed: list[tuple[str, str | None, str | None, str]] = []
    for q in data.get("questions", []):
        text = q.get("answer_text")
        if not text or "verdict" not in q:
            continue
        now = leading_verdict(text)
        if now != q["verdict"]:
            changed.append((q["id"], q["verdict"], now, text[:90]))
    return changed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score saved verdicts.")
    parser.add_argument("runs_dir", type=Path, help="folder of `eval --out` JSON files")
    args = parser.parse_args(argv)

    files = sorted(p for p in args.runs_dir.glob("*.json") if not is_sealed(p.name))
    total = 0
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for qid, before, now, start in drift(data):
            total += 1
            print(f"{path.name} {qid}: {before} -> {now} | {start!r}")
    print(f"{len(files)} files checked, {total} verdicts changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

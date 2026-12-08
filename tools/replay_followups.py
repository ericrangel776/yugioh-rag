"""Replay saved follow-up rewrites through retrieval, with no LLM call.

Usage (repo root): uv run python -m tools.replay_followups eval/runs/followups-1.json [...]

For a retrieval change, this is how follow-ups are judged: the rewrites an earlier
`eval --followups --out` saved go through today's `Retriever.search` and `score_retrieval`, so
LLM rewrite variance can't move the number. Uses the default settings (per-source k, max
distance, name match on) and the local index.
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from yugioh_rag.evaluation import EvalQuestion, load_followups, score_retrieval
from yugioh_rag.retrieval.search import Hit

Search = Callable[[str], Sequence[Hit]]


def replay(
    saved: Sequence[Mapping[str, Any]], targets: Mapping[str, EvalQuestion], search: Search
) -> tuple[int, list[tuple[str, str]]]:
    """(cases whose rewrite finds an expected label, [(id, rewrite) for each miss])."""
    found = 0
    missed: list[tuple[str, str]] = []
    for item in saved:
        rewritten = str(item["rewritten"])
        target = replace(targets[item["id"]], question=rewritten)
        result = score_retrieval(target, search(rewritten), score_evidence=False)
        if result.found:
            found += 1
        else:
            missed.append((str(item["id"]), rewritten))
    return found, missed


def _retriever_search() -> Search:
    from yugioh_rag.config import load_settings
    from yugioh_rag.retrieval.embed import FastEmbedder
    from yugioh_rag.retrieval.search import Retriever

    settings = load_settings()
    retriever = Retriever(
        settings.data_dir / "index",
        FastEmbedder(settings.embed_model, settings.data_dir / "models"),
        max_distance=settings.max_distance,
        name_match=True,
    )
    return retriever.search


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay saved follow-up rewrites.")
    parser.add_argument("runs", nargs="+", type=Path, help="`eval --followups --out` JSON files")
    parser.add_argument("--followups", type=Path, default=Path("eval/followups.jsonl"))
    args = parser.parse_args(argv)

    targets = {case.id: case.target for case in load_followups(args.followups)}
    search = _retriever_search()
    for path in args.runs:
        saved = json.loads(path.read_text(encoding="utf-8"))["cases"]
        found, missed = replay(saved, targets, search)
        for case_id, rewritten in missed:
            print(f"  MISS {case_id}: {rewritten!r}")
        print(f"{path}: rewritten hit {found}/{len(saved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score `eval --out` runs one by one, pooled, and per category.

Usage (repo root): uv run python -m tools.pool_runs eval/runs/A.json eval/runs/B.json [...]

Each run's question file comes from its own `meta.questions_file`. A question's category is the
`[category]` prefix of its `notes`. Works on retrieval-only runs too (answer columns show "-").
Never pass a run of a sealed lockbox before its planned opening step.
"""

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CATEGORY_RE = re.compile(r"^\[([^\]]+)\]")

Question = dict[str, Any]


def category(notes: str) -> str:
    """The `[category]` prefix of a question's notes, or "-" when there is none."""
    match = _CATEGORY_RE.match(notes)
    return match.group(1) if match else "-"


def load_notes(questions_file: Path) -> dict[str, str]:
    notes: dict[str, str] = {}
    for line in questions_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            notes[item["id"]] = item.get("notes", "")
    return notes


def load_run(path: Path, root: Path = Path(".")) -> list[Question]:
    """The run's questions, each with `_notes` and `_category` from its question file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    source = data.get("meta", {}).get("questions_file")
    if not source:
        raise SystemExit(f"{path}: no meta.questions_file (not an `eval --out` question run?)")
    notes = load_notes(root / source)
    questions: list[Question] = data["questions"]
    for q in questions:
        q["_notes"] = notes.get(q["id"], "")
        q["_category"] = category(q["_notes"])
    return questions


def _frac(num: int, den: int) -> str:
    return f"{num}/{den}" if den else "-"


def score(questions: Sequence[Question]) -> dict[str, str]:
    """hit, cites, verdict, invalid and errors for a list of run entries.

    hit and cites count on-topic questions only, as `eval` does.
    """
    on_topic = [q for q in questions if not q.get("off_topic")]
    row = {"hit": _frac(sum(bool(q["found"]) for q in on_topic), len(on_topic))}
    if any("answer_text" in q for q in questions):
        with_verdict = [q for q in questions if q.get("expected_verdict") is not None]
        row["cites"] = _frac(sum(q.get("cites_expected") is True for q in on_topic), len(on_topic))
        row["verdict"] = _frac(
            sum(q.get("verdict_ok") is True for q in with_verdict), len(with_verdict)
        )
        row["invalid"] = str(sum(q.get("no_invalid_citations") is False for q in questions))
        row["errors"] = str(sum(q.get("error") is not None for q in questions))
    else:
        row.update(cites="-", verdict="-", invalid="-", errors="-")
    return row


def by_category(questions: Sequence[Question]) -> dict[str, dict[str, str]]:
    groups: dict[str, list[Question]] = {}
    for q in questions:
        groups.setdefault(q["_category"], []).append(q)
    return {name: score(groups[name]) for name in sorted(groups)}


def format_table(rows: dict[str, dict[str, str]]) -> str:
    columns = ("hit", "cites", "verdict", "invalid", "errors")
    width = max([len(name) for name in rows] + [8])
    lines = [f"{'':<{width}}  " + "  ".join(f"{c:>8}" for c in columns)]
    for name, row in rows.items():
        lines.append(f"{name:<{width}}  " + "  ".join(f"{row[c]:>8}" for c in columns))
    return "\n".join(lines)


def misses(questions: Sequence[Question]) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Retrieval misses, and verdict misses as (id, expected, got)."""
    retrieval = [q["id"] for q in questions if not q["found"] and not q.get("off_topic")]
    verdict = [
        (q["id"], str(q["expected_verdict"]), str(q.get("verdict")))
        for q in questions
        if q.get("expected_verdict") is not None
        and "answer_text" in q
        and q.get("verdict_ok") is not True
    ]
    return retrieval, verdict


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("runs", nargs="+", type=Path, help="`eval --out` JSON files")
    args = parser.parse_args(argv)

    pooled: list[Question] = []
    per_run: dict[str, dict[str, str]] = {}
    for path in args.runs:
        questions = load_run(path)
        per_run[path.name] = score(questions)
        pooled.extend(questions)
    if len(args.runs) > 1:
        per_run["POOLED"] = score(pooled)
    print(format_table(per_run))
    print()
    print(format_table(by_category(pooled)))
    retrieval, verdict = misses(pooled)
    print(f"\nretrieval misses: {retrieval or 'none'}")
    print(f"verdict misses (id, expected, got): {verdict or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluation: a hand-labeled question set, retrieval metrics, and deterministic answer checks.

Named `evaluation` so it does not shadow the `eval` builtin.
"""

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from yugioh_rag.ingestion.models import SOURCES, Chunk, Source

Verdict = Literal["yes", "no"]

_ID_RE = re.compile(r"[a-z0-9-]+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_KEYS = frozenset({"id", "question", "expected", "verdict", "notes"})
_LABEL_KEYS = frozenset({"source", "title"})


@dataclass(frozen=True)
class GoldLabel:
    source: Source
    title: str


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected: tuple[GoldLabel, ...]
    verdict: Verdict | None = None
    notes: str = ""

    @property
    def off_topic(self) -> bool:
        """No expected labels: the right answer is "not covered"."""
        return not self.expected


def normalize_title(title: str) -> str:
    """Lowercase and keep only [a-z0-9]+ runs, joined by single spaces."""
    return " ".join(_WORD_RE.findall(title.lower()))


def _parse_label(raw: object) -> GoldLabel:
    if not isinstance(raw, dict):
        raise ValueError("each expected label must be an object")
    unknown = sorted(set(raw) - _LABEL_KEYS)
    if unknown:
        raise ValueError(f"unknown label key(s): {', '.join(unknown)}")
    source = raw.get("source")
    title = raw.get("title")
    if source is None or title is None:
        raise ValueError("each expected label needs 'source' and 'title'")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; choose one of: {', '.join(SOURCES)}")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("label 'title' must be a non-blank string")
    return GoldLabel(cast(Source, source), title)


def _parse_question(data: object, seen: set[str]) -> EvalQuestion:
    if not isinstance(data, dict):
        raise ValueError("each line must be a JSON object")
    unknown = sorted(set(data) - _KEYS)
    if unknown:
        raise ValueError(f"unknown key(s): {', '.join(unknown)}")
    qid = data.get("id")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("missing or blank 'id'")
    if not _ID_RE.fullmatch(qid):
        raise ValueError(f"id {qid!r} must match [a-z0-9-]+")
    if qid in seen:
        raise ValueError(f"duplicate id {qid!r}")
    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing or blank 'question'")
    if "expected" not in data:
        raise ValueError("missing 'expected' (use [] for an off-topic question)")
    raw_expected = data["expected"]
    if not isinstance(raw_expected, list):
        raise ValueError("'expected' must be a list")
    expected = tuple(_parse_label(item) for item in raw_expected)
    verdict = data.get("verdict")
    if verdict is not None:
        if verdict not in ("yes", "no"):
            raise ValueError(f"verdict must be 'yes' or 'no', got {verdict!r}")
        if not expected:
            raise ValueError("verdict is not allowed on an off-topic question")
    notes = data.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError("'notes' must be a string")
    return EvalQuestion(qid, question, expected, cast(Verdict | None, verdict), notes)


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read a questions JSONL file. Any bad line raises ValueError("path:line: reason")."""
    text = path.read_text(encoding="utf-8-sig")  # FileNotFoundError propagates
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
        try:
            question = _parse_question(data, seen)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
        seen.add(question.id)
        questions.append(question)
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


def validate_labels(questions: Sequence[EvalQuestion], chunks: Sequence[Chunk]) -> list[str]:
    """One error per label whose (source, normalized title) is not in the chunks."""
    # source -> normalized title -> first original title (shown in suggestions)
    titles: dict[str, dict[str, str]] = {}
    for chunk in chunks:
        titles.setdefault(chunk.source, {}).setdefault(normalize_title(chunk.title), chunk.title)
    errors: list[str] = []
    for question in questions:
        for label in question.expected:
            known = titles.get(label.source, {})
            key = normalize_title(label.title)
            if key in known:
                continue
            close = difflib.get_close_matches(key, sorted(known))
            suggestions = ", ".join(f"'{known[c]}'" for c in close)
            hint = f" (did you mean: {suggestions}?)" if close else ""
            errors.append(f"{question.id}: no {label.source} chunk titled '{label.title}'{hint}")
    return errors

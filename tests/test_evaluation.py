import json
from pathlib import Path
from typing import Any

import pytest

from yugioh_rag.evaluation import (
    EvalQuestion,
    GoldLabel,
    load_questions,
    normalize_title,
    validate_labels,
)
from yugioh_rag.ingestion.models import Chunk

TRAP = {
    "id": "trap-set-same-turn",
    "question": "Can I activate a Trap Card the same turn I Set it?",
    "expected": [
        {"source": "rulebook", "title": "Normal Trap Cards"},
        {"source": "rulebook", "title": "Trap Cards"},
    ],
    "verdict": "no",
    "notes": "General rule is no.",
}
PIZZA = {"id": "pizza", "question": "Best pizza topping?", "expected": []}


def write_lines(tmp_path: Path, lines: list[str], *, bom: bool = False) -> Path:
    path = tmp_path / "questions.jsonl"
    text = "\n".join(lines) + "\n"
    path.write_text(("﻿" if bom else "") + text, encoding="utf-8")
    return path


def write_questions(tmp_path: Path, *items: dict[str, Any]) -> Path:
    return write_lines(tmp_path, [json.dumps(item) for item in items])


# --- load_questions ---


def test_load_valid_file(tmp_path: Path) -> None:
    questions = load_questions(write_questions(tmp_path, TRAP, PIZZA))
    assert questions == [
        EvalQuestion(
            "trap-set-same-turn",
            "Can I activate a Trap Card the same turn I Set it?",
            (GoldLabel("rulebook", "Normal Trap Cards"), GoldLabel("rulebook", "Trap Cards")),
            "no",
            "General rule is no.",
        ),
        EvalQuestion("pizza", "Best pizza topping?", ()),
    ]
    assert not questions[0].off_topic
    assert questions[1].off_topic
    assert questions[1].verdict is None
    assert questions[1].notes == ""


def test_load_skips_blank_lines_and_bom(tmp_path: Path) -> None:
    path = write_lines(tmp_path, ["", json.dumps(TRAP), "   ", json.dumps(PIZZA), ""], bom=True)
    assert [q.id for q in load_questions(path)] == ["trap-set-same-turn", "pizza"]


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_questions(tmp_path / "nope.jsonl")


@pytest.mark.parametrize("lines", [[], ["", "  "]])
def test_load_empty_file_raises(tmp_path: Path, lines: list[str]) -> None:
    with pytest.raises(ValueError, match="no questions"):
        load_questions(write_lines(tmp_path, lines))


def _with(**changes: Any) -> dict[str, Any]:
    item = {**TRAP, **changes}
    return {k: v for k, v in item.items() if v is not ...}


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("{not json", "invalid JSON"),
        ("[1, 2]", "must be a JSON object"),
        (json.dumps(_with(id=...)), "missing or blank 'id'"),
        (json.dumps(_with(id="  ")), "missing or blank 'id'"),
        (json.dumps(_with(id="Bad_ID")), "must match"),
        (json.dumps(_with(question=...)), "missing or blank 'question'"),
        (json.dumps(_with(question=" ")), "missing or blank 'question'"),
        (json.dumps(_with(expected=...)), "missing 'expected'"),
        (json.dumps(_with(expected="rulebook")), "'expected' must be a list"),
        (json.dumps(_with(expected=[{"source": "rulebook"}])), "needs 'source' and 'title'"),
        (json.dumps(_with(expected=[{"title": "Trap Cards"}])), "needs 'source' and 'title'"),
        (
            json.dumps(_with(expected=[{"source": "forum", "title": "x"}])),
            "unknown source 'forum'",
        ),
        (json.dumps(_with(verdict="maybe")), "verdict must be 'yes' or 'no'"),
        (json.dumps(_with(expected=[])), "verdict is not allowed on an off-topic"),
        (json.dumps(_with(expcted=[])), "unknown key"),
    ],
)
def test_load_errors_report_path_and_line(tmp_path: Path, line: str, reason: str) -> None:
    path = write_lines(tmp_path, [json.dumps(PIZZA), "", line])
    with pytest.raises(ValueError, match=reason) as info:
        load_questions(path)
    assert str(info.value).startswith(f"{path}:3: ")


def test_load_duplicate_id(tmp_path: Path) -> None:
    path = write_questions(tmp_path, TRAP, PIZZA, {**PIZZA, "question": "Again?"})
    with pytest.raises(ValueError, match=r":3: duplicate id 'pizza'"):
        load_questions(path)


# --- normalize_title ---


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("TURN PLAYER�S PRIORITY", "turn player s priority"),
        ("Turn Player's Priority", "turn player s priority"),
        ('  "A Case for K9"  ', "a case for k9"),
        ("Ash Blossom & Joyous Spring", "ash blossom joyous spring"),
        ("---", ""),
    ],
)
def test_normalize_title(title: str, expected: str) -> None:
    assert normalize_title(title) == expected


# --- validate_labels ---

CHUNKS = [
    Chunk("rb-1", "rulebook", "TURN PLAYER�S PRIORITY", "..."),
    Chunk("rb-2", "rulebook", "Trap Cards", "..."),
    Chunk("rb-3", "rulebook", "Normal Trap Cards", "..."),
    Chunk("ct-1", "card_text", "Pot of Greed", "..."),
]


def test_validate_labels_all_good() -> None:
    questions = [
        EvalQuestion("a", "q", (GoldLabel("rulebook", "Turn Player's Priority"),)),
        EvalQuestion("b", "q", (GoldLabel("rulebook", "trap cards"),)),
        EvalQuestion("c", "q", ()),
    ]
    assert validate_labels(questions, CHUNKS) == []


def test_validate_labels_reports_every_bad_label_with_close_matches() -> None:
    questions = [
        EvalQuestion(
            "a",
            "q",
            (GoldLabel("rulebook", "Trap Crads"), GoldLabel("rulebook", "Trap Cards")),
        ),
        EvalQuestion("b", "q", (GoldLabel("rulebook", "Xyzzy"),)),
        # Right title, wrong source.
        EvalQuestion("c", "q", (GoldLabel("card_rulings", "Pot of Greed"),)),
    ]
    errors = validate_labels(questions, CHUNKS)
    assert errors[0].startswith("a: no rulebook chunk titled 'Trap Crads' (did you mean: ")
    assert "'Trap Cards'" in errors[0]
    assert errors[1:] == [
        "b: no rulebook chunk titled 'Xyzzy'",
        "c: no card_rulings chunk titled 'Pot of Greed'",
    ]

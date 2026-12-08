"""Tests for the eval helper scripts in tools/ (no index, no network)."""

import json
from pathlib import Path

import pytest

from tools import pool_runs, replay_followups, verdict_drift
from yugioh_rag.answer import NO_CONTEXT_ANSWER
from yugioh_rag.evaluation import EvalQuestion, GoldLabel
from yugioh_rag.ingestion.models import Chunk, Source
from yugioh_rag.retrieval.search import Hit


def _write_run(tmp_path: Path, questions: list[dict[str, object]], notes: dict[str, str]) -> Path:
    qfile = tmp_path / "set.jsonl"
    qfile.write_text(
        "\n".join(json.dumps({"id": qid, "notes": n}) for qid, n in notes.items()),
        encoding="utf-8",
    )
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps({"meta": {"questions_file": qfile.as_posix()}, "questions": questions}),
        encoding="utf-8",
    )
    return run


@pytest.mark.parametrize(
    ("notes", "expected"),
    [("[beginner] how to draw", "beginner"), ("[ruling+rule] x", "ruling+rule"), ("plain", "-")],
)
def test_category_is_the_bracketed_notes_prefix(notes: str, expected: str) -> None:
    assert pool_runs.category(notes) == expected


def test_score_retrieval_only_run_shows_dashes_for_answer_columns() -> None:
    row = pool_runs.score([{"id": "a", "found": [1]}, {"id": "b", "found": []}])
    assert row == {"hit": "1/2", "cites": "-", "verdict": "-", "invalid": "-", "errors": "-"}


def test_score_counts_answers_and_leaves_off_topic_out_of_hit() -> None:
    questions = [
        {
            "id": "a",
            "found": [1],
            "answer_text": "Yes.",
            "cites_expected": True,
            "no_invalid_citations": True,
            "expected_verdict": "yes",
            "verdict_ok": True,
            "error": None,
        },
        {
            "id": "b",
            "found": [],
            "answer_text": "No.",
            "cites_expected": False,
            "no_invalid_citations": False,
            "expected_verdict": "yes",
            "verdict_ok": False,
            "error": None,
        },
        {"id": "c", "found": [], "off_topic": True, "answer_text": "Not covered.", "error": "x"},
    ]
    row = pool_runs.score(questions)
    assert row == {"hit": "1/2", "cites": "1/2", "verdict": "1/2", "invalid": "1", "errors": "1"}


def test_score_of_no_questions_is_dash() -> None:
    assert pool_runs.score([])["hit"] == "-"


def test_load_run_reads_categories_from_the_runs_own_question_file(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        [{"id": "q1", "found": [1]}, {"id": "q2", "found": []}],
        {"q1": "[beginner] a", "q2": "[two-card] b"},
    )
    questions = pool_runs.load_run(run, root=Path("/"))
    assert [q["_category"] for q in questions] == ["beginner", "two-card"]
    assert pool_runs.by_category(questions) == {
        "beginner": pool_runs.score(questions[:1]),
        "two-card": pool_runs.score(questions[1:]),
    }


def test_load_run_without_questions_file_exits_with_a_message(tmp_path: Path) -> None:
    run = tmp_path / "followups.json"
    run.write_text(json.dumps({"meta": {}, "cases": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no meta.questions_file"):
        pool_runs.load_run(run)


def test_misses_lists_retrieval_and_verdict_misses_but_not_off_topic() -> None:
    questions = [
        {"id": "hit", "found": [1], "answer_text": "Yes", "expected_verdict": "yes",
         "verdict_ok": True, "verdict": "yes"},
        {"id": "miss", "found": [], "answer_text": "No", "expected_verdict": "yes",
         "verdict_ok": False, "verdict": "no"},
        {"id": "off", "found": [], "off_topic": True},
    ]  # fmt: skip
    assert pool_runs.misses(questions) == (["miss"], [("miss", "yes", "no")])


def test_main_prints_pooled_and_category_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _write_run(tmp_path, [{"id": "q1", "found": [1]}], {"q1": "[beginner] a"})
    assert pool_runs.main([str(run), str(run)]) == 0
    out = capsys.readouterr().out
    assert "POOLED" in out
    assert "beginner" in out
    assert "retrieval misses: none" in out


def _hit(source: Source, title: str) -> Hit:
    return Hit(Chunk(f"{source}-{title}", source, title, "..."), 0.01, 1, None)


def test_replay_scores_each_saved_rewrite_with_the_given_search() -> None:
    targets = {
        "ok": EvalQuestion("ok", "does it?", (GoldLabel("card_rulings", "Ash Blossom"),)),
        "bad": EvalQuestion("bad", "and that?", (GoldLabel("rulebook", "Chains"),)),
    }
    saved = [
        {"id": "ok", "rewritten": "Can Ash Blossom negate it?"},
        {"id": "bad", "rewritten": "What about it?"},
    ]
    searched: list[str] = []

    def search(query: str) -> list[Hit]:
        searched.append(query)
        return [_hit("card_rulings", "Ash Blossom")]

    found, missed = replay_followups.replay(saved, targets, search)
    assert found == 1
    assert missed == [("bad", "What about it?")]
    assert searched == ["Can Ash Blossom negate it?", "What about it?"]


def test_drift_lists_only_changed_verdicts() -> None:
    data = {
        "questions": [
            {"id": "same", "answer_text": "Yes, it can.", "verdict": "yes"},
            {"id": "changed", "answer_text": NO_CONTEXT_ANSWER, "verdict": "no"},
            {"id": "no-answer", "found": []},
        ]
    }
    changed = verdict_drift.drift(data)
    assert [(qid, before, now) for qid, before, now, _ in changed] == [("changed", "no", None)]


@pytest.mark.parametrize(
    ("name", "sealed"),
    [("lockbox_3_sealed.json", True), ("r3-lockbox_3.json", True), ("r3-hard.json", False)],
)
def test_sealed_runs_are_skipped(name: str, sealed: bool) -> None:
    assert verdict_drift.is_sealed(name) is sealed


def test_verdict_drift_main_skips_sealed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"questions": [{"id": "x", "answer_text": NO_CONTEXT_ANSWER, "verdict": "no"}]}
    (tmp_path / "run.json").write_text(json.dumps(answer), encoding="utf-8")
    (tmp_path / "lockbox_3_sealed.json").write_text(json.dumps(answer), encoding="utf-8")
    assert verdict_drift.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "1 files checked, 1 verdicts changed" in out
    assert "lockbox_3_sealed" not in out

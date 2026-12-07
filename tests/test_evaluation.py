import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from yugioh_rag.answer import NO_CONTEXT_ANSWER, Answer, Answerer
from yugioh_rag.conversation import REWRITE_PROMPT, Conversation
from yugioh_rag.evaluation import (
    EvalQuestion,
    EvalReport,
    FollowupCase,
    FollowupResult,
    GoldLabel,
    RetrievalResult,
    check_answer,
    followup_metrics,
    followup_report_to_json,
    format_followup_report,
    format_report,
    leading_verdict,
    load_followups,
    load_questions,
    normalize_evidence,
    normalize_title,
    rank_losses,
    report_to_json,
    run_eval,
    run_followup_eval,
    says_not_covered,
    score_retrieval,
    validate_evidence,
    validate_labels,
)
from yugioh_rag.ingestion.models import SOURCES, Chunk, Source
from yugioh_rag.llm import Completion, LLMAuthError, LLMError, Message
from yugioh_rag.retrieval.search import Hit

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


EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def test_committed_question_sets_load_without_shared_ids() -> None:
    names = (
        "questions.jsonl",
        "hard.jsonl",
        "lockbox.jsonl",
        "lockbox-2.jsonl",
        "lockbox-3.jsonl",
    )
    ids = [{q.id for q in load_questions(EVAL_DIR / name)} for name in names]
    for i, first in enumerate(ids):
        for second in ids[i + 1 :]:
            assert not first & second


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


# --- retrieval scoring ---


def hit(source: Source, title: str, score: float = 0.01) -> Hit:
    return Hit(Chunk(f"{source}-{title}", source, title, "..."), score, 1, None)


class FakeSearcher:
    """Returns canned hits per question text, filtered by `sources` like the Retriever."""

    def __init__(self, hits: dict[str, list[Hit]]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[Source] | None = None
    ) -> list[Hit]:
        self.calls.append({"query": query, "per_source": per_source, "sources": sources})
        return [h for h in self.hits[query] if sources is None or h.chunk.source in sources]


def q(qid: str, *labels: tuple[Source, str]) -> EvalQuestion:
    return EvalQuestion(qid, qid + "?", tuple(GoldLabel(s, t) for s, t in labels))


def test_score_retrieval_marks_relevance_rank_and_recall() -> None:
    question = q("a", ("rulebook", "Trap Cards"), ("card_rulings", "Ash Blossom"))
    hits = [
        hit("card_text", "Pot of Greed"),
        hit("rulebook", "TRAP CARDS"),
        hit("rulebook", "Trap Cards"),  # second chunk of the same section
    ]
    result = score_retrieval(question, hits)
    assert result.hits == [
        ("card_text", "Pot of Greed", False),
        ("rulebook", "TRAP CARDS", True),
        ("rulebook", "Trap Cards", True),
    ]
    assert result.found == [GoldLabel("rulebook", "Trap Cards")]
    assert result.missing == [GoldLabel("card_rulings", "Ash Blossom")]
    assert result.first_relevant_rank == 2
    assert result.label_recall == 0.5


def test_score_retrieval_same_title_other_source_is_not_relevant() -> None:
    result = score_retrieval(q("a", ("card_text", "Raigeki")), [hit("card_rulings", "Raigeki")])
    assert result.hits == [("card_rulings", "Raigeki", False)]
    assert result.first_relevant_rank is None
    assert result.label_recall == 0.0


def test_score_retrieval_off_topic_has_no_recall() -> None:
    result = score_retrieval(q("pizza"), [hit("rulebook", "Trap Cards")])
    assert result.off_topic
    assert result.label_recall is None
    assert result.hits == [("rulebook", "Trap Cards", False)]


QUESTIONS = [
    # rank 2, recall 1/2
    q("a", ("rulebook", "Trap Cards"), ("card_text", "Raigeki")),
    # rank 1, recall 1
    q("b", ("card_rulings", "Ash Blossom")),
    # no relevant hit
    q("c", ("rulebook", "Damage Step")),
    # off-topic
    q("d"),
]
SEARCH = FakeSearcher(
    {
        "a?": [hit("card_text", "Pot of Greed"), hit("rulebook", "Trap Cards")],
        "b?": [hit("card_rulings", "Ash Blossom"), hit("rulebook", "Chain")],
        "c?": [hit("rulebook", "Chain")],
        "d?": [
            hit("rulebook", "Chain"),
            hit("card_text", "Pot of Greed"),
            hit("card_rulings", "X"),
        ],
    }
)


def test_run_eval_overall_metrics() -> None:
    report = run_eval(QUESTIONS, SEARCH, per_source=2)
    assert report.per_source == 2
    assert report.sources == ["rulebook", "card_text", "card_rulings"]
    assert report.skipped == []
    assert report.answers == []
    m = report.metrics()
    assert m["questions"] == 4
    assert m["on_topic"] == 3
    assert m["off_topic"] == 1
    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert m["mrr"] == pytest.approx((1 / 2 + 1 + 0) / 3)
    # 8 hits, 2 relevant
    assert m["noise"] == pytest.approx(6 / 8)
    assert m["offtopic_hits"] == 3.0
    assert "cites_expected" not in m  # answer metrics omitted without answers


def test_run_eval_passes_options_to_searcher() -> None:
    searcher = FakeSearcher(SEARCH.hits)
    run_eval(QUESTIONS[:1], searcher, per_source=7, sources=["rulebook"])
    assert searcher.calls == [{"query": "a?", "per_source": 7, "sources": ["rulebook"]}]


def test_source_metrics_rank_within_source() -> None:
    sm = run_eval(QUESTIONS, SEARCH).source_metrics()
    # rulebook: a (rank 1 among rulebook hits) and c (miss)
    assert sm["rulebook"] == {
        "questions": 2,
        "hit_rate": 0.5,
        "recall": 0.5,
        "mrr": 0.5,
        "noise": pytest.approx(3 / 4),
    }
    # card_text: only a, Raigeki missing; 2 card_text hits, none relevant
    assert sm["card_text"] == {
        "questions": 1,
        "hit_rate": 0.0,
        "recall": 0.0,
        "mrr": 0.0,
        "noise": 1.0,
    }
    # card_rulings: b at rank 1; 2 hits, 1 relevant
    assert sm["card_rulings"] == {
        "questions": 1,
        "hit_rate": 1.0,
        "recall": 1.0,
        "mrr": 1.0,
        "noise": 0.5,
    }


def test_run_eval_source_filter_drops_labels_and_skips() -> None:
    report = run_eval(QUESTIONS, SEARCH, sources=["rulebook"])
    assert report.sources == ["rulebook"]
    assert report.skipped == ["b"]
    assert [r.question_id for r in report.retrieval] == ["a", "c", "d"]
    a = report.retrieval[0]
    assert a.found == [GoldLabel("rulebook", "Trap Cards")]
    assert a.missing == []  # the card_text label was dropped
    assert a.first_relevant_rank == 1
    assert list(report.source_metrics()) == ["rulebook"]
    # The off-topic question is still scored, on rulebook hits only.
    assert report.metrics()["offtopic_hits"] == 1.0


def test_empty_denominators_are_none() -> None:
    searcher = FakeSearcher({"d?": []})
    m = run_eval([q("d")], searcher).metrics()
    assert m["hit_rate"] is None
    assert m["recall"] is None
    assert m["mrr"] is None
    assert m["noise"] is None
    assert m["offtopic_hits"] == 0.0
    m2 = run_eval(QUESTIONS[2:3], FakeSearcher(SEARCH.hits)).metrics()
    assert m2["offtopic_hits"] is None


# --- answer checks ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes, but only if a card or effect allows it [1].", "yes"),
        ("yes.", "yes"),
        ("**No.** You must wait a turn [1].", "no"),
        ("  > ## _No_, not normally.", "no"),
        ('"No," the rulebook says.', "no"),
        ("“Yes” [2]", "yes"),
        ("You cannot activate it the turn it is Set.", "no"),
        ("You can't, unless a card allows it.", "no"),
        ("It cannot be activated yet.", "no"),
        ("You can activate it in the Battle Phase.", None),
        ("You.", None),
        ("Cannot. It must stay Set until your next turn.", "no"),
        ("Can't: a Trap must be Set first.", "no"),
        ("Can’t do that.", "no"),
        ("Not unless a card says so.", "no"),
        ("Nobody knows.", None),
        ("Yesterday's ruling...", None),
        ("It depends on the card.", None),
        ("", None),
        ("***", None),
        ("[1] Yes, it can be chained.", "yes"),
        ("[1][2] No.", "no"),
        ("[1, 3]: No, it cannot.", "no"),
        ("**Answer:** No, you must wait [1].", "no"),
        ("Answer: Yes.", "yes"),
        ("It's not possible [1].", "no"),
        ("It’s not possible.", "no"),
        ("It does not destroy the monster [2].", "no"),
        ("It doesn't.", "no"),
        ("It isn't treated as a cost.", "no"),
        ("They do not.", "no"),
        ("I don't think so.", "no"),
        ("It is a Chain Link [1].", None),
        ("It's a Quick Effect.", None),
        ("Is it a cost?", None),
        ("[1] It depends.", None),
        ("I don't know.", None),
        ("I do not know whether it can be chained.", None),
        (NO_CONTEXT_ANSWER, None),
        # "The sources don't say" is not a "no": the badge and verdict_ok must not read it so.
        ("I cannot find this in the sources.", None),
        ("I can't find a ruling on that [1].", None),
        ("I do not see that in the provided sources.", None),
        ("It is not covered by the provided sources.", None),
        ("It isn't mentioned in the rules.", None),
        ("It cannot be found in the sources.", None),
        ("It doesn't say whether it can be chained.", None),
        ("Not mentioned in the sources.", None),
        ("It cannot be destroyed by battle [1].", "no"),
        ("No, it is not covered by the effect [1].", "no"),
    ],
)
def test_leading_verdict(text: str, expected: str | None) -> None:
    assert leading_verdict(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        NO_CONTEXT_ANSWER,
        "The sources do not cover pizza toppings.",
        "The rules and rulings found DON'T COVER this.",
        "This is not covered by the provided sources.",
        "There are no relevant rules here.",
        "That is not mentioned in the sources.",
        "It is not found in the rules.",
        "The source does not cover it.",
    ],
)
def test_says_not_covered(text: str) -> None:
    assert says_not_covered(text)


@pytest.mark.parametrize("text", ["Pepperoni is the best [1].", "Chess is not a card game.", "No."])
def test_says_not_covered_false(text: str) -> None:
    assert not says_not_covered(text)


TRAP_HITS = [hit("card_text", "Pot of Greed"), hit("rulebook", "Trap Cards")]


def answer(text: str, hits: list[Hit], cited: list[int], invalid: list[int] = []) -> Answer:  # noqa: B006
    return Answer("q?", text, hits, cited, invalid, Completion(text, "deepseek-flash", 1, 1))


def test_check_answer_cites_expected_and_verdict() -> None:
    question = EvalQuestion("t", "q?", (GoldLabel("rulebook", "Trap Cards"),), "no")
    check = check_answer(question, answer("No, wait a turn [2].", TRAP_HITS, [2]))
    assert check.cites_expected is True
    assert check.no_invalid_citations is True
    assert check.says_not_covered is None
    assert check.verdict == "no"
    assert check.verdict_ok is True
    assert check.error is None
    assert check.model == "deepseek-flash"
    assert check.answer_text == "No, wait a turn [2]."


def test_check_answer_cites_only_irrelevant_source_and_wrong_verdict() -> None:
    question = EvalQuestion("t", "q?", (GoldLabel("rulebook", "Trap Cards"),), "no")
    check = check_answer(question, answer("Yes, but only if [1] [9].", TRAP_HITS, [1], [9]))
    assert check.cites_expected is False
    assert check.no_invalid_citations is False
    assert check.verdict == "yes"
    assert check.verdict_ok is False


def test_check_answer_without_verdict_label() -> None:
    question = EvalQuestion("t", "q?", (GoldLabel("rulebook", "Trap Cards"),))
    check = check_answer(question, answer("Yes [2].", TRAP_HITS, [2]))
    assert check.verdict == "yes"
    assert check.verdict_ok is None


def test_check_answer_off_topic() -> None:
    question = EvalQuestion("pizza", "q?", ())
    check = check_answer(question, answer("The sources do not cover that.", TRAP_HITS, []))
    assert check.cites_expected is None
    assert check.says_not_covered is True


def test_check_answer_no_context_answer_has_no_model() -> None:
    question = EvalQuestion("pizza", "q?", ())
    check = check_answer(question, Answer("q?", NO_CONTEXT_ANSWER, [], [], [], None))
    assert check.says_not_covered is True
    assert check.model is None


def test_check_answer_no_context_answer_misses_verdict() -> None:
    question = EvalQuestion("t", "q?", (GoldLabel("rulebook", "Trap Cards"),), "no")
    check = check_answer(question, Answer("q?", NO_CONTEXT_ANSWER, [], [], [], None))
    assert check.verdict is None
    assert check.verdict_ok is False


class FakeProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, replies: dict[str, str | Exception]) -> None:
        self.replies = replies
        self.calls = 0

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls += 1
        question = messages[-1].content.rsplit("Question: ", 1)[1]
        reply = self.replies[question]
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, "fake-reported", 10, 5)


def test_run_eval_with_answerer_checks_answers_and_continues_after_error() -> None:
    provider = FakeProvider(
        {
            "a?": "Yes [2].",  # cites Trap Cards
            "b?": LLMError("timeout"),
            "c?": "No [1] [7].",  # cites Chain (irrelevant) plus an invalid citation
            "d?": "The sources do not cover that.",
        }
    )
    questions = [
        EvalQuestion("a", "a?", QUESTIONS[0].expected, "yes"),
        QUESTIONS[1],
        EvalQuestion("c", "c?", QUESTIONS[2].expected, "yes"),
        QUESTIONS[3],
    ]
    answerer = Answerer(SEARCH, provider, per_source=2)
    report = run_eval(questions, SEARCH, per_source=2, answerer=answerer)
    assert provider.calls == 4
    assert [a.question_id for a in report.answers] == ["a", "b", "c", "d"]
    failed = report.answers[1]
    assert failed.error == "timeout"
    assert failed.model is None
    assert failed.cites_expected is None
    assert failed.verdict_ok is None
    m = report.metrics()
    assert m["cites_expected"] == 0.5  # a yes, c no; b errored
    assert m["invalid_citations"] == pytest.approx(1 / 3)  # c out of a, c, d
    assert m["not_covered"] == 1.0
    assert m["verdict_ok"] == 0.5  # a ok, c wrong
    assert m["answer_errors"] == 1


def test_run_eval_answer_metrics_none_when_no_qualifying_answers() -> None:
    provider = FakeProvider({"d?": LLMError("boom")})
    report = run_eval([QUESTIONS[3]], SEARCH, answerer=Answerer(SEARCH, provider))
    m = report.metrics()
    assert m["cites_expected"] is None
    assert m["invalid_citations"] is None
    assert m["not_covered"] is None
    assert m["verdict_ok"] is None
    assert m["answer_errors"] == 1


def test_run_eval_auth_error_propagates() -> None:
    provider = FakeProvider({"a?": LLMAuthError("401"), "b?": "Yes [1]."})
    with pytest.raises(LLMAuthError):
        run_eval(QUESTIONS[:2], SEARCH, answerer=Answerer(SEARCH, provider))
    assert provider.calls == 1


def test_run_eval_does_not_answer_skipped_questions() -> None:
    provider = FakeProvider({"a?": "Yes [1].", "c?": "No.", "d?": "Not covered."})
    answerer = Answerer(SEARCH, provider, sources=["rulebook"])
    report = run_eval(QUESTIONS, SEARCH, sources=["rulebook"], answerer=answerer)
    assert report.skipped == ["b"]
    assert [a.question_id for a in report.answers] == ["a", "c", "d"]


# --- report output ---


def answered_report() -> EvalReport:
    provider = FakeProvider(
        {
            "a?": "Yes, but only if a card or effect lets you — see [2].",
            "b?": LLMError("timeout"),
            "c?": "No [1] [7].",
            "d?": "Pepperoni [1].",
        }
    )
    questions = [
        EvalQuestion("a", "a?", QUESTIONS[0].expected, "no"),
        QUESTIONS[1],
        QUESTIONS[2],
        QUESTIONS[3],
    ]
    return run_eval(questions, SEARCH, per_source=2, answerer=Answerer(SEARCH, provider))


def test_format_report_header_shows_default_k_of_searched_sources() -> None:
    report = run_eval(QUESTIONS, SEARCH, sources=["rulebook", "card_rulings"])
    assert report.per_source is None
    assert (
        format_report(report)
        .splitlines()[0]
        .endswith("k=rulebook 5, card_rulings 4, sources: rulebook, card_rulings")
    )


def test_format_report_retrieval_only() -> None:
    searcher = FakeSearcher({**SEARCH.hits, "c?": [hit("rulebook", "PLAYER�S TURN")]})
    text = format_report(run_eval(QUESTIONS, searcher, per_source=2))
    assert text.isascii()
    lines = text.splitlines()
    assert lines[0] == (
        "Eval: 4 questions (3 on-topic, 1 off-topic), k=2 per source, "
        "sources: rulebook, card_text, card_rulings"
    )
    assert lines[2] == (
        "overall        hit_rate 0.67  recall 0.50  mrr 0.50  noise 0.75  offtopic_hits 3.0"
    )
    assert lines[3] == "rulebook       hit_rate 0.50  recall 0.50  mrr 0.50  noise 0.75"
    assert lines[4] == "card_text      hit_rate 0.00  recall 0.00  mrr 0.00  noise 1.00"
    assert "answers" not in text
    assert "Misses (no relevant hit):" in lines
    assert "  c expected [rulebook] Damage Step; got rulebook: PLAYER?S TURN" in lines
    assert "Answer check failures:" not in text
    assert "Skipped" not in text


def test_format_report_none_prints_dash_and_lists_skipped() -> None:
    report = run_eval(QUESTIONS, SEARCH, sources=["card_text"])
    lines = format_report(report).splitlines()
    # a's only card_text label is missed; no off-topic... d is off-topic and kept.
    assert "card_text      hit_rate 0.00  recall 0.00  mrr 0.00  noise 1.00" in lines
    assert lines[-1] == "Skipped (no labels in the selected sources): b, c"
    empty = run_eval([q("d")], FakeSearcher({"d?": []}))
    assert format_report(empty).splitlines()[2] == (
        "overall        hit_rate -  recall -  mrr -  noise -  offtopic_hits 0.0"
    )


def test_format_report_got_truncates_per_source() -> None:
    hits = [hit("rulebook", f"T{i}") for i in range(5)] + [hit("card_text", "Pot of Greed")]
    report = run_eval([q("c", ("rulebook", "Damage Step"))], FakeSearcher({"c?": hits}))
    expected = (
        "  c expected [rulebook] Damage Step; got rulebook: T0, T1, T2, ...; card_text: "
        "Pot of Greed"
    )
    assert expected in format_report(report).splitlines()
    nothing = run_eval([q("c", ("rulebook", "Damage Step"))], FakeSearcher({"c?": []}))
    assert format_report(nothing).splitlines()[-1].endswith("got nothing")


def test_format_report_with_answers() -> None:
    text = format_report(answered_report())
    assert text.isascii()
    lines = text.splitlines()
    assert (
        "answers        cites_expected 0.50  invalid_citations 0.33  not_covered 0.00  "
        "verdict_ok 0.00  errors 1"
    ) in lines
    start = lines.index("Answer check failures:")
    assert lines[start + 1 :] == [
        '  a verdict expected no, got yes: "Yes, but only if a card or effect lets you ? see [2]."',
        "  b error: timeout",
        '  c cites no expected source: "No [1] [7]."',
        '  c cites a source number that does not exist: "No [1] [7]."',
        '  d off-topic but did not say not covered: "Pepperoni [1]."',
    ]


def test_format_report_long_answer_is_truncated() -> None:
    provider = FakeProvider({"d?": "word " * 40})
    report = run_eval([q("d")], SEARCH, answerer=Answerer(SEARCH, provider))
    line = format_report(report).splitlines()[-1]
    assert line.endswith('word word..."')
    assert len(line) < 120


def test_format_report_verbose_lists_every_question() -> None:
    lines = format_report(answered_report(), verbose=True).splitlines()
    start = lines.index("Questions:")
    assert lines[start + 1 : start + 4] == [
        "  a  recall 0.50  rank 2",
        "    [ ] card_text: Pot of Greed",
        "    [x] rulebook: Trap Cards",
    ]
    assert "  d  off-topic" in lines
    assert "    answer: timeout" in lines
    assert "Questions:" not in format_report(answered_report())


def test_report_to_json_round_trips() -> None:
    report = answered_report()
    meta = {"questions_file": "eval/questions.jsonl", "llm_models_reported": ["fake-reported"]}
    data = report_to_json(report, meta)
    assert json.loads(json.dumps(data, ensure_ascii=True)) == data
    assert data["meta"] == meta
    assert data["metrics"] == report.metrics()
    assert set(data["source_metrics"]) == {"rulebook", "card_text", "card_rulings"}  # type: ignore[arg-type]
    assert data["skipped"] == []
    questions = data["questions"]
    assert isinstance(questions, list)
    a = questions[0]
    assert a["id"] == "a"
    assert a["first_relevant_rank"] == 2
    assert a["label_recall"] == 0.5
    assert a["found"] == [{"source": "rulebook", "title": "Trap Cards"}]
    assert a["missing"] == [{"source": "card_text", "title": "Raigeki"}]
    assert a["hits"] == [
        {
            "source": "card_text",
            "title": "Pot of Greed",
            "relevant": False,
            "distance": None,
            "name_match": False,
        },
        {
            "source": "rulebook",
            "title": "Trap Cards",
            "relevant": True,
            "distance": None,
            "name_match": False,
        },
    ]
    assert a["verdict"] == "yes"
    assert a["expected_verdict"] == "no"
    assert a["verdict_ok"] is False
    assert a["model"] == "fake-reported"
    assert "question_id" not in a
    assert questions[1]["error"] == "timeout"
    # Non-ASCII answer text is escaped in the JSON, not replaced.
    dumped = json.dumps(data, ensure_ascii=True)
    assert dumped.isascii()
    assert "—" in json.loads(dumped)["questions"][0]["answer_text"]


def test_report_to_json_without_answers_has_no_answer_fields() -> None:
    data = report_to_json(run_eval(QUESTIONS, SEARCH), {})
    entry = data["questions"][0]  # type: ignore[index]
    assert "answer_text" not in entry
    assert "cites_expected" not in data["metrics"]  # type: ignore[operator]


# --- hit distances ---


def _dist_hit(title: str, distance: float | None) -> Hit:
    return Hit(Chunk(f"rb-{title}", "rulebook", title, "..."), 0.01, 1, None, distance)


def test_score_retrieval_records_distances_in_hit_order() -> None:
    hits = [_dist_hit("B", 0.25), _dist_hit("A", 0.123456), _dist_hit("C", None)]
    result = score_retrieval(q("a", ("rulebook", "A")), hits)
    assert result.distances == [0.25, 0.123456, None]
    assert [title for _, title, _ in result.hits] == ["B", "A", "C"]


def test_report_to_json_rounds_distances_and_writes_null_for_none() -> None:
    hits = [_dist_hit("A", 0.123456), _dist_hit("B", None)]
    report = run_eval([q("a", ("rulebook", "A"))], FakeSearcher({"a?": hits}))
    entry = report_to_json(report, {})["questions"][0]  # type: ignore[index]
    assert [h["distance"] for h in entry["hits"]] == [0.1235, None]


def test_report_to_json_without_recorded_distances_writes_null() -> None:
    result = RetrievalResult("a", [("rulebook", "A", True)], [GoldLabel("rulebook", "A")], [], 1)
    report = EvalReport(per_source=4, sources=["rulebook"], retrieval=[result])
    entry = report_to_json(report, {})["questions"][0]  # type: ignore[index]
    assert entry["hits"] == [
        {
            "source": "rulebook",
            "title": "A",
            "relevant": True,
            "distance": None,
            "name_match": False,
        }
    ]


def test_validate_labels_ignores_sources_not_searched() -> None:
    questions = [
        EvalQuestion(
            "a", "q", (GoldLabel("rulebook", "Trap Cards"), GoldLabel("card_rulings", "Typo"))
        ),
    ]
    assert validate_labels(questions, CHUNKS, sources=["rulebook"]) == []
    assert validate_labels(questions, CHUNKS, sources=["card_rulings"]) == [
        "a: no card_rulings chunk titled 'Typo'"
    ]


def test_score_retrieval_records_name_matches_in_hit_order() -> None:
    named = Hit(Chunk("ct-a", "card_text", "A", "..."), 0.0, None, None, 0.5, name_match=True)
    result = score_retrieval(q("a", ("card_text", "A")), [named, _dist_hit("B", 0.1)])
    assert result.name_matches == [True, False]


def test_report_to_json_records_name_match_per_hit() -> None:
    named = Hit(Chunk("ct-a", "card_text", "A", "..."), 0.0, None, None, 0.5, name_match=True)
    report = run_eval(
        [q("a", ("card_text", "A"))], FakeSearcher({"a?": [named, _dist_hit("B", 0.1)]})
    )
    entry = report_to_json(report, {})["questions"][0]  # type: ignore[index]
    assert [h["name_match"] for h in entry["hits"]] == [True, False]


# --- evidence snippets ---


def text_hit(source: Source, title: str, text: str) -> Hit:
    return Hit(Chunk(f"{source}-{title}-{len(text)}", source, title, text), 0.01, 1, None)


def eq(
    qid: str, *evidence: str, label: tuple[Source, str] = ("card_rulings", "Ghost Belle")
) -> EvalQuestion:
    return EvalQuestion(qid, qid + "?", (GoldLabel(*label),), evidence=tuple(evidence))


def test_load_evidence_list(tmp_path: Path) -> None:
    item = {**TRAP, "evidence": ["You cannot activate a Trap", "the same turn"]}
    (question,) = load_questions(write_questions(tmp_path, item))
    assert question.evidence == ("You cannot activate a Trap", "the same turn")


def test_load_without_evidence_is_empty(tmp_path: Path) -> None:
    (question,) = load_questions(write_questions(tmp_path, TRAP))
    assert question.evidence == ()


@pytest.mark.parametrize("bad", [[], "a sentence", ["ok", ""], ["ok", "   "], ["ok", 3], None])
def test_load_rejects_bad_evidence(tmp_path: Path, bad: object) -> None:
    path = write_questions(tmp_path, {**TRAP, "evidence": bad})
    with pytest.raises(ValueError, match=r"questions\.jsonl:1: 'evidence' must be a non-empty"):
        load_questions(path)


def test_load_rejects_evidence_on_off_topic_question(tmp_path: Path) -> None:
    path = write_questions(tmp_path, {**PIZZA, "evidence": ["pepperoni"]})
    with pytest.raises(ValueError, match="evidence is not allowed on an off-topic question"):
        load_questions(path)


def test_normalize_evidence_ignores_case_punctuation_and_curly_quotes() -> None:
    chunk = 'Q: Can "Ghost Belle & Haunted Mansion" be used? It can’t, during the Damage Step.'
    assert normalize_evidence("ghost belle haunted mansion") in normalize_evidence(chunk)
    assert normalize_evidence("It can't, during the DAMAGE step") in normalize_evidence(chunk)


def test_normalize_evidence_matches_whole_words_only() -> None:
    assert normalize_evidence("not") not in normalize_evidence("It cannot be activated.")
    assert normalize_evidence("be activated") in normalize_evidence("It cannot be activated.")


def test_score_retrieval_finds_evidence_in_any_source() -> None:
    question = eq("a", "can be activated even during the Damage Step")
    hits = [
        hit("card_rulings", "Ghost Belle"),
        text_hit("rulebook", "Damage Step", "It can be activated even during the Damage Step."),
    ]
    result = score_retrieval(question, hits)
    assert result.evidence_found == ["can be activated even during the Damage Step"]
    assert result.evidence_missing == []
    assert result.evidence_ok is True


def test_score_retrieval_one_missing_snippet_fails_the_question() -> None:
    question = eq("a", "cannot be Normal Set", "face-down Special Summon")
    hits = [text_hit("card_rulings", "Ghost Belle", "It cannot be Normal Set.")]
    result = score_retrieval(question, hits)
    assert result.evidence_found == ["cannot be Normal Set"]
    assert result.evidence_missing == ["face-down Special Summon"]
    assert result.evidence_ok is False


def test_score_retrieval_without_evidence_is_none() -> None:
    result = score_retrieval(eq("a"), [text_hit("card_rulings", "Ghost Belle", "anything")])
    assert (result.evidence_found, result.evidence_missing) == ([], [])
    assert result.evidence_ok is None
    assert not result.evidence_unscored


def test_score_retrieval_can_skip_evidence() -> None:
    question = eq("a", "anything")
    result = score_retrieval(
        question, [text_hit("card_rulings", "Ghost Belle", "anything")], score_evidence=False
    )
    assert (result.evidence_found, result.evidence_missing) == ([], [])
    assert result.evidence_unscored
    assert result.evidence_ok is None


EVIDENCE_SEARCH = FakeSearcher(
    {
        "found?": [
            text_hit("card_rulings", "Ghost Belle", "It can be activated in the Damage Step.")
        ],
        "missed?": [text_hit("card_rulings", "Ghost Belle", "Q&A about Dracotail Horn.")],
        "plain?": [hit("rulebook", "Trap Cards")],
    }
)
EVIDENCE_QUESTIONS = [
    eq("found", "activated in the Damage Step"),
    eq("missed", "activated in the Damage Step"),
    q("plain", ("rulebook", "Trap Cards")),
]


def test_run_eval_evidence_metrics() -> None:
    m = run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH).metrics()
    assert m["evidence_questions"] == 2
    assert m["evidence"] == 0.5


def test_run_eval_without_evidence_questions() -> None:
    m = run_eval(QUESTIONS, SEARCH).metrics()
    assert m["evidence_questions"] == 0
    assert m["evidence"] is None


def test_run_eval_source_filter_leaves_evidence_unscored() -> None:
    report = run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH, sources=["card_rulings", "rulebook"])
    found = report.retrieval[0]
    assert found.evidence_unscored and found.evidence_ok is None
    m = report.metrics()
    assert m["evidence_questions"] == 2
    assert m["evidence"] is None


def test_run_eval_scoped_question_keeps_notes_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yugioh_rag.evaluation as evaluation

    seen: list[EvalQuestion] = []
    original = evaluation.score_retrieval

    def spy(
        question: EvalQuestion, hits: Sequence[Hit], *, score_evidence: bool = True
    ) -> RetrievalResult:
        seen.append(question)
        return original(question, hits, score_evidence=score_evidence)

    monkeypatch.setattr(evaluation, "score_retrieval", spy)
    question = EvalQuestion(
        "found",
        "found?",
        (GoldLabel("card_rulings", "Ghost Belle"),),
        "yes",
        "a note",
        ("activated in the Damage Step",),
    )
    run_eval([question], EVIDENCE_SEARCH)
    assert seen[0].notes == "a note"
    assert seen[0].evidence == ("activated in the Damage Step",)


def test_format_report_evidence_line() -> None:
    text = format_report(run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH))
    assert "evidence       1/2 found" in text.splitlines()


def test_format_report_evidence_na_with_source_filter() -> None:
    report = run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH, sources=["card_rulings", "rulebook"])
    assert "evidence       n/a (--source)" in format_report(report).splitlines()


def test_format_report_no_evidence_line_without_evidence() -> None:
    assert "evidence" not in format_report(run_eval(QUESTIONS, SEARCH))


def test_format_report_verbose_lists_missing_evidence() -> None:
    text = format_report(run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH), verbose=True)
    assert "    evidence missing: 'activated in the Damage Step'" in text.splitlines()
    assert text.count("evidence missing") == 1


def test_report_to_json_includes_evidence() -> None:
    data = report_to_json(run_eval(EVIDENCE_QUESTIONS, EVIDENCE_SEARCH), {})
    metrics = data["metrics"]
    assert metrics["evidence"] == 0.5  # type: ignore[index]
    assert metrics["evidence_questions"] == 2  # type: ignore[index]
    found, missed, plain = data["questions"]  # type: ignore[misc]
    assert found["evidence_found"] == ["activated in the Damage Step"]
    assert missed["evidence_missing"] == ["activated in the Damage Step"]
    assert plain["evidence_found"] == [] and plain["evidence_missing"] == []


def test_validate_evidence_reports_snippets_in_no_chunk() -> None:
    chunks = [Chunk("c1", "card_rulings", "Ghost Belle", "It can be activated in the Damage Step.")]
    questions = [
        eq("ok", "activated in the damage step"),
        eq("typo", "activated in the Damge Step"),
    ]
    assert validate_evidence(questions, chunks) == [
        "typo: evidence not in any chunk: 'activated in the Damge Step'"
    ]


# --- follow-up eval ---


ASH_FU = {
    "id": "fu-ash",
    "kind": "pronoun",
    "history": ["What does Ash do?"],
    "question": "Can it be chained?",
    "expected": [{"source": "card_rulings", "title": "Ash Blossom"}],
    "notes": "",
}
SOLEMN_FU = {
    "id": "fu-solemn",
    "kind": "switch",
    "history": ["What does Ash do?", "Can it be chained?"],
    "question": "What does Solemn cost?",
    "expected": [{"source": "card_text", "title": "Solemn"}],
}


def write_followups(tmp_path: Path, *items: dict[str, Any]) -> Path:
    path = tmp_path / "followups.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def test_load_followups_valid_file(tmp_path: Path) -> None:
    cases = load_followups(write_followups(tmp_path, ASH_FU, SOLEMN_FU))
    assert cases == [
        FollowupCase(
            "fu-ash",
            "pronoun",
            ("What does Ash do?",),
            EvalQuestion(
                "fu-ash", "Can it be chained?", (GoldLabel("card_rulings", "Ash Blossom"),)
            ),
        ),
        FollowupCase(
            "fu-solemn",
            "switch",
            ("What does Ash do?", "Can it be chained?"),
            EvalQuestion(
                "fu-solemn", "What does Solemn cost?", (GoldLabel("card_text", "Solemn"),)
            ),
        ),
    ]


def _fu(**changes: Any) -> dict[str, Any]:
    item = {**ASH_FU, **changes}
    return {k: v for k, v in item.items() if v is not None}


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (_fu(extra=1), "unknown key(s): extra"),
        (_fu(id="Bad Id"), "must match [a-z0-9-]+"),
        (_fu(kind="pun"), "kind must be one of: pronoun, ellipsis, switch, standalone"),
        (_fu(kind=None), "kind must be one of"),
        (_fu(history=[]), "'history' must be a list of 1-3 non-blank questions"),
        (_fu(history=None), "'history' must be a list of 1-3 non-blank questions"),
        (_fu(history=["a", "b", "c", "d"]), "'history' must be a list of 1-3"),
        (_fu(history=["a", " "]), "'history' must be a list of 1-3"),
        (_fu(history="a"), "'history' must be a list of 1-3"),
        (_fu(question=" "), "missing or blank 'question'"),
        (_fu(expected=[]), "'expected' must be a non-empty list"),
        (_fu(expected=None), "'expected' must be a non-empty list"),
        (_fu(expected=[{"source": "x", "title": "t"}]), "unknown source 'x'"),
        (_fu(notes=3), "'notes' must be a string"),
    ],
)
def test_load_followups_errors_report_path_and_line(
    tmp_path: Path, item: dict[str, Any], reason: str
) -> None:
    path = write_followups(tmp_path, SOLEMN_FU, item)
    with pytest.raises(ValueError) as info:
        load_followups(path)
    assert str(info.value).startswith(f"{path}:2: ")
    assert reason in str(info.value)


def test_load_followups_duplicate_id(tmp_path: Path) -> None:
    path = write_followups(tmp_path, ASH_FU, ASH_FU)
    with pytest.raises(ValueError, match=r":2: duplicate id 'fu-ash'"):
        load_followups(path)


def test_load_followups_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "followups.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":1: invalid JSON"):
        load_followups(path)


def test_load_followups_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "followups.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no follow-up conversations"):
        load_followups(path)


class ConvProvider:
    """Rewrite calls return `rewrites[last question]` (default: unchanged); answer calls
    return `answers[question]` (default "Answer [1].")."""

    name = "fake"
    model = "fake-model"

    def __init__(
        self,
        rewrites: dict[str, str | Exception] | None = None,
        answers: dict[str, str | Exception] | None = None,
    ) -> None:
        self.rewrites = rewrites or {}
        self.answers = answers or {}
        self.log: list[tuple[str, str]] = []  # ("rewrite" | "answer", question)
        self.rewrite_inputs: list[str] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        content = messages[-1].content
        if messages[0].content == REWRITE_PROMPT:
            question = content.rsplit("Last question: ", 1)[1]
            self.log.append(("rewrite", question))
            self.rewrite_inputs.append(content)
            reply = self.rewrites.get(question, question)
        else:
            question = content.rsplit("Question: ", 1)[1]
            self.log.append(("answer", question))
            reply = self.answers.get(question, "Answer [1].")
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, "fake-model", 1, 1)


ASH_HIT = hit("card_rulings", "Ash Blossom")
SOLEMN_HIT = hit("card_text", "Solemn")
OTHER_HIT = hit("rulebook", "Chain Links")
FU_SEARCH = {
    "What does Ash do?": [ASH_HIT],
    "Can it be chained?": [OTHER_HIT],
    "Can Ash Blossom be chained?": [ASH_HIT],
    "What does Solemn cost?": [OTHER_HIT, SOLEMN_HIT],
    "What does Solemn Judgment cost?": [OTHER_HIT],
}


def run_fu(
    tmp_path: Path,
    provider: ConvProvider,
    items: Sequence[dict[str, Any]] = (ASH_FU, SOLEMN_FU),
    **kwargs: Any,
) -> tuple[list[FollowupResult], FakeSearcher, list[int]]:
    cases = load_followups(write_followups(tmp_path, *items))
    searcher = FakeSearcher(FU_SEARCH)
    made = [0]

    def make_conversation() -> Conversation:
        made[0] += 1
        return Conversation(Answerer(searcher, provider), provider)

    return run_followup_eval(cases, searcher, make_conversation, **kwargs), searcher, made


def test_run_followup_eval_answers_history_then_searches_raw_and_rewrite(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": "Can Ash Blossom be chained?"})
    results, searcher, made = run_fu(tmp_path, provider, [ASH_FU])
    assert made == [1]
    assert provider.log == [("answer", "What does Ash do?"), ("rewrite", "Can it be chained?")]
    assert [c["query"] for c in searcher.calls] == [
        "What does Ash do?",
        "Can it be chained?",
        "Can Ash Blossom be chained?",
    ]
    (result,) = results
    assert result.case_id == "fu-ash"
    assert result.kind == "pronoun"
    assert result.question == "Can it be chained?"
    assert result.rewritten == "Can Ash Blossom be chained?"
    assert result.fallback is False
    assert result.error is None
    assert result.raw.first_relevant_rank is None
    assert result.rewrite.first_relevant_rank == 1


def test_run_followup_eval_uses_a_fresh_conversation_per_case(tmp_path: Path) -> None:
    provider = ConvProvider()
    results, _, made = run_fu(tmp_path, provider)
    assert made == [2]
    # The second case's rewrite sees its own two history turns, not the first case's.
    second = provider.rewrite_inputs[-1]
    assert second.count("Q: ") == 2
    assert [r.rewritten for r in results] == ["Can it be chained?", "What does Solemn cost?"]


def test_run_followup_eval_passes_k_and_sources(tmp_path: Path) -> None:
    provider = ConvProvider()
    _, searcher, _ = run_fu(
        tmp_path, provider, [ASH_FU], per_source=2, sources=["card_rulings", "rulebook"]
    )
    # The last two searches are the raw and rewritten follow-up (history goes via the Answerer).
    assert [c["per_source"] for c in searcher.calls[-2:]] == [2, 2]
    assert [c["sources"] for c in searcher.calls[-2:]] == [["card_rulings", "rulebook"]] * 2


def test_run_followup_eval_skips_cases_without_labels_in_sources(tmp_path: Path) -> None:
    provider = ConvProvider()
    results, searcher, made = run_fu(tmp_path, provider, sources=["card_rulings"])
    assert [r.case_id for r in results] == ["fu-ash"]
    assert made == [1]


def test_run_followup_eval_records_rewrite_error_and_continues(tmp_path: Path) -> None:
    provider = ConvProvider({"What does Solemn cost?": LLMError("timeout")})
    results, _, _ = run_fu(tmp_path, provider)
    ok, failed = results
    assert failed.error == "timeout"
    assert failed.rewritten == "What does Solemn cost?"
    assert failed.raw.hits  # the raw follow-up is still searched
    assert failed.rewrite.hits == []
    assert failed.rewrite.first_relevant_rank is None
    assert ok.error is None


def test_run_followup_eval_records_history_answer_error(tmp_path: Path) -> None:
    provider = ConvProvider(answers={"What does Ash do?": LLMError("rate limited")})
    results, _, _ = run_fu(tmp_path, provider, [ASH_FU])
    assert results[0].error == "rate limited"
    assert ("rewrite", "Can it be chained?") not in provider.log


def test_run_followup_eval_auth_error_propagates(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": LLMAuthError("401")})
    with pytest.raises(LLMAuthError):
        run_fu(tmp_path, provider)


def test_run_followup_eval_records_fallback(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": "   "})
    results, _, _ = run_fu(tmp_path, provider, [ASH_FU])
    assert results[0].fallback is True
    assert results[0].rewritten == "Can it be chained?"
    assert results[0].error is None


def _ranked(rank: int | None) -> RetrievalResult:
    """One expected label, found at `rank` (None: not found)."""
    label = GoldLabel("card_text", "X")
    hits: list[tuple[Source, str, bool]] = [("rulebook", "Other", False)] * ((rank or 1) - 1)
    if rank is None:
        return RetrievalResult("x", hits, [], [label], None)
    return RetrievalResult("x", [*hits, ("card_text", "X", True)], [label], [], rank)


def _fu_result(kind: str, raw_rank: int | None, rewrite_rank: int | None) -> FollowupResult:
    return FollowupResult(
        "fu-" + kind, kind, "q", "q", False, _ranked(raw_rank), _ranked(rewrite_rank)
    )


@pytest.mark.parametrize(
    ("kind", "raw_rank", "rewrite_rank", "lost"),
    [
        ("switch", 1, 2, True),
        ("standalone", 1, None, True),
        ("standalone", 2, 1, False),
        ("switch", 1, 1, False),
        ("switch", None, None, False),
        ("pronoun", 1, None, False),  # only switch/standalone cases count
        ("ellipsis", 1, 3, False),
    ],
)
def test_rank_losses(kind: str, raw_rank: int | None, rewrite_rank: int | None, lost: bool) -> None:
    result = _fu_result(kind, raw_rank, rewrite_rank)
    assert rank_losses([result]) == (["fu-" + kind] if lost else [])


def test_rank_losses_leaves_out_failed_cases() -> None:
    result = replace(_fu_result("switch", 1, None), error="timeout")
    assert rank_losses([result]) == []


def test_rank_losses_counts_a_label_dropping_out() -> None:
    label_a, label_b = GoldLabel("card_text", "A"), GoldLabel("card_rulings", "B")
    raw = RetrievalResult(
        "x", [("card_text", "A", True), ("card_rulings", "B", True)], [label_a, label_b], [], 1
    )
    rewrite = RetrievalResult("x", [("card_text", "A", True)], [label_a], [label_b], 1)
    result = FollowupResult("fu-s", "standalone", "q", "q", False, raw, rewrite)
    assert rank_losses([result]) == ["fu-s"]


def test_followup_metrics_raw_and_rewrite(tmp_path: Path) -> None:
    provider = ConvProvider(
        {"Can it be chained?": "Can Ash Blossom be chained?"},
    )
    results, _, _ = run_fu(tmp_path, provider)
    metrics = followup_metrics(results)
    assert metrics["raw"]["hit_rate"] == 0.5
    assert metrics["raw"]["mrr"] == 0.25
    assert metrics["rewrite"]["hit_rate"] == 1.0
    assert metrics["rewrite"]["mrr"] == 0.75


def test_format_followup_report(tmp_path: Path) -> None:
    provider = ConvProvider(
        {
            "Can it be chained?": "Can Ash Blossom be chained?",
            "What does Solemn cost?": "What does Solemn Judgment cost?",
        }
    )
    results, _, _ = run_fu(tmp_path, provider)
    text = format_followup_report(results, per_source=None, sources=["card_text", "card_rulings"])
    assert text.isascii()
    lines = text.splitlines()
    assert lines[:4] == [
        "Follow-ups: 2 conversations (pronoun 1, ellipsis 0, switch 1, standalone 0), "
        "k=card_text 4, card_rulings 4, sources: card_text, card_rulings",
        "            hit_rate 0.50  recall 0.50  mrr 0.25      (raw follow-up)",
        "            hit_rate 0.50  recall 0.50  mrr 0.50      (rewritten)",
        "standalone/switch rank losses: 1    rewrite fallbacks: 0    failed: 0",
    ]
    assert "Rank losses: fu-solemn" in lines
    assert "Cases:" not in text


def test_format_followup_report_lists_fallbacks_failures_and_skipped(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": "", "What does Solemn cost?": LLMError("boom")})
    results, _, _ = run_fu(tmp_path, provider)
    text = format_followup_report(results, per_source=2, sources=list(SOURCES), skipped=["fu-x"])
    lines = text.splitlines()
    assert lines[0].endswith("k=2 per source, sources: rulebook, card_text, card_rulings")
    assert lines[3] == "standalone/switch rank losses: 0    rewrite fallbacks: 1    failed: 1"
    assert "Rewrite fallbacks: fu-ash" in lines
    assert "Failed: fu-solemn: boom" in lines
    assert "Skipped (no labels in the selected sources): fu-x" in lines


def test_format_followup_report_verbose_lists_each_case(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": "Can Ash Blossom be chained?"})
    results, _, _ = run_fu(tmp_path, provider)
    lines = format_followup_report(
        results, per_source=None, sources=list(SOURCES), verbose=True
    ).splitlines()
    i = lines.index("Cases:")
    assert lines[i + 1 : i + 7] == [
        "  fu-ash  pronoun  raw rank -  rewritten rank 1",
        "    raw:       Can it be chained?",
        "    rewritten: Can Ash Blossom be chained?",
        "  fu-solemn  switch  raw rank 2  rewritten rank 2",
        "    raw:       What does Solemn cost?",
        "    rewritten: What does Solemn cost?",
    ]


def test_followup_report_to_json(tmp_path: Path) -> None:
    provider = ConvProvider({"Can it be chained?": "Can Ash Blossom be chained?"})
    results, _, _ = run_fu(tmp_path, provider)
    data = followup_report_to_json(results, {"history_turns": 3})
    assert data["meta"] == {"history_turns": 3}
    metrics = data["metrics"]
    assert isinstance(metrics, dict)
    assert set(metrics) == {"raw", "rewrite"}
    assert data["rank_losses"] == []
    assert data["fallbacks"] == 0
    assert data["failed"] == 0
    cases = data["cases"]
    assert isinstance(cases, list)
    first = cases[0]
    assert first["id"] == "fu-ash"
    assert first["kind"] == "pronoun"
    assert first["question"] == "Can it be chained?"
    assert first["rewritten"] == "Can Ash Blossom be chained?"
    assert first["fallback"] is False
    assert first["error"] is None
    assert first["raw"]["first_relevant_rank"] is None
    assert first["rewrite"]["first_relevant_rank"] == 1
    assert first["rewrite"]["hits"] == [
        {"source": "card_rulings", "title": "Ash Blossom", "relevant": True}
    ]
    json.dumps(data)  # serializable

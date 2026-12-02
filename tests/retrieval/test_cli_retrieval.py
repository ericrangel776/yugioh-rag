import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.retrieval.conftest import FakeEmbedder
from yugioh_rag import cli
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.retrieval.embed import EmbedderError
from yugioh_rag.retrieval.index import IndexNotFoundError
from yugioh_rag.retrieval.search import Hit, IndexMismatchError, IndexReadError

RULEBOOK = Chunk(
    "rb-1",
    "rulebook",
    "Chain Links",
    "Each effect   forms\na Chain Link. " * 30,
    {"page": "34", "printed_page": "66"},
)
CARD = Chunk(
    "ct-1", "card_text", "Pot of Greed", "Draw 2 cards.", {"url": "https://example.test/pot"}
)
HITS = [Hit(RULEBOOK, 0.0325, 2, 1), Hit(CARD, 0.0164, 1, None)]


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("YUGIOH_RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("YUGIOH_RAG_EMBED_MODEL", raising=False)
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", "0.3")  # independent of a local .env
    return tmp_path / "data"


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    made: dict[str, Any] = {}

    def factory(model_name: str, cache_dir: Path) -> FakeEmbedder:
        made["model_name"] = model_name
        made["cache_dir"] = cache_dir
        return FakeEmbedder(model_name)

    monkeypatch.setattr(cli, "FastEmbedder", factory)
    return made


class FakeRetriever:
    calls: list[dict[str, Any]] = []
    hits: list[Hit] = HITS
    error: Exception | None = None
    search_error: Exception | None = None
    max_distances: list[float | None] = []
    name_matches: list[bool] = []

    def __init__(
        self,
        index_dir: Path,
        embedder: FakeEmbedder,
        *,
        max_distance: float | None = None,
        name_match: bool = False,
    ) -> None:
        if FakeRetriever.error is not None:
            raise FakeRetriever.error
        FakeRetriever.max_distances.append(max_distance)
        FakeRetriever.name_matches.append(name_match)
        self.index_dir = index_dir

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[str] | None = None
    ) -> list[Hit]:
        FakeRetriever.calls.append({"query": query, "per_source": per_source, "sources": sources})
        if FakeRetriever.search_error is not None:
            raise FakeRetriever.search_error
        return FakeRetriever.hits


@pytest.fixture
def fake_retriever(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: dict[str, Any]
) -> type[FakeRetriever]:
    FakeRetriever.calls = []
    FakeRetriever.hits = HITS
    FakeRetriever.error = None
    FakeRetriever.max_distances = []
    FakeRetriever.name_matches = []
    FakeRetriever.search_error = None
    monkeypatch.setattr(cli, "Retriever", FakeRetriever)
    return FakeRetriever


def write_chunks(data_dir: Path, chunks: list[Chunk]) -> Path:
    path = data_dir / "processed" / "chunks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.to_json() + "\n" for c in chunks), encoding="utf-8")
    return path


# --- index ---


def test_index_builds_and_reports(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(data_dir, [RULEBOOK, CARD])
    assert cli.main(["index"]) == 0
    out = capsys.readouterr().out
    assert "added 2 / updated 0 / deleted 0 / unchanged 0" in out
    assert "rebuilt: no" in out
    assert "model: BAAI/bge-small-en-v1.5" in out
    assert str(data_dir / "index") in out
    assert fake_embedder["cache_dir"] == data_dir / "models"


def test_index_rebuild_flag_reports_rebuilt(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(data_dir, [RULEBOOK, CARD])
    assert cli.main(["index"]) == 0
    capsys.readouterr()
    assert cli.main(["index", "--rebuild"]) == 0
    out = capsys.readouterr().out
    assert "added 2 / updated 0 / deleted 0 / unchanged 0" in out
    assert "rebuilt: yes" in out


def test_index_uses_chunks_option_and_model_setting(
    data_dir: Path,
    fake_embedder: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_EMBED_MODEL", "other/model")
    custom = tmp_path / "custom.jsonl"
    custom.write_text(CARD.to_json() + "\n", encoding="utf-8")
    assert cli.main(["index", "--chunks", str(custom)]) == 0
    assert "added 1 /" in capsys.readouterr().out
    assert fake_embedder["model_name"] == "other/model"


def test_index_missing_chunks_suggests_ingest(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["index"]) == 1
    assert "yugioh-rag ingest" in capsys.readouterr().err


def test_index_empty_chunks_exits_1(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(data_dir, [])
    assert cli.main(["index"]) == 1
    assert "No chunks to index" in capsys.readouterr().err
    assert not (data_dir / "index").exists()


def test_index_malformed_chunks_exits_1(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_chunks(data_dir, [CARD])
    path.write_text(path.read_text(encoding="utf-8") + "{oops\n", encoding="utf-8")
    assert cli.main(["index"]) == 1
    err = capsys.readouterr().err
    assert "line 2" in err
    assert "yugioh-rag ingest" in err
    assert not (data_dir / "index").exists()


def test_index_reserved_key_exits_1(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(data_dir, [Chunk("x", "rulebook", "T", "t", {"title": "clash"})])
    assert cli.main(["index"]) == 1
    assert "reserved" in capsys.readouterr().err


def test_index_embedder_failure_exits_1(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Broken(FakeEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
            raise EmbedderError("could not load embedding model 'm': offline")

    monkeypatch.setattr(cli, "FastEmbedder", lambda name, cache: Broken(name))
    write_chunks(data_dir, [CARD])
    assert cli.main(["index"]) == 1
    assert "offline" in capsys.readouterr().err


# --- search ---


def test_search_output_format(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "chain links"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "1. [rulebook] Chain Links (page 34, printed 66)  rrf 0.0325  vec #2  bm25 #1  dist -"
    )
    snippet = lines[1]
    assert snippet.startswith("   Each effect forms a Chain Link.")
    assert snippet.endswith("…")
    assert len(snippet) <= 3 + 240 + 1
    assert lines[2] == "2. [card_text] Pot of Greed  rrf 0.0164  vec #1  bm25 -  dist -"
    assert lines[3] == "   Draw 2 cards."
    assert lines[4] == "   https://example.test/pot"
    assert fake_retriever.calls == [{"query": "chain links", "per_source": None, "sources": None}]


def test_search_full_prints_whole_text(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "chain", "--full"]) == 0
    out = capsys.readouterr().out
    assert "…" not in out
    assert out.count("a Chain Link.") == 30


def test_search_k_and_sources(data_dir: Path, fake_retriever: type[FakeRetriever]) -> None:
    argv = ["search", "q", "--k", "2", "--source", "rulebook", "--source", "card_rulings"]
    assert cli.main(argv) == 0
    assert fake_retriever.calls[-1] == {
        "query": "q",
        "per_source": 2,
        "sources": ["rulebook", "card_rulings"],
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["search", "   "],
        ["search", ""],
        ["search", "q", "--k", "0"],
        ["search", "q", "--source", "blog"],
    ],
)
def test_search_bad_arguments_exit_2(
    data_dir: Path, fake_retriever: type[FakeRetriever], argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2


def test_search_survives_stdout_that_cannot_encode_the_text(
    data_dir: Path, fake_retriever: type[FakeRetriever], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows pipes default to cp1252; PDF text can hold private-use glyphs like U+F06E.
    glyph = Chunk("rb-2", "rulebook", "Battle Phase", " Damage Step…")
    fake_retriever.hits = [Hit(glyph, 0.03, 1, 1)]
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    assert cli.main(["search", "damage", "--full"]) == 0
    stdout.flush()
    assert b"Damage Step" in raw.getvalue()


def test_search_no_results(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_retriever.hits = []
    assert cli.main(["search", "zzz"]) == 0
    assert capsys.readouterr().out.strip() == "No results."


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (IndexNotFoundError("no index"), "yugioh-rag index"),
        (IndexMismatchError("index built with 'a'; run `yugioh-rag index`"), "built with 'a'"),
        (EmbedderError("could not load embedding model 'm'"), "could not load"),
        (ValueError("indexed chunk 'x' has unknown source 'faq'"), "yugioh-rag index --rebuild"),
    ],
)
def test_search_errors_exit_1(
    data_dir: Path,
    fake_retriever: type[FakeRetriever],
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    fake_retriever.error = error
    assert cli.main(["search", "q"]) == 1
    assert message in capsys.readouterr().err


def test_search_without_index_end_to_end(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["search", "q"]) == 1
    assert "run `yugioh-rag index`" in capsys.readouterr().err


def make_index_with_mtime(data_dir: Path, mtime: float) -> None:
    index_dir = data_dir / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "chroma.sqlite3").write_text("", encoding="utf-8")
    os.utime(index_dir / "chroma.sqlite3", (mtime, mtime))
    os.utime(index_dir, (mtime, mtime))


def test_search_warns_when_chunks_newer_than_index(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = write_chunks(data_dir, [CARD])
    make_index_with_mtime(data_dir, chunks.stat().st_mtime - 100)
    assert cli.main(["search", "q"]) == 0
    assert "may be stale" in capsys.readouterr().err


def test_search_no_warning_when_index_newer_than_chunks(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = write_chunks(data_dir, [CARD])
    make_index_with_mtime(data_dir, chunks.stat().st_mtime + 100)
    assert cli.main(["search", "q"]) == 0
    assert "stale" not in capsys.readouterr().err


def test_index_then_search_end_to_end(
    data_dir: Path, fake_embedder: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(data_dir, [RULEBOOK, CARD])
    assert cli.main(["index"]) == 0
    capsys.readouterr()
    # Fake bag-of-words vectors are not calibrated to the real 0.30 cutoff
    # ("Pot of Greed" shares no words with "Draw 2 cards."), so disable it here.
    argv = ["search", "Pot of Greed", "--source", "card_text", "--max-distance", "off"]
    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("1. [card_text] Pot of Greed")
    assert "stale" not in captured.err


# --- max distance ---


def test_search_prints_distance(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_retriever.hits = [Hit(CARD, 0.0164, 1, None, 0.1234)]
    assert cli.main(["search", "pot"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.endswith("bm25 -  dist 0.123")


def test_search_max_distance_defaults_to_setting(
    data_dir: Path, fake_retriever: type[FakeRetriever], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", "0.42")
    assert cli.main(["search", "q"]) == 0
    assert fake_retriever.max_distances == [0.42]


def test_search_max_distance_flag_wins_over_setting(
    data_dir: Path, fake_retriever: type[FakeRetriever], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", "0.42")
    assert cli.main(["search", "q", "--max-distance", "0.2"]) == 0
    assert fake_retriever.max_distances == [0.2]


@pytest.mark.parametrize("value", ["off", "OFF"])
def test_search_max_distance_off_disables(
    data_dir: Path, fake_retriever: type[FakeRetriever], value: str
) -> None:
    assert cli.main(["search", "q", "--max-distance", value]) == 0
    assert fake_retriever.max_distances == [None]


@pytest.mark.parametrize("value", ["0", "-1", "abc", "", "  "])
def test_search_bad_max_distance_exits_1_before_loading_index(
    data_dir: Path,
    fake_retriever: type[FakeRetriever],
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    assert cli.main(["search", "q", f"--max-distance={value}"]) == 1
    err = capsys.readouterr().err
    assert f"--max-distance must be a number > 0 or 'off', got '{value}'" in err
    assert fake_retriever.max_distances == []


def test_search_all_hits_cut_prints_no_results(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_retriever.hits = []  # what the real Retriever returns when every hit is over the cutoff
    assert cli.main(["search", "pizza", "--max-distance", "0.01"]) == 0
    assert capsys.readouterr().out.strip() == "No results."


def test_invalid_max_distance_env_var_is_rejected(
    data_dir: Path,
    fake_retriever: type[FakeRetriever],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", "abc")
    with pytest.raises(SystemExit):
        cli.main(["search", "q"])
    assert "YUGIOH_RAG_MAX_DISTANCE must be a number > 0 or 'off'" in capsys.readouterr().err
    assert fake_retriever.max_distances == []


def test_search_index_read_error_exits_1(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_retriever.search_error = IndexReadError("index changed; run `yugioh-rag index`")
    assert cli.main(["search", "q"]) == 1
    assert "index changed" in capsys.readouterr().err


# --- card-name matching ---


def test_search_name_match_on_by_default(
    data_dir: Path, fake_retriever: type[FakeRetriever]
) -> None:
    assert cli.main(["search", "q"]) == 0
    assert fake_retriever.name_matches == [True]


def test_search_no_name_match_flag(data_dir: Path, fake_retriever: type[FakeRetriever]) -> None:
    assert cli.main(["search", "q", "--no-name-match"]) == 0
    assert fake_retriever.name_matches == [False]


def test_search_marks_named_hits(
    data_dir: Path, fake_retriever: type[FakeRetriever], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_retriever.hits = [Hit(CARD, 0.0164, 1, None, 0.5, name_match=True), HITS[0]]
    assert cli.main(["search", "Pot of Greed"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "1. [card_text] Pot of Greed  rrf 0.0164  vec #1  bm25 -  dist 0.500  name"
    assert not any(line.endswith("  name") for line in lines[1:])

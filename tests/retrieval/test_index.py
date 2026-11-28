import logging
from pathlib import Path

import pytest

from tests.retrieval.conftest import FakeEmbedder
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.retrieval.index import (
    IndexNotFoundError,
    build_index,
    load_chunks,
    load_indexed_chunks,
    text_hash,
)

CHUNKS = [
    Chunk(
        "rb-1",
        "rulebook",
        "Chain Links",
        "Each effect forms a Chain Link.",
        {"page": "34", "printed_page": "66", "edition": "10"},
    ),
    Chunk(
        "ct-1",
        "card_text",
        "Ash Blossom & Joyous Spring",
        "Negate that effect.",
        {"url": "https://example.test/ash"},
    ),
    Chunk("cr-1", "card_rulings", "3-Hump Lacooda rulings", "You draw 3 cards.", {}),
]


def write_jsonl(path: Path, chunks: list[Chunk]) -> Path:
    path.write_text("".join(c.to_json() + "\n" for c in chunks), encoding="utf-8")
    return path


def test_first_build_adds_all(embedder: FakeEmbedder, tmp_path: Path) -> None:
    stats = build_index(CHUNKS, embedder, tmp_path / "index")
    assert (stats.added, stats.updated, stats.deleted, stats.unchanged) == (3, 0, 0, 0)
    assert not stats.rebuilt
    assert embedder.embedded_count == 3


def test_rerun_unchanged_embeds_nothing(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    again = FakeEmbedder()
    stats = build_index(CHUNKS, again, tmp_path)
    assert (stats.added, stats.updated, stats.deleted, stats.unchanged) == (0, 0, 0, 3)
    assert again.embedded_count == 0


def test_changed_text_is_updated(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    changed = [
        CHUNKS[0],
        Chunk("ct-1", "card_text", "Ash Blossom & Joyous Spring", "New text."),
        CHUNKS[2],
    ]
    again = FakeEmbedder()
    stats = build_index(changed, again, tmp_path)
    assert (stats.added, stats.updated, stats.unchanged) == (0, 1, 2)
    assert again.passage_calls == [["New text."]]
    _, indexed = load_indexed_chunks(tmp_path)
    assert {c.id: c.text for c in indexed}["ct-1"] == "New text."


def test_removed_id_is_deleted(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    stats = build_index(CHUNKS[:2], FakeEmbedder(), tmp_path)
    assert (stats.deleted, stats.unchanged) == (1, 2)
    _, indexed = load_indexed_chunks(tmp_path)
    assert [c.id for c in indexed] == ["ct-1", "rb-1"]


def test_model_change_rebuilds(
    embedder: FakeEmbedder, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    other = FakeEmbedder("other-model")
    with caplog.at_level(logging.INFO):
        stats = build_index(CHUNKS, other, tmp_path)
    assert stats.rebuilt
    assert (stats.added, stats.unchanged) == (3, 0)
    assert "model changed" in caplog.text
    assert load_indexed_chunks(tmp_path)[0] == "other-model"


def test_rebuild_flag_forces_full_rebuild(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    stats = build_index(CHUNKS, FakeEmbedder(), tmp_path, rebuild=True)
    assert stats.rebuilt
    assert (stats.added, stats.unchanged) == (3, 0)


def test_small_batches_write_everything(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path, batch_size=2)
    assert [len(b) for b in embedder.passage_calls] == [2, 1]
    assert len(load_indexed_chunks(tmp_path)[1]) == 3


def test_partial_index_is_filled_on_next_run(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS[:1], embedder, tmp_path)  # stands in for an interrupted run
    stats = build_index(CHUNKS, FakeEmbedder(), tmp_path)
    assert (stats.added, stats.unchanged) == (2, 1)


def test_reserved_metadata_key_raises_and_writes_nothing(
    embedder: FakeEmbedder, tmp_path: Path
) -> None:
    bad = Chunk("x", "rulebook", "T", "text", {"text_hash": "nope"})
    with pytest.raises(ValueError, match="reserved"):
        build_index([CHUNKS[0], bad], embedder, tmp_path / "index")
    assert embedder.embedded_count == 0
    assert not (tmp_path / "index").exists()


def test_empty_chunks_leave_existing_index_untouched(
    embedder: FakeEmbedder, tmp_path: Path
) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    with pytest.raises(ValueError, match="no chunks"):
        build_index([], FakeEmbedder(), tmp_path)
    assert len(load_indexed_chunks(tmp_path)[1]) == 3


def test_load_indexed_chunks_round_trips_exactly(embedder: FakeEmbedder, tmp_path: Path) -> None:
    build_index(CHUNKS, embedder, tmp_path)
    model, indexed = load_indexed_chunks(tmp_path)
    assert model == "fake-model"
    assert indexed == sorted(CHUNKS, key=lambda c: c.id)


def test_load_indexed_chunks_without_index(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError):
        load_indexed_chunks(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(IndexNotFoundError):
        load_indexed_chunks(tmp_path / "empty")


def test_text_hash_covers_title_and_text() -> None:
    a = Chunk("1", "rulebook", "T", "x")
    assert text_hash(a) == text_hash(Chunk("2", "card_text", "T", "x", {"k": "v"}))
    assert text_hash(a) != text_hash(Chunk("1", "rulebook", "T2", "x"))
    assert text_hash(a) != text_hash(Chunk("1", "rulebook", "T", "y"))


def test_load_chunks_reads_jsonl(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "chunks.jsonl", CHUNKS)
    assert load_chunks(path) == CHUNKS


def test_load_chunks_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "nope.jsonl")


def test_load_chunks_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n", encoding="utf-8")
    assert load_chunks(path) == []


@pytest.mark.parametrize(
    "bad_line",
    ["{not json", '{"id": "x"}', '{"id": "x", "source": "blog", "title": "t", "text": "t"}', "[]"],
)
def test_load_chunks_malformed_line_names_line_number(tmp_path: Path, bad_line: str) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_text(CHUNKS[0].to_json() + "\n" + bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_chunks(path)


def test_load_chunks_duplicate_id(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "chunks.jsonl", [CHUNKS[0], CHUNKS[1], CHUNKS[0]])
    with pytest.raises(ValueError, match="duplicate chunk id 'rb-1'"):
        load_chunks(path)

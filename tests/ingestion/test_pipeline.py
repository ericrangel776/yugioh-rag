import json
import shutil
from pathlib import Path

import pytest

from tests.conftest import FIXTURES, load_fixture
from yugioh_rag.ingestion import pipeline
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.ingestion.pipeline import NoSourcesError, run_ingest
from yugioh_rag.ingestion.rulebook import Section


def add_cards(raw_dir: Path) -> None:
    (raw_dir / "cards").mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "cardinfo_three_cards.json", raw_dir / "cards" / "cardinfo.json")


def add_rulings(raw_dir: Path) -> None:
    (raw_dir / "rulings").mkdir(parents=True, exist_ok=True)
    record = {
        "card": "Ash Blossom & Joyous Spring",
        "page": "Card Rulings:Ash Blossom & Joyous Spring",
        "url": "https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring",
        "missing": False,
        "wikitext": load_fixture("yugipedia_ash_blossom.json")["parse"]["wikitext"],
        "fetched_at": "2026-11-12T20:00:00Z",
    }
    path = raw_dir / "rulings" / "ash.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def fake_rulebook(monkeypatch: pytest.MonkeyPatch, raw_dir: Path) -> Path:
    """A placeholder PDF path plus a stubbed parser (PDF parsing is tested separately)."""
    pdf = raw_dir / "rulebook.pdf"
    pdf.write_bytes(b"%PDF placeholder")
    sections = [Section("The Chain", "Chain text.", 12, 21), Section("Damage Step", "Damage.", 20)]
    monkeypatch.setattr(pipeline, "load_rulebook", lambda path: sections)
    monkeypatch.setattr(pipeline, "detect_edition", lambda path: "10")
    return pdf


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk.from_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_combines_all_sources(raw_dir: Path, tmp_path: Path, fake_rulebook: Path) -> None:
    add_cards(raw_dir)
    add_rulings(raw_dir)
    out = tmp_path / "processed" / "chunks.jsonl"
    stats = run_ingest(raw_dir, out)
    # the Ash rulings fixture is ~2.3k chars, so it splits into 2 chunks
    assert (stats.rulebook, stats.card_text, stats.card_rulings) == (2, 3, 2)
    assert stats.skipped_files == []
    chunks = read_chunks(out)
    assert len(chunks) == 7
    assert {c.source for c in chunks} == {"rulebook", "card_text", "card_rulings"}
    assert len({c.id for c in chunks}) == len(chunks)
    assert "Ash Blossom & Joyous Spring" in out.read_text(encoding="utf-8")  # not \u-escaped
    assert not list(out.parent.glob("*.tmp"))


def test_missing_sources_give_zero_counts(raw_dir: Path, tmp_path: Path) -> None:
    add_cards(raw_dir)
    stats = run_ingest(raw_dir, tmp_path / "chunks.jsonl")
    assert (stats.rulebook, stats.card_text, stats.card_rulings) == (0, 3, 0)


def test_explicit_rulebook_path_is_used(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "elsewhere.pdf"
    pdf.write_bytes(b"%PDF placeholder")
    seen: list[Path] = []

    def fake_load(path: Path) -> list[Section]:
        seen.append(path)
        return [Section("Intro", "text", 1)]

    monkeypatch.setattr(pipeline, "load_rulebook", fake_load)
    monkeypatch.setattr(pipeline, "detect_edition", lambda path: "10")
    stats = run_ingest(raw_dir, tmp_path / "chunks.jsonl", rulebook_path=pdf)
    assert seen == [pdf] and stats.rulebook == 1


def test_rulebook_chunks_carry_detected_edition_and_printed_page(
    raw_dir: Path, tmp_path: Path, fake_rulebook: Path
) -> None:
    out = tmp_path / "chunks.jsonl"
    stats = run_ingest(raw_dir, out)
    assert stats.rulebook_edition == "10"
    chain, damage = read_chunks(out)
    assert chain.metadata == {
        "page": "12",
        "printed_page": "21",
        "section": "The Chain",
        "edition": "10",
    }
    assert chain.id.startswith("rulebook:v10-12-the-chain-")
    assert "printed_page" not in damage.metadata  # unknown printed page is left out


def test_edition_override_wins_and_is_normalized(
    raw_dir: Path, tmp_path: Path, fake_rulebook: Path
) -> None:
    out = tmp_path / "chunks.jsonl"
    stats = run_ingest(raw_dir, out, rulebook_edition="Version 9")
    assert stats.rulebook_edition == "9"
    assert all(c.metadata["edition"] == "9" for c in read_chunks(out))


def test_undetected_edition_warns_and_is_left_out(
    raw_dir: Path,
    tmp_path: Path,
    fake_rulebook: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(pipeline, "detect_edition", lambda path: None)
    out = tmp_path / "chunks.jsonl"
    stats = run_ingest(raw_dir, out)
    assert stats.rulebook_edition is None
    assert "--rulebook-edition" in caplog.text
    assert all("edition" not in c.metadata for c in read_chunks(out))


def test_all_sources_missing_raises_and_keeps_old_output(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "chunks.jsonl"
    out.write_text("previous output\n", encoding="utf-8")
    with pytest.raises(NoSourcesError):
        run_ingest(raw_dir, out)
    assert out.read_text(encoding="utf-8") == "previous output\n"


def test_malformed_json_is_skipped_and_run_continues(raw_dir: Path, tmp_path: Path) -> None:
    add_rulings(raw_dir)
    (raw_dir / "rulings" / "broken.json").write_text("{nope", encoding="utf-8")
    (raw_dir / "cards").mkdir()
    (raw_dir / "cards" / "cardinfo.json").write_text("not json", encoding="utf-8")
    stats = run_ingest(raw_dir, tmp_path / "chunks.jsonl")
    assert stats.card_rulings == 2 and stats.card_text == 0
    assert sorted(Path(p).name for p in stats.skipped_files) == ["broken.json", "cardinfo.json"]


def test_unreadable_pdf_is_skipped(raw_dir: Path, tmp_path: Path) -> None:
    add_cards(raw_dir)
    (raw_dir / "rulebook.pdf").write_bytes(b"this is not a pdf")
    stats = run_ingest(raw_dir, tmp_path / "chunks.jsonl")
    assert stats.rulebook == 0 and stats.card_text == 3
    assert [Path(p).name for p in stats.skipped_files] == ["rulebook.pdf"]


def test_rerun_rebuilds_output_from_scratch(raw_dir: Path, tmp_path: Path) -> None:
    add_cards(raw_dir)
    out = tmp_path / "chunks.jsonl"
    run_ingest(raw_dir, out)
    first = out.read_text(encoding="utf-8")
    run_ingest(raw_dir, out)
    assert out.read_text(encoding="utf-8") == first


def test_duplicate_chunk_ids_raise(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_cards(raw_dir)
    original = pipeline.card_text_chunks
    monkeypatch.setattr(pipeline, "card_text_chunks", lambda path: original(path) * 2)
    out = tmp_path / "chunks.jsonl"
    with pytest.raises(ValueError, match="Duplicate"):
        run_ingest(raw_dir, out)
    assert not out.exists()

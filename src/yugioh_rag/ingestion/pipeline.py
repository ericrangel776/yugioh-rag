"""Build data/processed/chunks.jsonl from the raw sources. Local and deterministic."""

import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf.errors import PyPdfError

from yugioh_rag.ingestion.cards import card_text_chunks
from yugioh_rag.ingestion.fetch import cardinfo_path, rulings_dir
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.ingestion.rulebook import (
    detect_edition,
    load_rulebook,
    normalize_edition,
    rulebook_chunks,
)
from yugioh_rag.ingestion.rulings import rulings_chunks

logger = logging.getLogger(__name__)


class NoSourcesError(Exception):
    """None of the three sources produced any chunks."""


@dataclass
class IngestStats:
    rulebook: int = 0
    card_text: int = 0
    card_rulings: int = 0
    skipped_files: list[str] = field(default_factory=list)
    rulebook_edition: str | None = None


def _rulebook(path: Path, edition: str | None, stats: IngestStats) -> list[Chunk]:
    """Rulebook chunks. `edition` overrides the edition detected from the PDF."""
    if not path.exists():
        logger.warning("Rulebook not found at %s; skipping it", path)
        return []
    try:
        sections = load_rulebook(path)
        stats.rulebook_edition = edition or detect_edition(path)
    except (PyPdfError, ValueError) as exc:
        logger.warning("Could not read rulebook %s: %s", path, exc)
        stats.skipped_files.append(str(path))
        return []
    if stats.rulebook_edition is None:
        logger.warning("Could not detect the rulebook edition of %s; pass --rulebook-edition", path)
    return rulebook_chunks(sections, stats.rulebook_edition)


def _cards(path: Path, skipped: list[str]) -> list[Chunk]:
    if not path.exists():
        logger.warning("Card database not found at %s; run `yugioh-rag fetch`", path)
        return []
    try:
        return card_text_chunks(path)
    except (ValueError, UnicodeDecodeError) as exc:
        logger.warning("Skipping malformed card database %s: %s", path, exc)
        skipped.append(str(path))
        return []


def _rulings(directory: Path, skipped: list[str]) -> list[Chunk]:
    if not directory.is_dir():
        logger.warning("No rulings folder at %s; run `yugioh-rag fetch`", directory)
        return []
    return rulings_chunks(directory, skipped)


def _write_jsonl_atomic(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.name, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for chunk in chunks:
                fh.write(chunk.to_json() + "\n")
        tmp.replace(out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run_ingest(
    raw_dir: Path,
    out_path: Path,
    rulebook_path: Path | None = None,
    rulebook_edition: str | None = None,
) -> IngestStats:
    """Rebuild out_path from scratch from all raw sources.

    `rulebook_edition` (e.g. "10") overrides the edition detected from the PDF.
    """
    stats = IngestStats()
    edition = normalize_edition(rulebook_edition) if rulebook_edition else None
    rulebook = _rulebook(rulebook_path or raw_dir / "rulebook.pdf", edition, stats)
    cards = _cards(cardinfo_path(raw_dir), stats.skipped_files)
    rulings = _rulings(rulings_dir(raw_dir), stats.skipped_files)
    stats.rulebook, stats.card_text, stats.card_rulings = len(rulebook), len(cards), len(rulings)

    chunks = rulebook + cards + rulings
    if not chunks:
        raise NoSourcesError(f"No chunks from any source under {raw_dir}; nothing written")
    duplicates = [cid for cid, n in Counter(c.id for c in chunks).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate chunk ids (bug): {duplicates[:5]}")

    _write_jsonl_atomic(chunks, out_path)
    logger.info("Wrote %d chunks to %s", len(chunks), out_path)
    return stats

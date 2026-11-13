"""Split the official rulebook PDF into sections using its outline (bookmarks)."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from yugioh_rag.ingestion.chunking import split_text
from yugioh_rag.ingestion.models import Chunk, slugify

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Section:
    title: str
    text: str
    start_page: int  # 1-based


def _join_pages(page_texts: list[str], start: int, end: int) -> str:
    """Join the non-blank texts of 1-based pages start..end-1."""
    texts = (t.strip() for t in page_texts[start - 1 : end - 1])
    return "\n\n".join(t for t in texts if t)


def sections_from_pages(outline: list[tuple[str, int]], page_texts: list[str]) -> list[Section]:
    """Group pages into sections. Outline entries are (title, 1-based start page).

    A section runs from its start page up to the next entry's start page. Pages before
    the first entry become "Introduction". With no outline, each page is its own section.
    Sections without text are dropped.
    """
    n_pages = len(page_texts)
    if not outline:
        per_page = [Section(f"Page {i}", t.strip(), i) for i, t in enumerate(page_texts, 1)]
        return [s for s in per_page if s.text]

    starts: dict[int, str] = {}
    for title, page in sorted(outline, key=lambda entry: entry[1]):
        if 1 <= page <= n_pages:
            starts[page] = title  # a later entry on the same page wins
        else:
            logger.warning("Outline entry %r points outside the PDF (page %d)", title, page)

    entries = sorted(starts.items())
    if entries and entries[0][0] > 1:
        entries.insert(0, (1, "Introduction"))

    sections: list[Section] = []
    for i, (start, title) in enumerate(entries):
        end = entries[i + 1][0] if i + 1 < len(entries) else n_pages + 1
        text = _join_pages(page_texts, start, end)
        if text:
            sections.append(Section(title.strip() or f"Page {start}", text, start))
    return sections


def read_outline(reader: PdfReader) -> list[tuple[str, int]]:
    """Flatten the top- and second-level outline into (title, 1-based page) pairs."""
    entries: list[tuple[str, int]] = []

    def add(item: Any) -> None:
        try:
            page = reader.get_destination_page_number(item)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("Skipping unreadable outline entry %r: %s", item, exc)
            return
        if page is not None and page >= 0:
            entries.append((str(item.title), page + 1))

    for item in reader.outline:
        if isinstance(item, list):
            for child in item:
                if not isinstance(child, list):  # deeper levels are ignored
                    add(child)
        else:
            add(item)
    return entries


def load_rulebook(pdf_path: Path) -> list[Section]:
    """Read the PDF's page text and outline and group them into sections."""
    reader = PdfReader(pdf_path)
    page_texts = [page.extract_text() or "" for page in reader.pages]
    return sections_from_pages(read_outline(reader), page_texts)


def rulebook_chunks(sections: list[Section]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        # The start page is part of the slug so repeated titles stay unique.
        slug = slugify(f"{section.start_page} {section.title}")
        metadata = {"page": str(section.start_page), "section": section.title}
        for i, piece in enumerate(split_text(section.text)):
            chunks.append(
                Chunk(
                    id=f"rulebook:{slug}:{i}",
                    source="rulebook",
                    title=section.title,
                    text=piece,
                    metadata=dict(metadata),
                )
            )
    return chunks

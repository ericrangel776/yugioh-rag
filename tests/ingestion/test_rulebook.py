from pathlib import Path

from pypdf import PdfReader, PdfWriter

from yugioh_rag.ingestion.rulebook import (
    Section,
    load_rulebook,
    read_outline,
    rulebook_chunks,
    sections_from_pages,
)

PAGES = ["p1 text", "p2 text", "p3 text", "p4 text", "p5 text"]


def test_outline_entries_cover_pages_until_next_entry() -> None:
    outline = [("Basics", 1), ("The Chain", 3), ("Damage Step", 5)]
    assert sections_from_pages(outline, PAGES) == [
        Section("Basics", "p1 text\n\np2 text", 1),
        Section("The Chain", "p3 text\n\np4 text", 3),
        Section("Damage Step", "p5 text", 5),
    ]


def test_pages_before_first_entry_become_introduction() -> None:
    sections = sections_from_pages([("The Chain", 3)], PAGES)
    assert sections[0] == Section("Introduction", "p1 text\n\np2 text", 1)
    assert sections[1].title == "The Chain"


def test_outline_is_sorted_and_duplicate_start_keeps_later_entry() -> None:
    outline = [("Later", 4), ("Chapter", 2), ("Subsection", 2)]
    sections = sections_from_pages(outline, PAGES)
    assert [(s.title, s.start_page) for s in sections] == [
        ("Introduction", 1),
        ("Subsection", 2),
        ("Later", 4),
    ]


def test_no_outline_gives_one_section_per_page() -> None:
    sections = sections_from_pages([], ["a", "", "c"])
    assert sections == [Section("Page 1", "a", 1), Section("Page 3", "c", 3)]


def test_empty_pages_contribute_nothing_and_empty_sections_drop() -> None:
    pages = ["intro", "", "  ", "body"]
    sections = sections_from_pages([("Empty", 2), ("Body", 4)], pages)
    assert sections == [Section("Introduction", "intro", 1), Section("Body", "body", 4)]


def test_out_of_range_entries_are_ignored() -> None:
    sections = sections_from_pages([("Real", 1), ("Bogus", 99)], ["a", "b"])
    assert sections == [Section("Real", "a\n\nb", 1)]


def test_no_pages_gives_no_sections() -> None:
    assert sections_from_pages([("Anything", 1)], []) == []
    assert sections_from_pages([], []) == []


def make_pdf(path: Path) -> None:
    writer = PdfWriter()
    for _ in range(4):
        writer.add_blank_page(width=200, height=200)
    basics = writer.add_outline_item("Basics", 0)
    writer.add_outline_item("Summoning", 1, parent=basics)
    deep = writer.add_outline_item("Tributes", 1, parent=basics)
    writer.add_outline_item("Too Deep", 2, parent=deep)
    writer.add_outline_item("The Chain", 3)
    with path.open("wb") as fh:
        writer.write(fh)


def test_read_outline_flattens_two_levels(tmp_path: Path) -> None:
    pdf = tmp_path / "rulebook.pdf"
    make_pdf(pdf)
    assert read_outline(PdfReader(pdf)) == [
        ("Basics", 1),
        ("Summoning", 2),
        ("Tributes", 2),
        ("The Chain", 4),
    ]


def test_load_rulebook_with_blank_pages_has_no_sections(tmp_path: Path) -> None:
    pdf = tmp_path / "rulebook.pdf"
    make_pdf(pdf)
    assert load_rulebook(pdf) == []


def test_rulebook_chunks_metadata_and_unique_ids() -> None:
    sections = [Section("Overview", "first", 2), Section("Overview", "second", 7)]
    chunks = rulebook_chunks(sections)
    assert [c.metadata for c in chunks] == [
        {"page": "2", "section": "Overview"},
        {"page": "7", "section": "Overview"},
    ]
    assert len({c.id for c in chunks}) == 2
    assert all(c.source == "rulebook" and c.id.endswith(":0") for c in chunks)

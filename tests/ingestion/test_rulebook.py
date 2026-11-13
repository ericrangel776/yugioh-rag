from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from yugioh_rag.ingestion.rulebook import (
    GridLine,
    Line,
    Section,
    _clean,
    _undouble,
    detect_edition,
    insert_labels,
    is_heading_style,
    load_rulebook,
    mark_headings,
    normalize_edition,
    parse_edition,
    printed_page_numbers,
    read_outline,
    rulebook_chunks,
    sections_from_lines,
    sections_from_pages,
    split_spread,
    xy_cut,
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


def test_rulebook_chunks_same_title_twice_on_one_page_gets_unique_ids() -> None:
    chunks = rulebook_chunks([Section("Notes", "a", 3), Section("Notes", "b", 3)])
    assert len({c.id for c in chunks}) == 2


def test_rulebook_chunks_with_edition_and_printed_page() -> None:
    (chunk,) = rulebook_chunks([Section("The Chain", "text", 25, 44)], edition="10")
    assert chunk.metadata == {
        "page": "25",
        "printed_page": "44",
        "section": "The Chain",
        "edition": "10",
    }
    assert chunk.id.startswith("rulebook:v10-25-the-chain-")


def test_same_section_in_two_editions_gets_different_ids() -> None:
    section = Section("The Chain", "text", 25)
    (v9,) = rulebook_chunks([section], edition="9")
    (v10,) = rulebook_chunks([section], edition="10")
    assert v9.id != v10.id


def test_printed_page_numbers_follow_the_majority_offset() -> None:
    # cover (single side) with "10" from "Version 10", an unnumbered spread, then 1..6
    footers = [10, None, None, None, 1, 2, 3, None, 5, 6]
    assert printed_page_numbers(footers) == [None, None, None, None, 1, 2, 3, 4, 5, 6]


def test_printed_page_numbers_ignore_a_stray_number() -> None:
    assert printed_page_numbers([34, 2, 3, 4, 5]) == [None, 2, 3, 4, 5]


def test_printed_page_numbers_without_footers() -> None:
    assert printed_page_numbers([None, None]) == [None, None]
    assert printed_page_numbers([]) == []


@pytest.mark.parametrize(
    ("cover", "title", "expected"),
    [
        ("OFFICIAL RULEBOOK Version 10", "SD_RuleBook_EN_V10.indd", "10"),
        ("OFFICIAL RULEBOOK version 9.1", None, "9.1"),
        ("OFFICIAL RULEBOOK", "SD_RuleBook_EN_V10.indd", "10"),
        ("OFFICIAL RULEBOOK", "Rulebook v8", "8"),
        ("OFFICIAL RULEBOOK", "Advanced Rules", None),
        ("", None, None),
    ],
)
def test_parse_edition(cover: str, title: str | None, expected: str | None) -> None:
    assert parse_edition(cover, title) == expected


def test_detect_edition_reads_pdf_title(tmp_path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=300)
    writer.add_metadata({"/Title": "SD_RuleBook_EN_V7.indd"})
    pdf = tmp_path / "rulebook.pdf"
    with pdf.open("wb") as fh:
        writer.write(fh)
    assert detect_edition(pdf) == "7"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("10", "10"), ("v10", "10"), ("Version 9", "9"), (" V 8.1 ", "8.1"), ("  ", None)],
)
def test_normalize_edition(raw: str, expected: str | None) -> None:
    assert normalize_edition(raw) == expected


# --- Heading detection for PDFs without an outline (the official rulebook has none) ---


def test_sections_from_lines_splits_at_headings() -> None:
    lines = [
        Line("Cover text", 1),
        Line("Draw Phase", 2, heading=True),
        Line("Draw 1 card.", 2),
        Line("Empty Part", 3, heading=True),
        Line("Standby Phase", 3, heading=True),
        Line("", 3),
        Line("Resolve effects.", 4),
    ]
    assert sections_from_lines(lines) == [
        Section("Introduction", "Cover text", 1),
        Section("Draw Phase", "Draw 1 card.", 2),
        Section("Standby Phase", "Resolve effects.", 3),
    ]


def test_sections_from_lines_empty_input() -> None:
    assert sections_from_lines([]) == []


def test_sections_take_the_printed_page_of_their_heading() -> None:
    lines = [
        Line("Intro", 1, printed_page=None),
        Line("Battle Phase", 21, heading=True, printed_page=37),
        Line("Battle text", 21, printed_page=37),
        Line("More battle text", 22, printed_page=38),
    ]
    sections = sections_from_lines(lines)
    assert [(s.title, s.printed_page) for s in sections] == [
        ("Introduction", None),
        ("Battle Phase", 37),
    ]


@pytest.mark.parametrize(
    ("text", "font", "size", "expected"),
    [
        ("Battle Phase", "WTKHET+MatrixExtraBold", 9.0, True),
        ("WHAT IS A CHAIN?", "MatrixExtraBold", 10.0, True),
        ("Turn StructureTurn Structure", "MatrixExtraBold", 9.0, True),
        ("HOW TO XYZ SUMMON", "MatrixBold", 13.5, True),
        ("XYZ MONSTERS", "BelweBT-Bold", 10.0, True),
        ("Body text in book weight", "MatrixBook", 8.0, False),
        ("Possible Actions in this Phase", "MatrixBold", 9.0, False),
        ("12", "MatrixExtraBold", 9.0, False),
        ("VS.", "MatrixExtraBold", 10.0, False),
        ("[Chain Link 1]", "MatrixExtraBold", 9.0, False),
        ("Starting with the first player, it is time to Duel!", "MatrixExtraBold", 9.0, False),
        ("For more info on the Damage Step, please visit:", "MatrixExtraBold", 9.0, False),
        ("us-cardsupport@konami.com", "MatrixBold", 15.0, False),
        ("Attack Directly", "MatrixBoldSmallCaps", 9.0, False),
    ],
)
def test_is_heading_style(text: str, font: str, size: float, expected: bool) -> None:
    assert is_heading_style(text, font, size) is expected


def test_clean_fixes_ligatures_bullets_and_callouts() -> None:
    assert _clean("the ﬁeld and ﬂip") == "the field and flip"
    assert _clean("lAbout the Game") == "About the Game"
    assert _clean("l Attack Directly") == "Attack Directly"
    assert _clean("all Level 4 monsters") == "all Level 4 monsters"
    assert _clean("2Card Name and Attribute3, 1st turn") == "2 Card Name and Attribute 3, 1st turn"


def test_undouble_collapses_overprinted_text() -> None:
    assert _undouble("Glossary" * 2) == "Glossary"
    assert _undouble("www.yugioh-card.com" * 4) == "www.yugioh-card.com"
    assert _undouble("Main Phase 1") == "Main Phase 1"


def texts(blocks: list[list[GridLine]]) -> list[list[str]]:
    return [[line.text for line in block] for block in blocks]


def test_xy_cut_reads_columns_left_to_right() -> None:
    rows = [
        "Left one      Right one",
        "Left two      Right two",
    ]
    blocks = xy_cut(rows)
    assert texts(blocks) == [["Left one", "Left two"], ["Right one", "Right two"]]
    assert blocks[1][0].col == 14


def test_xy_cut_keeps_full_width_text_above_columns() -> None:
    rows = [
        "A full width paragraph line",
        "",
        "Col A1      Col B1",
        "Col A2      Col B2",
    ]
    assert texts(xy_cut(rows)) == [
        ["A full width paragraph line"],
        ["Col A1", "Col A2"],
        ["Col B1", "Col B2"],
    ]


def test_xy_cut_reads_side_by_side_headings_with_their_own_columns() -> None:
    rows = [
        "Equip Heading       Field Heading",
        "",
        "equip text one      field text one",
        "equip text two      field text two",
    ]
    reading_order = [line for block in texts(xy_cut(rows)) for line in block]
    assert reading_order == [
        "Equip Heading",
        "equip text one",
        "equip text two",
        "Field Heading",
        "field text one",
        "field text two",
    ]


def test_xy_cut_merges_heading_row_with_columns_when_no_full_height_gutter() -> None:
    rows = [
        "A full width intro line above everything",
        "",
        "Equip Heading       Field Heading",
        "",
        "equip text one      field text one",
    ]
    reading_order = [line for block in texts(xy_cut(rows)) for line in block]
    assert reading_order == [
        "A full width intro line above everything",
        "Equip Heading",
        "equip text one",
        "Field Heading",
        "field text one",
    ]


def test_xy_cut_does_not_merge_lone_heading_into_table_above() -> None:
    rows = [
        "Label one      value one",
        "",
        "Next Heading",
        "next body text spanning the full width",
    ]
    assert texts(xy_cut(rows)) == [
        ["Label one"],
        ["value one"],
        ["Next Heading", "next body text spanning the full width"],
    ]


def test_xy_cut_of_blank_grid_is_empty() -> None:
    assert xy_cut([]) == []
    assert xy_cut(["   ", ""]) == []


def test_split_spread_cuts_where_fewest_rows_cross() -> None:
    rows = [
        "left page text here       right page text",
        "more left text      VS.   more right text",
    ]
    left, right, cut = split_spread(rows)
    assert left[0] + right[0] == rows[0]
    assert left[0].rstrip() == "left page text here"
    assert right[0].strip() == "right page text"
    assert 0 < cut < len(rows[0])


def test_mark_headings_picks_nearest_matching_line() -> None:
    diagram = [GridLine(5, 2, "Standby Phase"), GridLine(6, 2, "Main Phase 1")]
    body = [GridLine(5, 40, "Standby Phase"), GridLine(6, 40, "Some cards activate here.")]
    assert mark_headings([diagram, body], [("Standby Phase", 5.2, 41.0)]) == {(5, 40)}


def test_mark_headings_handles_doubled_and_joined_runs() -> None:
    blocks = [
        [GridLine(0, 0, "Glossary"), GridLine(1, 0, "text")],
        [GridLine(3, 0, "HOW TO FUSION SUMMON")],
        [GridLine(3, 30, "HOW TO RITUAL SUMMON")],
    ]
    runs = [("GlossaryGlossary", 0, 0), ("HOW TO RITUAL SUMMONHOW TO FUSION SUMMON", 3, 30)]
    assert mark_headings(blocks, runs) == {(0, 0), (3, 0), (3, 30)}


def test_mark_headings_ignores_runs_without_a_matching_line() -> None:
    assert mark_headings([[GridLine(0, 0, "text")]], [("Missing Heading", 0, 0)]) == set()


def test_insert_labels_adds_a_block_after_the_nearest_block_on_the_same_page() -> None:
    left = [GridLine(0, 0, "left text")]
    right = [GridLine(0, 50, "right text one"), GridLine(1, 50, "right text two")]
    blocks = insert_labels([left, right], [("Rotated label", 1.0, 45.0)], cut=40)
    assert texts(blocks) == [
        ["left text"],
        ["right text one", "right text two"],
        ["Rotated label"],
    ]
    blocks = insert_labels([left, right], [("Left label", 0.0, 38.0)], cut=40)
    assert [block[0].text for block in blocks] == ["left text", "Left label", "right text one"]


def _font(name: str) -> DictionaryObject:
    return DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/" + name),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )


def make_spread_pdf(path: Path) -> None:
    """A one-page, two-page-spread PDF styled like the official rulebook, with no outline."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=476, height=320)
    fonts = DictionaryObject(
        {
            NameObject("/H"): _font("ABCDEF+MatrixExtraBold"),
            NameObject("/B"): _font("MatrixBook"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    ops: list[str] = []

    def text(font: str, size: int, x: int, y: int, s: str, rotate: bool = False) -> None:
        matrix = f"0 {size} {-size} 0" if rotate else f"{size} 0 0 {size}"
        ops.append(f"BT /{font} 1 Tf {matrix} {x} {y} Tm ({s}) Tj ET")

    text("H", 9, 30, 290, "Draw PhaseDraw Phase")  # drawn twice, like the real PDF
    text("B", 8, 30, 270, "The turn player draws 1 card.")
    text("H", 9, 270, 290, "Standby Phase")
    text("B", 8, 270, 270, "Some cards activate here.")
    text("B", 8, 120, 150, "Rotated diagram label", rotate=True)
    text("B", 8, 5, 150, "Chapter Tab", rotate=True)  # on the page edge
    text("B", 8, 120, 20, "18")  # printed page numbers in the footers
    text("B", 8, 360, 20, "19")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as fh:
        writer.write(fh)


def test_load_rulebook_without_outline_detects_headings(tmp_path: Path) -> None:
    pdf = tmp_path / "rulebook.pdf"
    make_spread_pdf(pdf)
    sections = load_rulebook(pdf)
    assert [(s.title, s.start_page, s.printed_page) for s in sections] == [
        ("Draw Phase", 1, 18),
        ("Standby Phase", 1, 19),
    ]
    draw, standby = sections
    assert draw.text.split("\n\n") == ["The turn player draws 1 card.", "Rotated diagram label"]
    assert standby.text == "Some cards activate here."
    assert "Chapter Tab" not in draw.text + standby.text
    assert "18" not in draw.text + standby.text

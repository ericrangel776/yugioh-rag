"""Split the official rulebook PDF into sections.

Sections come from the PDF outline (bookmarks) when present. The official rulebook has
none, so headings are detected from font styles and text is read in layout order.
"""

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pypdf import PageObject, PdfReader

from yugioh_rag.ingestion.chunking import split_text
from yugioh_rag.ingestion.models import Chunk, slugify

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Section:
    title: str
    text: str
    start_page: int  # 1-based PDF page
    printed_page: int | None = None  # page number printed in the book, when known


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


@dataclass(frozen=True)
class Line:
    """One line of page text in reading order, flagged if it is a section heading."""

    text: str
    page: int  # 1-based PDF page
    heading: bool = False
    half: int = 0  # 0 = left page of a spread (or a single page), 1 = right page
    printed_page: int | None = None


def sections_from_lines(lines: list[Line]) -> list[Section]:
    """Start a new section at every heading line; lines before the first heading
    become "Introduction". Sections without body text are dropped."""
    sections: list[Section] = []
    body: list[str] = []
    title = "Introduction"
    start, printed = (lines[0].page, lines[0].printed_page) if lines else (1, None)
    for line in lines + [Line("", 0, heading=True)]:  # sentinel flushes the last one
        if line.heading:
            text = "\n".join(body).strip()
            if text:
                sections.append(Section(title, text, start, printed))
            title, start, printed, body = line.text, line.page, line.printed_page, []
        else:
            body.append(line.text)
    return sections


def _undouble(text: str) -> str:
    """Text drawn 2-4 times on top of itself (fill + outline, shadows) extracts as
    'TitleTitle'; keep one copy."""
    for k in (4, 3, 2):  # largest first, so 4 copies do not collapse to 2
        n = len(text) // k
        if n and len(text) % k == 0 and text[:n] * k == text:
            return text[:n]
    return text


# The rulebook's list bullets are a Wingdings glyph that extracts as a lone "l" right
# before a capitalised word ("lAbout the Game", "l Attack Directly").
_WINGDINGS_BULLET = re.compile(r"(?<![\w'’])l ?(?=[A-Z])")
_CALLOUT_GLUE = re.compile(r"(?<=\d)(?=[A-Z])|(?<=[a-z])(?=\d)")


def _clean(text: str) -> str:
    """NFKC turns ligatures like 'ﬁ' into plain 'fi'; drop bullet glyphs; collapse spaces."""
    text = _WINGDINGS_BULLET.sub("", unicodedata.normalize("NFKC", text))
    # Numbered figure callouts get packed together ("2Card Name", "Attribute3").
    text = _CALLOUT_GLUE.sub(" ", text)
    return " ".join(text.split())


def is_heading_style(text: str, font: str, size: float) -> bool:
    """Heading styles used by the official rulebook (derived from its fonts and sizes).

    Body text is 6.5-8pt. Section titles are 9-10pt Matrix ExtraBold, 13pt+ Matrix Bold,
    or Belwe Bold. Short labels, numbers, sentences, and callouts are rejected.
    """
    text = _undouble(_clean(text))
    if sum(ch.isalpha() for ch in text) < 3:
        return False
    if text.startswith("[") or text.endswith(":") or "," in text or "@" in text:
        return False
    if "www." in text or ".co" in text:
        return False
    font = font.split("+")[-1]  # drop the subset prefix, e.g. "WTKHET+MatrixBold"
    if font.startswith("Belwe"):
        return size >= 9
    if font == "MatrixExtraBold":
        return 8.5 <= size <= 10.5
    if font == "MatrixBold":
        return size >= 13
    return False


@dataclass(frozen=True)
class GridLine:
    """A line of a text block, with its position in the layout grid."""

    row: int
    col: int
    text: str


def xy_cut(rows: list[str], min_gap: int = 3, left: int = 0) -> list[list[GridLine]]:
    """Recursive XY-cut: split a character grid into text blocks in reading order.

    A region is first split at blank column gaps at least `min_gap` wide (left to right),
    which separates sub-columns and side-by-side labels. Otherwise it is split at blank
    rows (top to bottom); neighbouring bands that share a column gap are kept together
    so a row of headings stays with the columns beneath it. A region that cannot be
    split is one block. `left` offsets the reported columns.
    """
    blocks: list[list[GridLine]] = []
    _xy_cut(rows, 0, left, min_gap, blocks)
    return blocks


def _column_gaps(rows: list[str], gap: int) -> list[tuple[int, int]]:
    """Column ranges separated by interior blank gaps at least `gap` wide."""
    width = max((len(row) for row in rows), default=0)
    blank = [all(c >= len(row) or row[c] == " " for row in rows) for c in range(width)]
    pieces: list[tuple[int, int]] = []
    start = c = 0
    while c < width:
        if not blank[c]:
            c += 1
            continue
        end = c
        while c < width and blank[c]:
            c += 1
        if c - end >= gap and end > start and c < width:
            pieces.append((start, end))
            start = c
    return pieces + [(start, width)] if pieces else []


def _xy_cut(rows: list[str], top: int, left: int, gap: int, out: list[list[GridLine]]) -> None:
    rows = [row.rstrip() for row in rows]
    while rows and not rows[0]:
        rows, top = rows[1:], top + 1
    while rows and not rows[-1]:
        rows = rows[:-1]
    if not rows:
        return
    margin = min(len(row) - len(row.lstrip()) for row in rows if row)
    if margin:
        rows, left = [row[margin:] for row in rows], left + margin

    columns = _column_gaps(rows, gap)
    if columns:
        for a, b in columns:
            _xy_cut([row[a:b] for row in rows], top, left + a, gap, out)
        return

    # Bands of consecutive non-blank rows, as (first row, last row) indexes.
    bands: list[tuple[int, int]] = []
    for i, row in enumerate(rows):
        if row and (not bands or bands[-1][1] != i - 1):
            bands.append((i, i))
        elif row:
            bands[-1] = (bands[-1][0], i)
    if len(bands) == 1:
        out.append([GridLine(top + i, left, row.strip()) for i, row in enumerate(rows)])
        return

    def has_columns(first: int, last: int) -> bool:
        return bool(_column_gaps(rows[first : last + 1], gap))

    # Merge only when both sides are multi-column and share a gutter (e.g. a row of
    # side-by-side headings over side-by-side text), not a lone heading under a table.
    groups = [bands[0]]
    for band in bands[1:]:
        merged = (groups[-1][0], band[1])
        if has_columns(*groups[-1]) and has_columns(*band) and has_columns(*merged):
            groups[-1] = merged
        else:
            groups.append(band)
    for first, last in groups:
        _xy_cut(rows[first : last + 1], top + first, left, gap, out)


def split_spread(rows: list[str]) -> tuple[list[str], list[str], int]:
    """Cut a two-page spread at the column near the middle that the fewest rows cross.

    Returns (left rows, right rows, cut column).
    """
    width = max((len(row) for row in rows), default=0)
    mid = width // 2

    def crossings(col: int) -> int:
        return sum(1 for row in rows if col < len(row) and row[col] != " ")

    window = range(int(width * 0.4), int(width * 0.6) + 1)
    cut = min(window, key=lambda c: (crossings(c), abs(c - mid)), default=mid)
    return [row[:cut] for row in rows], [row[cut:] for row in rows], cut


def _key(text: str) -> str:
    """Comparison key: letters and digits only, so kerning gaps and symbols don't matter."""
    return "".join(ch for ch in _clean(text).lower() if ch.isalnum())


@dataclass(frozen=True)
class PlacedRun:
    text: str
    x: float  # PDF user-space position of the run's baseline start
    y: float


EDGE_MARGIN = 20.0  # pt; rotated text this close to the page edge is a chapter tab


def _page_runs(page: PageObject) -> tuple[list[PlacedRun], list[PlacedRun]]:
    """Heading runs and rotated label runs on a page.

    A big digit followed by a name is a chapter tab (e.g. '3' 'How to Play'), not a
    section, so the name is not a heading. Layout extraction skips rotated text, so
    rotated diagram labels ("You can do one of these once per turn") are returned for
    re-insertion; rotated chapter tabs on the page edges and single-word stacks are not.
    """
    runs: list[tuple[str, str, float, float, float, bool]] = []
    left, right = float(page.mediabox.left), float(page.mediabox.right)

    def visit(text: str, cm: list[float], tm: list[float], font: Any, size: float) -> None:
        if not text.strip():
            return
        a = tm[0] * cm[0] + tm[1] * cm[2]
        b = tm[0] * cm[1] + tm[1] * cm[3]
        d = tm[2] * cm[1] + tm[3] * cm[3]
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        name = str(font.get("/BaseFont", "")) if isinstance(font, dict) else ""
        runs.append((_clean(text), name, abs(size * d), x, y, abs(b) > abs(a)))

    page.extract_text(visitor_text=visit)
    headings: list[PlacedRun] = []
    labels: list[PlacedRun] = []
    for i, (text, font, size, x, y, rotated) in enumerate(runs):
        if rotated:
            near_edge = x - left < EDGE_MARGIN or right - x < EDGE_MARGIN
            if not near_edge and len(text.split()) >= 2:
                labels.append(PlacedRun(text, x, y))
            continue
        previous = runs[i - 1] if i else None
        if previous and previous[0].isdigit() and previous[2] >= 14:
            continue
        if is_heading_style(text, font, size):
            headings.append(PlacedRun(text, x, y))
    return headings, labels


def _run_parts(run_key: str, line_keys: set[str]) -> list[str]:
    """Keys of the lines a heading run stands for. Runs can be doubled ('AA', drawn twice)
    or two headings that share a baseline joined together ('AB')."""
    half = len(run_key) // 2
    if len(run_key) % 2 == 0 and run_key[:half] == run_key[half:] and run_key[:half] in line_keys:
        return [run_key[:half]]
    if run_key in line_keys:
        return [run_key]
    for i in range(1, len(run_key)):
        if run_key[:i] in line_keys and run_key[i:] in line_keys:
            return [run_key[:i], run_key[i:]]
    return []


def mark_headings(
    blocks: list[list[GridLine]],
    runs: list[tuple[str, float, float]],
) -> set[tuple[int, int]]:
    """Return (row, col) of grid lines that are headings.

    `runs` are (text, row, col) with the run's position already mapped onto the grid.
    Each run claims the nearest line with the same text, so a diagram label that
    repeats a heading's words is not mistaken for the heading.
    """
    lines = [line for block in blocks for line in block]
    line_keys: dict[str, list[GridLine]] = {}
    for line in lines:
        doubled = _key(_undouble(line.text))
        line_keys.setdefault(doubled, []).append(line)
    marked: set[tuple[int, int]] = set()
    for text, row, col in runs:
        for part in _run_parts(_key(_undouble(text)), set(line_keys)):
            candidates = [ln for ln in line_keys[part] if (ln.row, ln.col) not in marked]
            if not candidates:
                continue
            best = min(candidates, key=lambda ln: abs(ln.row - row) * 3 + abs(ln.col - col))
            marked.add((best.row, best.col))
    return marked


OVERPRINT_SHARE = 0.3  # pages where this share of lines is repeated text are decorative


def insert_labels(
    blocks: list[list[GridLine]], labels: list[tuple[str, float, float]], cut: int | None = None
) -> list[list[GridLine]]:
    """Add each (text, row, col) label as its own block right after the nearest block.

    Labels never go inside a block, so they cannot split a sentence. On a spread
    (`cut` = column of the page boundary) a label only joins blocks on its own page.
    """
    blocks = [list(block) for block in blocks]
    for text, row, col in labels:
        right_page = cut is not None and col >= cut
        options = [
            i
            for i, block in enumerate(blocks)
            if block and (cut is None or (block[0].col >= cut) == right_page)
        ]
        if not options:
            continue
        nearest = min(
            options,
            key=lambda i: min(abs(ln.row - row) * 3 + abs(ln.col - col) for ln in blocks[i]),
        )
        blocks.insert(nearest + 1, [GridLine(round(row), round(col), text)])
    return blocks


def _keep(text: str) -> bool:
    cleaned = _clean(text)
    return bool(cleaned) and not cleaned.isdigit()


def _footer_number(rows: list[str]) -> int | None:
    """The page number printed at the bottom of a page: its last non-blank row, if that
    row is only a number."""
    for row in reversed(rows):
        text = row.strip()
        if text:
            return int(text) if text.isdigit() and len(text) <= 3 else None
    return None


def _page_lines(page: PageObject, page_number: int) -> tuple[list[Line], list[int | None]]:
    """Page text as lines in reading order, with heading lines flagged.

    Also returns the footer number found on each side (one entry for a single page,
    two for a spread); `printed_page_numbers` decides which footers to trust.
    """
    grid = page.extract_text(extraction_mode="layout").splitlines()
    cut: int | None
    if float(page.mediabox.width) > float(page.mediabox.height) * 1.2:  # two-page spread
        left_rows, right_rows, cut = split_spread(grid)
        blocks = xy_cut(left_rows) + xy_cut(right_rows, left=cut)
        footers = [_footer_number(left_rows), _footer_number(right_rows)]
    else:
        blocks, cut = xy_cut(grid), None
        footers = [_footer_number(grid)]
    # Clean each line; drop blank lines and bare numbers (printed page numbers, figure
    # callouts) before anything else, so they cannot anchor headings or labels.
    blocks = [
        [GridLine(ln.row, ln.col, _clean(ln.text)) for ln in block if _keep(ln.text)]
        for block in blocks
    ]
    blocks = [block for block in blocks if block]
    texts = [line.text for block in blocks for line in block]
    if not texts:
        return [], footers
    overprinted = sum(1 for t in texts if _undouble(t) != t) / len(texts)
    if overprinted >= OVERPRINT_SHARE:
        logger.info(
            "Skipping page %d: %.0f%% of lines are overprinted", page_number, overprinted * 100
        )
        return [], footers

    # Map PDF coordinates onto the grid: both axes are close to linear in layout mode.
    box = page.mediabox
    n_rows = len(grid)
    n_cols = max(len(row) for row in grid)
    width, height = float(box.width), float(box.height)

    def to_grid(run: PlacedRun) -> tuple[str, float, float]:
        row = (float(box.top) - run.y) / height * n_rows
        col = (run.x - float(box.left)) / width * n_cols
        return run.text, row, col

    heading_runs, label_runs = _page_runs(page)
    headings = mark_headings(blocks, [to_grid(run) for run in heading_runs])
    blocks = insert_labels(blocks, [to_grid(run) for run in label_runs], cut)

    out: list[Line] = []
    for block in blocks:
        half = 1 if cut is not None and block[0].col >= cut else 0
        for line in block:
            text = _undouble(line.text)
            if (line.row, line.col) in headings:
                title = re.sub(r"^\W+", "", text)
                out.append(Line(title, page_number, heading=True, half=half))
            else:
                out.append(Line(text, page_number, half=half))
        out.append(Line("", page_number, half=half))  # blank line between blocks
    return out, footers


def printed_page_numbers(footers: list[int | None]) -> list[int | None]:
    """Resolve the printed page number of every page side, in document order.

    `footers` holds the number found at the bottom of each side (a spread has two
    sides). Printed numbers rise by one per side, so each footer implies an offset
    (number - position). The most common offset wins; footers that disagree (the
    "Version 10" on a cover, a stray table-of-contents number) are ignored. Sides
    without a footer get position + offset when that falls inside the range of the
    trusted footers; anything else stays None.
    """
    offsets = Counter(n - k for k, n in enumerate(footers) if n is not None)
    if not offsets:
        return [None] * len(footers)
    offset = offsets.most_common(1)[0][0]
    trusted = [n for k, n in enumerate(footers) if n is not None and n - k == offset]
    low, high = min(trusted), max(trusted)
    return [k + offset if low <= k + offset <= high else None for k in range(len(footers))]


def load_rulebook(pdf_path: Path) -> list[Section]:
    """Read the PDF and group its text into sections.

    Uses the PDF outline when there is one. Otherwise headings are detected from
    font styles; if none are found, each page becomes its own section.
    """
    reader = PdfReader(pdf_path)
    outline = read_outline(reader)
    if outline:
        page_texts = [_clean_page(page.extract_text() or "") for page in reader.pages]
        return sections_from_pages(outline, page_texts)
    lines: list[Line] = []
    footers: list[int | None] = []
    for i, page in enumerate(reader.pages, 1):
        page_lines, page_footers = _page_lines(page, i)
        first_side = len(footers)  # index of this page's first side in the whole book
        footers.extend(page_footers)
        lines.extend(replace(line, half=first_side + line.half) for line in page_lines)
    printed = printed_page_numbers(footers)
    lines = [replace(line, printed_page=printed[line.half]) for line in lines]
    if any(line.heading for line in lines):
        return sections_from_lines(lines)
    logger.warning("No outline or headings found in %s; using one section per page", pdf_path)
    page_texts = [_clean_page(page.extract_text() or "") for page in reader.pages]
    return sections_from_pages([], page_texts)


def _clean_page(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


_EDITION_IN_TEXT = re.compile(r"\bVersion\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_EDITION_IN_TITLE = re.compile(r"(?:^|[_\s-])V(\d+(?:\.\d+)?)(?=$|[_\s.-])", re.IGNORECASE)


def normalize_edition(edition: str) -> str | None:
    """'Version 10', 'v10', ' 10 ' -> '10'. Blank -> None."""
    text = re.sub(r"^\s*(?:version|v)\s*", "", edition.strip(), flags=re.IGNORECASE)
    return text.strip() or None


def parse_edition(cover_text: str, title: str | None) -> str | None:
    """Edition from 'Version N' on the cover, else from a 'V10' token in the PDF title."""
    match = _EDITION_IN_TEXT.search(cover_text) or _EDITION_IN_TITLE.search(title or "")
    return match.group(1) if match else None


def detect_edition(pdf_path: Path) -> str | None:
    """Read the edition from the rulebook PDF's cover page or title metadata."""
    reader = PdfReader(pdf_path)
    cover = (reader.pages[0].extract_text() or "") if reader.pages else ""
    title = reader.metadata.title if reader.metadata else None
    return parse_edition(cover, title)


def rulebook_chunks(sections: list[Section], edition: str | None = None) -> list[Chunk]:
    """Chunks for each section. With an edition, it goes in the metadata and the ids
    (rulebook:v10-...), so several editions can be indexed side by side later."""
    chunks: list[Chunk] = []
    seen: Counter[str] = Counter()
    prefix = f"v{edition} " if edition else ""
    for section in sections:
        # Start page is in the slug so repeated titles stay unique; a counter covers
        # the same title appearing twice on one page.
        key = f"{prefix}{section.start_page} {section.title}"
        seen[key] += 1
        slug = slugify(key if seen[key] == 1 else f"{key} {seen[key]}")
        metadata = {"page": str(section.start_page), "section": section.title}
        if section.printed_page is not None:
            metadata["printed_page"] = str(section.printed_page)
        if edition:
            metadata["edition"] = edition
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

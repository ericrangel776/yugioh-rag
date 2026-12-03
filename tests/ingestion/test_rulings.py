import json
from pathlib import Path
from typing import Any

from tests.conftest import load_fixture
from yugioh_rag.ingestion.chunking import DEFAULT_MAX_CHARS
from yugioh_rag.ingestion.models import slugify
from yugioh_rag.ingestion.rulings import LICENSE, clean_sections, clean_wikitext, rulings_chunks

ASH = "Ash Blossom & Joyous Spring"
ASH_URL = "https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring"


def ash_wikitext() -> str:
    text: str = load_fixture("yugipedia_ash_blossom.json")["parse"]["wikitext"]
    return text


def write_record(directory: Path, name: str, **fields: Any) -> Path:
    record = {
        "card": name,
        "page": f"Card Rulings:{name}",
        "url": ASH_URL,
        "missing": False,
        "wikitext": "",
        "fetched_at": "2026-11-12T20:00:00Z",
    }
    record.update(fields)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name.lower().replace(' ', '-')}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_clean_wikitext_removes_markup() -> None:
    text = clean_wikitext(ash_wikitext())
    for markup in ("{{", "}}", "[[", "]]", "<ref", "</ref", "<references", "cite ="):
        assert markup not in text
    assert "Konami OCG Card Database" not in text  # reference text dropped


def test_clean_wikitext_keeps_list_items_as_lines() -> None:
    lines = clean_wikitext(ash_wikitext()).split("\n")
    assert '- Discarding "Ash Blossom & Joyous Spring" is a cost to activate its effect.' in lines
    assert "OCG Rulings" in lines
    q_and_a = lines.index("Q&A Rulings")
    assert lines[q_and_a + 1].startswith("- Q: ")


def test_clean_wikitext_renders_ruling_templates_as_q_and_a() -> None:
    qa = [line for line in clean_wikitext(ash_wikitext()).split("\n") if line.startswith("- Q:")]
    assert len(qa) == 3
    assert qa[0].startswith('- Q: If you activate the effect of "Ash Blossom & Joyous Spring"')
    assert " A: The effect of " in qa[0]


def test_clean_wikitext_drops_empty_references_heading() -> None:
    assert "References" not in clean_wikitext(ash_wikitext())


def test_clean_wikitext_of_blank_input_is_empty() -> None:
    assert clean_wikitext("") == ""
    assert clean_wikitext("{{Navigation}}\n== References ==\n<references/>") == ""


def test_rulings_chunk_text_and_metadata(tmp_path: Path) -> None:
    write_record(tmp_path, ASH, wikitext=ash_wikitext())
    chunks = rulings_chunks(tmp_path)
    assert chunks
    first = chunks[0]
    assert first.source == "card_rulings"
    assert first.title == ASH
    assert first.text.startswith(f"Rulings for {ASH} (OCG Rulings):\n- ")
    assert first.metadata == {
        "card_name": ASH,
        "url": ASH_URL,
        "license": LICENSE,
        "fetched_at": "2026-11-12T20:00:00Z",
        "section": "OCG Rulings",
    }


def test_rulings_without_fetched_at_leave_it_out(tmp_path: Path) -> None:
    path = write_record(tmp_path, ASH, wikitext=ash_wikitext())
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["fetched_at"]
    path.write_text(json.dumps(record), encoding="utf-8")
    assert all("fetched_at" not in c.metadata for c in rulings_chunks(tmp_path))


def test_missing_and_empty_files_are_skipped(tmp_path: Path) -> None:
    write_record(tmp_path, "Missing Card", missing=True)
    write_record(tmp_path, "Empty Card", wikitext="{{Navigation}}")
    assert rulings_chunks(tmp_path) == []


def test_long_rulings_split_with_prefix_on_each_chunk(tmp_path: Path) -> None:
    wikitext = "\n".join(f"* Ruling number {i}. " + "x" * 80 for i in range(60))
    write_record(tmp_path, "Busy Card", wikitext=wikitext)
    chunks = rulings_chunks(tmp_path)
    assert len(chunks) > 1
    assert [c.id.rsplit(":", 1)[1] for c in chunks] == [str(i) for i in range(len(chunks))]
    assert all(c.text.startswith("Rulings for Busy Card:\n- ") for c in chunks)
    assert all(len(c.text) <= 1500 for c in chunks)


def test_ocg_and_tcg_sections_become_separate_labeled_chunks(tmp_path: Path) -> None:
    wikitext = (
        "{{Navigation}}\n"
        "== OCG Rulings ==\n* OCG ruling one.\n"
        "== TCG Rulings ==\n* TCG ruling one.\n"
        "== References ==\n<references/>\n"
    )
    write_record(tmp_path, "Split Card", wikitext=wikitext)
    chunks = rulings_chunks(tmp_path)
    assert [c.text for c in chunks] == [
        "Rulings for Split Card (OCG Rulings):\n- OCG ruling one.",
        "Rulings for Split Card (TCG Rulings):\n- TCG ruling one.",
    ]
    assert [c.metadata["section"] for c in chunks] == ["OCG Rulings", "TCG Rulings"]
    assert [c.id for c in chunks] == [
        f"card_rulings:{slugify('Split Card')}:0",
        f"card_rulings:{slugify('Split Card')}:1",
    ]


def test_previously_official_section_and_its_subsections_are_dropped() -> None:
    wikitext = (
        "== OCG Rulings ==\n* Current ruling.\n"
        "== Previously Official Rulings ==\n* Old plain ruling.\n"
        "=== Out of Date ===\n* Older ruling.\n"
        "== TCG Rulings ==\n* TCG ruling.\n"
    )
    assert clean_sections(wikitext) == [
        ("OCG Rulings", "- Current ruling."),
        ("TCG Rulings", "- TCG ruling."),
    ]
    assert "Old" not in clean_wikitext(wikitext)


def test_previously_official_subsection_is_dropped_at_any_level() -> None:
    wikitext = (
        "== OCG Rulings ==\n* Current ruling.\n"
        "=== Previously Official Rulings ===\n* Old ruling.\n"
        "==== Old TCG ====\n* Older ruling.\n"
        "=== Q&A Rulings ===\n* Q: Still current?\n"
        "== TCG Rulings ==\n* TCG ruling.\n"
    )
    assert clean_sections(wikitext) == [
        ("OCG Rulings", "- Current ruling.\nQ&A Rulings\n- Q: Still current?"),
        ("TCG Rulings", "- TCG ruling."),
    ]


def test_noinclude_wrapped_heading_is_recognized() -> None:
    wikitext = (
        '<noinclude>\nThe following rulings apply to all "X" monsters.\n\n'
        "</noinclude>===OCG Rulings===\n* A ruling.<noinclude>\n\n"
        "=== TCG Rulings ===\n{{Previously Official Rulings |Old = \n* Old ruling.\n}}\n"
        "</noinclude>"
    )
    text = clean_wikitext(wikitext)
    assert text == 'The following rulings apply to all "X" monsters.\nOCG Rulings\n- A ruling.'
    for leak in ("noinclude", "Previously Official", "Old ruling", "==="):
        assert leak not in text


def test_dropped_heading_match_ignores_case() -> None:
    assert clean_sections("== previously official RULINGS ==\n* Old.\n") == []


def test_q_and_a_subheading_stays_inside_its_section() -> None:
    sections = clean_sections(ash_wikitext())
    assert [title for title, _ in sections] == ["OCG Rulings"]
    lines = sections[0][1].split("\n")
    q_and_a = lines.index("Q&A Rulings")
    assert q_and_a > 0
    assert lines[q_and_a + 1].startswith("- Q: ")


def test_empty_subheading_is_not_kept() -> None:
    wikitext = "== OCG Rulings ==\n* A ruling.\n=== Q&A Rulings ===\n== Notes ==\n"
    assert clean_sections(wikitext) == [("OCG Rulings", "- A ruling.")]


def test_text_before_first_heading_has_no_section(tmp_path: Path) -> None:
    write_record(tmp_path, "Intro Card", wikitext="* Intro ruling.\n== TCG Rulings ==\n* TCG.\n")
    chunks = rulings_chunks(tmp_path)
    assert chunks[0].text == "Rulings for Intro Card:\n- Intro ruling."
    assert "section" not in chunks[0].metadata
    assert chunks[1].text == "Rulings for Intro Card (TCG Rulings):\n- TCG."


def test_long_sections_split_with_section_prefix_and_consecutive_ids(tmp_path: Path) -> None:
    rulings = "\n".join(f"* Ruling number {i}. " + "x" * 80 for i in range(40))
    wikitext = f"== OCG Rulings ==\n{rulings}\n== TCG Rulings ==\n{rulings}\n"
    write_record(tmp_path, "Busy Card", wikitext=wikitext)
    chunks = rulings_chunks(tmp_path)
    ocg = [c for c in chunks if c.metadata["section"] == "OCG Rulings"]
    tcg = [c for c in chunks if c.metadata["section"] == "TCG Rulings"]
    assert len(ocg) > 1 and len(tcg) > 1
    assert chunks == ocg + tcg  # page order
    assert all(c.text.startswith("Rulings for Busy Card (OCG Rulings):\n- ") for c in ocg)
    assert all(c.text.startswith("Rulings for Busy Card (TCG Rulings):\n- ") for c in tcg)
    assert all(len(c.text) <= DEFAULT_MAX_CHARS for c in chunks)
    assert [c.id.rsplit(":", 1)[1] for c in chunks] == [str(i) for i in range(len(chunks))]


def test_page_with_only_previously_official_rulings_has_no_chunks(tmp_path: Path) -> None:
    wikitext = (
        "{{Navigation}}\n== Previously Official Rulings ==\n* Old ruling.\n"
        "== References ==\n<references/>\n"
    )
    write_record(tmp_path, "Old Card", wikitext=wikitext)
    assert rulings_chunks(tmp_path) == []


def test_malformed_file_is_reported_and_skipped(tmp_path: Path) -> None:
    write_record(tmp_path, ASH, wikitext=ash_wikitext())
    bad = tmp_path / "broken.json"
    bad.write_text("{oops", encoding="utf-8")
    skipped: list[str] = []
    chunks = rulings_chunks(tmp_path, skipped)
    assert chunks
    assert skipped == [str(bad)]

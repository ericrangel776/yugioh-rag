import json
from pathlib import Path
from typing import Any

from tests.conftest import load_fixture
from yugioh_rag.ingestion.rulings import LICENSE, clean_wikitext, rulings_chunks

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
    assert first.text.startswith(f"Rulings for {ASH}:\n")
    assert first.metadata == {
        "card_name": ASH,
        "url": ASH_URL,
        "license": LICENSE,
        "fetched_at": "2026-11-12T20:00:00Z",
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


def test_malformed_file_is_reported_and_skipped(tmp_path: Path) -> None:
    write_record(tmp_path, ASH, wikitext=ash_wikitext())
    bad = tmp_path / "broken.json"
    bad.write_text("{oops", encoding="utf-8")
    skipped: list[str] = []
    chunks = rulings_chunks(tmp_path, skipped)
    assert chunks
    assert skipped == [str(bad)]

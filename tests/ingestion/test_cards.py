import json
from pathlib import Path

import pytest

from tests.conftest import FIXTURES
from yugioh_rag.ingestion.cards import card_text_chunks
from yugioh_rag.ingestion.models import Chunk


@pytest.fixture
def chunks() -> dict[str, Chunk]:
    return {c.title: c for c in card_text_chunks(FIXTURES / "cardinfo_three_cards.json")}


def test_one_chunk_per_card(chunks: dict[str, Chunk]) -> None:
    assert len(chunks) == 3
    assert all(c.source == "card_text" and c.id.endswith(":0") for c in chunks.values())


def test_monster_has_full_stats_line_and_desc(chunks: dict[str, Chunk]) -> None:
    lines = chunks["Ash Blossom & Joyous Spring"].text.split("\n")
    assert lines[0] == "Ash Blossom & Joyous Spring"
    assert lines[1] == "Tuner Monster | FIRE | Zombie | Level 3 | ATK 0 / DEF 1800"
    assert lines[2] == ""
    assert lines[3].startswith("When a card or effect is activated")
    assert "\r" not in chunks["Ash Blossom & Joyous Spring"].text


def test_link_monster_with_empty_desc_has_link_rating_and_no_def(
    chunks: dict[str, Chunk],
) -> None:
    assert chunks["Decode Talker"].text == (
        "Decode Talker\nLink Monster | DARK | Cyberse | Link-3 | ATK 2300"
    )


def test_spell_has_no_stats(chunks: dict[str, Chunk]) -> None:
    text = chunks["Called by the Grave"].text
    assert text.startswith("Called by the Grave\nSpell Card | Quick-Play\n\nTarget 1 monster")


def test_xyz_monster_uses_rank(tmp_path: Path) -> None:
    card = {"id": 1, "name": "Xyz Thing", "type": "XYZ Monster", "frameType": "xyz", "level": 4}
    path = tmp_path / "cardinfo.json"
    path.write_text(json.dumps({"data": [card]}), encoding="utf-8")
    assert "Rank 4" in card_text_chunks(path)[0].text


def test_metadata(chunks: dict[str, Chunk]) -> None:
    assert chunks["Decode Talker"].metadata == {
        "card_id": "1861629",
        "card_name": "Decode Talker",
        "card_type": "Link Monster",
        "url": "https://ygoprodeck.com/card/?search=1861629",
    }


def test_long_desc_splits_with_shared_title_and_metadata(tmp_path: Path) -> None:
    desc = "\n\n".join("Effect paragraph. " * 20 for _ in range(8))
    path = tmp_path / "cardinfo.json"
    path.write_text(json.dumps({"data": [{"id": 7, "name": "Wordy", "desc": desc}]}), "utf-8")
    result = card_text_chunks(path)
    assert len(result) > 1
    assert [c.id.rsplit(":", 1)[1] for c in result] == [str(i) for i in range(len(result))]
    assert all(c.title == "Wordy" and c.metadata == result[0].metadata for c in result)
    assert all(len(c.text) <= 1500 for c in result)


def test_malformed_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "cardinfo.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        card_text_chunks(path)

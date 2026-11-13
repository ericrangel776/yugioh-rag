import pytest

from yugioh_rag.ingestion.models import Chunk, slugify


def test_chunk_json_round_trip_keeps_non_ascii() -> None:
    chunk = Chunk(
        id="card_text:ash-1234abcd:0",
        source="card_text",
        title="Ash Blossom & Joyous Spring",
        text="Négate «this» effect",
        metadata={"card_id": "14558127", "url": "https://example.com"},
    )
    line = chunk.to_json()
    assert "Négate" in line
    assert Chunk.from_json(line) == chunk


def test_from_json_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match="source"):
        Chunk.from_json('{"id": "x", "source": "blog", "title": "t", "text": "t"}')


def test_slugify_is_stable_and_filesystem_safe() -> None:
    slug = slugify('Ash Blossom & Joyous "Spring"/#1')
    assert slug == slugify('Ash Blossom & Joyous "Spring"/#1')
    assert slug.startswith("ash-blossom-joyous-spring-1-")
    assert all(c.isalnum() or c == "-" for c in slug)
    assert len(slug.rsplit("-", 1)[1]) == 8


def test_slugify_avoids_collisions_between_similar_names() -> None:
    assert slugify("D/D/D") != slugify("D-D-D")
    assert slugify("Ash Blossom") != slugify("ash blossom")


def test_slugify_handles_all_non_ascii_name() -> None:
    slug = slugify("青眼の白龍")
    assert len(slug) == 8
    assert slug.isalnum()

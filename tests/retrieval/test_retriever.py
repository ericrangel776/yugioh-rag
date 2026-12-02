from pathlib import Path

import pytest

from tests.retrieval.conftest import FakeEmbedder
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.retrieval.index import COLLECTION, IndexNotFoundError, build_index, open_client
from yugioh_rag.retrieval.search import IndexMismatchError, IndexReadError, Retriever

FIXTURE = [
    Chunk("rb-chain", "rulebook", "Chain Links", "Each card effect activated forms a Chain Link."),
    Chunk("rb-damage", "rulebook", "Damage Step", "Only Counter Traps and stat modifiers."),
    Chunk("rb-quick", "rulebook", "Quick-Play Spells", "Spell Speed 2, activate from the hand."),
    Chunk("rb-summon", "rulebook", "Tribute Summon", "Tribute monsters to Normal Summon."),
    Chunk("rb-fusion", "rulebook", "Fusion Summon", "Send Fusion Materials to the GY."),
    Chunk("ct-ash", "card_text", "Ash Blossom & Joyous Spring", "Negate an effect that adds."),
    Chunk("ct-hump", "card_text", "3-Hump Lacooda", "Banish 2 and draw 3 cards."),
    Chunk("ct-pot", "card_text", "Pot of Greed", "Draw 2 cards."),
    Chunk("ct-raigeki", "card_text", "Raigeki", "Destroy all monsters your opponent controls."),
    Chunk("ct-mst", "card_text", "Mystical Space Typhoon", "Target 1 Spell/Trap; destroy it."),
    Chunk("cr-hump", "card_rulings", "3-Hump Lacooda rulings", "The draw 3 cards is not a cost."),
    Chunk("cr-ash", "card_rulings", "Ash Blossom rulings", "Ash can chain to searching effects."),
]


@pytest.fixture
def index_dir(tmp_path: Path, embedder: FakeEmbedder) -> Path:
    build_index(FIXTURE, embedder, tmp_path / "index")
    return tmp_path / "index"


@pytest.fixture
def retriever(index_dir: Path, embedder: FakeEmbedder) -> Retriever:
    return Retriever(index_dir, embedder)


def test_per_source_quota(retriever: Retriever) -> None:
    hits = retriever.search("draw cards chain damage", per_source=2)
    by_source = [h.chunk.source for h in hits]
    assert by_source.count("rulebook") == 2
    assert by_source.count("card_text") == 2
    assert by_source.count("card_rulings") == 2


def test_source_with_fewer_chunks_returns_what_exists(retriever: Retriever) -> None:
    hits = retriever.search("Lacooda", per_source=10, sources=["card_rulings"])
    assert {h.chunk.id for h in hits} == {"cr-hump", "cr-ash"}


def test_sources_filter(retriever: Retriever) -> None:
    hits = retriever.search("Ash Blossom", sources=["card_text", "card_rulings"])
    assert hits
    assert {h.chunk.source for h in hits} <= {"card_text", "card_rulings"}


def test_empty_sources_filter_returns_nothing(retriever: Retriever) -> None:
    assert retriever.search("anything", sources=[]) == []


def test_source_with_no_chunks_contributes_nothing(tmp_path: Path, embedder: FakeEmbedder) -> None:
    build_index(FIXTURE[:5], embedder, tmp_path)
    hits = Retriever(tmp_path, embedder).search("chain")
    assert {h.chunk.source for h in hits} == {"rulebook"}


def test_results_sorted_by_score_with_deterministic_ties(retriever: Retriever) -> None:
    hits = retriever.search("draw 3 cards", per_source=4)
    keys = [(-h.score, h.chunk.id) for h in hits]
    assert keys == sorted(keys)
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in retriever.search("draw 3 cards")]


def test_hit_score_is_rrf_of_its_ranks(retriever: Retriever) -> None:
    for hit in retriever.search("Damage Step Counter Traps"):
        expected = sum(1 / (60 + r) for r in (hit.vector_rank, hit.bm25_rank) if r is not None)
        assert hit.score == pytest.approx(expected)


def test_keyword_query_finds_exact_chunk_via_bm25(retriever: Retriever) -> None:
    hits = retriever.search("Raigeki", sources=["card_text"])
    assert hits[0].chunk.id == "ct-raigeki"
    assert hits[0].bm25_rank == 1
    # Only one card_text chunk contains the word, so BM25 ranks nothing else.
    assert all(h.bm25_rank is None for h in hits[1:])


def test_stopword_only_query_uses_vectors_alone(retriever: Retriever) -> None:
    hits = retriever.search("the of and", per_source=1)
    assert len(hits) == 3
    assert all(h.bm25_rank is None and h.vector_rank == 1 for h in hits)


def test_punctuation_query(retriever: Retriever) -> None:
    hits = retriever.search('"Ash Blossom & Joyous Spring"', sources=["card_text"])
    assert hits[0].chunk.id == "ct-ash"


def test_model_mismatch_raises(index_dir: Path) -> None:
    with pytest.raises(IndexMismatchError, match="run `yugioh-rag index`"):
        Retriever(index_dir, FakeEmbedder("other-model"))


def test_missing_index_raises(tmp_path: Path, embedder: FakeEmbedder) -> None:
    with pytest.raises(IndexNotFoundError):
        Retriever(tmp_path / "nope", embedder)


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_query_raises(retriever: Retriever, query: str) -> None:
    with pytest.raises(ValueError, match="blank"):
        retriever.search(query)


def test_per_source_below_one_raises(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="per_source"):
        retriever.search("chain", per_source=0)


def test_chunks_returns_every_indexed_chunk(retriever: Retriever) -> None:
    chunks = retriever.chunks
    assert isinstance(chunks, tuple)
    assert sorted(c.id for c in chunks) == sorted(c.id for c in FIXTURE)
    assert {c.id: c for c in chunks} == {c.id: c for c in FIXTURE}


# --- cosine distances ---


def _expected_distance(query: str, chunk: Chunk) -> float:
    q, p = FakeEmbedder().embed_query(query), FakeEmbedder().embed_passages([chunk.text])[0]
    return 1.0 - sum(a * b for a, b in zip(q, p, strict=True))


def test_every_hit_has_a_distance_in_range(retriever: Retriever) -> None:
    hits = retriever.search("draw cards chain damage")
    assert hits
    for hit in hits:
        assert isinstance(hit.distance, float)
        assert 0.0 <= hit.distance <= 2.0


def test_vector_hit_distance_is_one_minus_cosine(retriever: Retriever) -> None:
    query = "Ash Blossom chain searching"
    hits = [h for h in retriever.search(query) if h.vector_rank is not None]
    assert hits
    for hit in hits:
        assert hit.distance == pytest.approx(_expected_distance(query, hit.chunk), abs=1e-5)


def test_bm25_only_hit_gets_distance_from_stored_embedding(
    index_dir: Path, embedder: FakeEmbedder
) -> None:
    # Stopwords count in the fake embedding but not in BM25, so vectors favor rb-fusion
    # ("to the GY") while BM25 ranks only rb-chain.
    query = "Chain the the the the"
    hits = Retriever(index_dir, embedder, candidates=1).search(query, sources=["rulebook"])
    bm25_only = [h for h in hits if h.vector_rank is None]
    assert [h.chunk.id for h in bm25_only] == ["rb-chain"]
    for hit in bm25_only:
        assert hit.distance == pytest.approx(_expected_distance(query, hit.chunk), abs=1e-5)


# --- distance cutoff ---

CUTOFF_QUERY = "draw 3 cards"


def _distances(retriever: Retriever) -> list[float]:
    hits = retriever.search(CUTOFF_QUERY, per_source=5, sources=["card_text"])
    return sorted(h.distance for h in hits if h.distance is not None)


def test_cutoff_between_two_distances_keeps_only_nearer(
    index_dir: Path, embedder: FakeEmbedder, retriever: Retriever
) -> None:
    nearest, second = _distances(retriever)[:2]
    assert nearest < second
    cut = Retriever(index_dir, embedder, max_distance=(nearest + second) / 2)
    hits = cut.search(CUTOFF_QUERY, per_source=5, sources=["card_text"])
    assert [h.distance for h in hits] == [nearest]  # fewer than per_source, no backfill


def test_cutoff_keeps_distance_equal_to_cutoff(
    index_dir: Path, embedder: FakeEmbedder, retriever: Retriever
) -> None:
    nearest = _distances(retriever)[0]
    cut = Retriever(index_dir, embedder, max_distance=nearest)
    hits = cut.search(CUTOFF_QUERY, per_source=5, sources=["card_text"])
    assert [h.distance for h in hits] == [nearest]


def test_tiny_cutoff_returns_nothing(index_dir: Path, embedder: FakeEmbedder) -> None:
    assert Retriever(index_dir, embedder, max_distance=1e-9).search(CUTOFF_QUERY) == []


def test_no_cutoff_returns_full_quota(index_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(index_dir, embedder, max_distance=None)
    assert retriever.max_distance is None
    hits = retriever.search(CUTOFF_QUERY, per_source=2)
    assert len(hits) == 6


def test_max_distance_property(index_dir: Path, embedder: FakeEmbedder) -> None:
    assert Retriever(index_dir, embedder, max_distance=0.3).max_distance == 0.3


@pytest.mark.parametrize("value", [0, -0.5, float("nan")])
def test_non_positive_max_distance_raises(
    index_dir: Path, embedder: FakeEmbedder, value: float
) -> None:
    with pytest.raises(ValueError, match="max_distance"):
        Retriever(index_dir, embedder, max_distance=value)


def test_chunk_missing_from_index_raises_index_read_error(
    index_dir: Path, embedder: FakeEmbedder
) -> None:
    retriever = Retriever(index_dir, embedder)
    # The index changes after loading: BM25 still ranks ct-raigeki, but it has no embedding.
    open_client(index_dir).get_collection(COLLECTION).delete(ids=["ct-raigeki"])
    with pytest.raises(IndexReadError, match="yugioh-rag index"):
        retriever.search("Raigeki", sources=["card_text"])


def test_chunk_added_to_index_after_loading_raises_index_read_error(
    index_dir: Path, embedder: FakeEmbedder
) -> None:
    retriever = Retriever(index_dir, embedder)
    query = "brand new ruling"
    # The index changes after loading: a new chunk is now the nearest vector match.
    open_client(index_dir).get_collection(COLLECTION).add(
        ids=["cr-new"],
        embeddings=[FakeEmbedder().embed_query(query)],
        documents=[query],
        metadatas=[{"source": "card_rulings", "title": "New", "text_hash": "x"}],
    )
    with pytest.raises(IndexReadError, match="yugioh-rag index"):
        retriever.search(query, sources=["card_rulings"])

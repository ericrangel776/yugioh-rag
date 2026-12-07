from pathlib import Path

import pytest

from tests.retrieval.conftest import FakeEmbedder
from yugioh_rag.ingestion.models import SOURCES, Chunk, Source
from yugioh_rag.retrieval.index import COLLECTION, IndexNotFoundError, build_index, open_client
from yugioh_rag.retrieval.search import (
    DEFAULT_PER_SOURCE,
    TOP_RULEBOOK_MARGIN,
    Hit,
    IndexMismatchError,
    IndexReadError,
    Retriever,
    common_words,
)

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


def test_default_per_source_constant() -> None:
    assert DEFAULT_PER_SOURCE == {"rulebook": 5, "card_text": 4, "card_rulings": 4}


def test_default_per_source_covers_every_source() -> None:
    assert set(DEFAULT_PER_SOURCE) == set(SOURCES)


def test_default_gives_five_rulebook_and_four_card_hits(retriever: Retriever) -> None:
    # Fixture: 5 rulebook, 5 card_text, 2 card_rulings chunks; no distance cutoff.
    by_source = [h.chunk.source for h in retriever.search("draw cards chain damage")]
    assert by_source.count("rulebook") == 5
    assert by_source.count("card_text") == 4
    assert by_source.count("card_rulings") == 2


def test_int_per_source_applies_to_every_source(retriever: Retriever) -> None:
    by_source = [h.chunk.source for h in retriever.search("draw cards chain damage", per_source=3)]
    assert by_source.count("rulebook") == 3
    assert by_source.count("card_text") == 3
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


# Expected merge priority (docs/specs/source-order.md), spelled out so the tests pin it.
SOURCE_RANK = {"rulebook": 0, "card_rulings": 1, "card_text": 2}


def test_results_grouped_by_source_then_score_with_deterministic_ties(
    retriever: Retriever,
) -> None:
    # Changed on purpose by docs/specs/source-order.md: RRF scores are per source and not
    # comparable across sources, so hits are grouped by source, then sorted by score and id.
    hits = retriever.search("draw 3 cards", per_source=4)
    keys = [(SOURCE_RANK[h.chunk.source], -h.score, h.chunk.id) for h in hits]
    assert keys == sorted(keys)
    assert [h.chunk.id for h in hits] == [
        h.chunk.id for h in retriever.search("draw 3 cards", per_source=4)
    ]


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


# --- top rulebook margin (docs/specs/rulebook-cutoff.md) ---


def _uncut(index_dir: Path, embedder: FakeEmbedder, query: str, source: Source) -> list[Hit]:
    """Hits for one source with no cutoff, in the order `search` ranks them."""
    full = Retriever(index_dir, embedder, max_distance=None)
    return full.search(query, per_source=5, sources=[source])


def _rulebook_ids(retriever: Retriever, query: str) -> list[str]:
    return [h.chunk.id for h in retriever.search(query, per_source=5, sources=["rulebook"])]


def test_top_rulebook_margin_default_constant() -> None:
    assert TOP_RULEBOOK_MARGIN == 0.025


def test_top_rulebook_hit_within_margin_is_kept(index_dir: Path, embedder: FakeEmbedder) -> None:
    top = _uncut(index_dir, embedder, "Chain Link effect", "rulebook")[0]
    assert top.distance is not None
    cut = Retriever(index_dir, embedder, max_distance=top.distance - 0.01, top_rulebook_margin=0.02)
    assert _rulebook_ids(cut, "Chain Link effect") == [top.chunk.id]


def test_top_rulebook_hit_past_margin_is_dropped(index_dir: Path, embedder: FakeEmbedder) -> None:
    top = _uncut(index_dir, embedder, "Chain Link effect", "rulebook")[0]
    assert top.distance is not None
    cut = Retriever(index_dir, embedder, max_distance=top.distance - 0.03, top_rulebook_margin=0.02)
    assert _rulebook_ids(cut, "Chain Link effect") == []


def test_only_the_top_rulebook_hit_gets_the_margin(index_dir: Path, embedder: FakeEmbedder) -> None:
    # rb-chain ranks first but is farther than rb-fusion (third): only rb-chain gets the margin.
    query = "draw cards chain damage"
    hits = _uncut(index_dir, embedder, query, "rulebook")
    by_id = {h.chunk.id: h.distance for h in hits}
    top, lower = by_id["rb-chain"], by_id["rb-fusion"]
    assert hits[0].chunk.id == "rb-chain" and top is not None and lower is not None
    assert lower < top
    cutoff = (lower + top) / 2 - 0.02  # both past the cutoff, both within cutoff + margin
    cut = Retriever(index_dir, embedder, max_distance=cutoff, top_rulebook_margin=top - cutoff)
    assert _rulebook_ids(cut, query) == ["rb-chain"]


def test_card_hits_get_no_margin(index_dir: Path, embedder: FakeEmbedder) -> None:
    top = _uncut(index_dir, embedder, CUTOFF_QUERY, "card_text")[0]
    assert top.distance is not None
    cut = Retriever(index_dir, embedder, max_distance=top.distance - 0.01, top_rulebook_margin=0.5)
    assert cut.search(CUTOFF_QUERY, per_source=5, sources=["card_text"]) == []


def test_zero_margin_is_the_plain_cutoff(index_dir: Path, embedder: FakeEmbedder) -> None:
    top = _uncut(index_dir, embedder, "Chain Link effect", "rulebook")[0]
    assert top.distance is not None
    cut = Retriever(index_dir, embedder, max_distance=top.distance - 0.01, top_rulebook_margin=0)
    assert _rulebook_ids(cut, "Chain Link effect") == []


@pytest.mark.parametrize("value", [-0.01, float("nan")])
def test_negative_top_rulebook_margin_raises(
    index_dir: Path, embedder: FakeEmbedder, value: float
) -> None:
    with pytest.raises(ValueError, match="top_rulebook_margin"):
        Retriever(index_dir, embedder, top_rulebook_margin=value)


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


# --- plain words (rulebook only) ---

PLAIN = [
    Chunk("rb-mat", "rulebook", "Game Mat", "Each card goes in its zone on the mat."),
    Chunk("rb-banish", "rulebook", "Banished Cards", "Return banished cards for the next Duel."),
    Chunk("rb-chain", "rulebook", "Chain Links", "Each effect activated forms a Chain Link."),
    Chunk("rb-damage", "rulebook", "Damage Step", "Only Counter Traps and stat modifiers."),
    Chunk("ct-cyclone", "card_text", "Cyclone", "Destroy 1 card for the rest of the game."),
    Chunk("ct-dd", "card_text", "D.D. Warrior", "The monster it battled is banished."),
]
PLAIN_QUESTION = "My card got removed from the game. Do I get it back?"


@pytest.fixture
def plain_retriever(tmp_path: Path, embedder: FakeEmbedder) -> Retriever:
    build_index(PLAIN, embedder, tmp_path / "plain")
    return Retriever(tmp_path / "plain", embedder)


def test_rulebook_keyword_search_matches_the_game_term(plain_retriever: Retriever) -> None:
    hits = plain_retriever.search(PLAIN_QUESTION, sources=["rulebook"])
    banish = next(h for h in hits if h.chunk.id == "rb-banish")
    assert banish.bm25_rank is not None  # only "banished" links it to the question


def test_plain_words_embed_the_expanded_question_once_for_the_rulebook(
    plain_retriever: Retriever, embedder: FakeEmbedder
) -> None:
    plain_retriever.search(PLAIN_QUESTION)
    assert sorted(embedder.query_calls) == sorted([PLAIN_QUESTION, f"{PLAIN_QUESTION} banished"])


def test_card_sources_use_the_original_question(
    plain_retriever: Retriever, embedder: FakeEmbedder
) -> None:
    hits = plain_retriever.search(PLAIN_QUESTION, sources=["card_text"])
    assert embedder.query_calls == [PLAIN_QUESTION]
    dd = next(h for h in hits if h.chunk.id == "ct-dd")
    assert dd.bm25_rank is None  # "banished" is not added to card searches


def test_card_keyword_search_ignores_the_game_term_next_to_the_rulebook(
    plain_retriever: Retriever,
) -> None:
    hits = plain_retriever.search(PLAIN_QUESTION)
    dd = next(h for h in hits if h.chunk.id == "ct-dd")
    assert dd.bm25_rank is None


def test_question_without_plain_words_is_embedded_once(
    plain_retriever: Retriever, embedder: FakeEmbedder
) -> None:
    plain_retriever.search("Where does each card go on the mat?")
    assert embedder.query_calls == ["Where does each card go on the mat?"]


# --- card-name matching ---

NAMED = [
    Chunk("ct-raigeki", "card_text", "Raigeki", "Destroy all monsters your opponent controls."),
    Chunk("ct-raigeki-break", "card_text", "Raigeki Break", "Discard 1 card; destroy 1 card."),
    Chunk("ct-anti-raigeki", "card_text", "Anti Raigeki", "Destroy all monsters you control."),
    Chunk("ct-pot", "card_text", "Pot of Greed", "Draw 2 cards."),
    Chunk("ct-pot-spirit", "card_text", "Spirit of the Pot of Greed", "Draw 1 more card."),
    Chunk("cr-pot-1", "card_rulings", "Pot of Greed", "Drawing 2 cards is not a cost."),
    Chunk("cr-pot-2", "card_rulings", "Pot of Greed", "It can be chained to."),
    Chunk("cr-pot-3", "card_rulings", "Pot of Greed", "It is a Normal Spell."),
    Chunk("cr-ash", "card_rulings", "Ash Blossom & Joyous Spring", "Ash negates a draw."),
    Chunk("rb-draw", "rulebook", "Draw Phase", "Draw 1 card at the start of your turn."),
]


@pytest.fixture
def named_dir(tmp_path: Path, embedder: FakeEmbedder) -> Path:
    build_index(NAMED, embedder, tmp_path / "named")
    return tmp_path / "named"


def _ids(hits: list[Hit], source: str | None = None) -> list[str]:
    return [h.chunk.id for h in hits if source is None or h.chunk.source == source]


def test_named_card_replaces_look_alikes(named_dir: Path, embedder: FakeEmbedder) -> None:
    query = "Which monsters does Raigeki destroy?"
    off = Retriever(named_dir, embedder).search(query, sources=["card_text"])
    assert "ct-raigeki-break" in _ids(off)  # look-alikes fill the slots today
    hits = Retriever(named_dir, embedder, name_match=True).search(query, sources=["card_text"])
    assert _ids(hits) == ["ct-raigeki"]
    assert hits[0].name_match


def test_named_card_bypasses_distance_cutoff(named_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(named_dir, embedder, name_match=True, max_distance=1e-9)
    hits = retriever.search("Which monsters does Raigeki destroy?")
    assert _ids(hits) == ["ct-raigeki"]  # the rulebook and rulings hits are cut
    assert hits[0].distance is not None and hits[0].distance > 1e-9


def test_query_without_card_name_is_unchanged(named_dir: Path, embedder: FakeEmbedder) -> None:
    query = "How many cards do I draw at the start of my turn?"
    on = Retriever(named_dir, embedder, name_match=True).search(query)
    off = Retriever(named_dir, embedder).search(query)
    assert on == off
    assert not any(h.name_match for h in on)


def test_source_without_named_chunks_is_unchanged(named_dir: Path, embedder: FakeEmbedder) -> None:
    query = "Does Raigeki draw a card?"  # Raigeki has card text but no rulings
    on = Retriever(named_dir, embedder, name_match=True).search(query)
    off = Retriever(named_dir, embedder).search(query)
    assert _ids(on, "card_rulings") == _ids(off, "card_rulings")
    assert _ids(on, "card_text") == ["ct-raigeki"]


def test_named_chunks_are_capped_at_per_source(named_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(named_dir, embedder, name_match=True)
    hits = retriever.search("Is Pot of Greed a cost?", per_source=2, sources=["card_rulings"])
    assert len(hits) == 2
    assert set(_ids(hits)) <= {"cr-pot-1", "cr-pot-2", "cr-pot-3"}
    assert all(h.name_match for h in hits)


def test_named_hits_come_first_across_sources(named_dir: Path, embedder: FakeEmbedder) -> None:
    hits = Retriever(named_dir, embedder, name_match=True).search("Pot of Greed draw cards")
    flags = [h.name_match for h in hits]
    assert flags == sorted(flags, reverse=True)
    assert set(_ids([h for h in hits if h.name_match])) >= {"ct-pot"}
    assert "ct-pot-spirit" not in _ids(hits)


def test_card_nickname_matches_like_its_title(named_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(named_dir, embedder, name_match=True)
    hits = retriever.search("Can Ash negate a draw?", sources=["card_rulings"])
    assert _ids(hits) == ["cr-ash"]
    assert hits[0].name_match


WORDED = [
    Chunk("ct-next", "card_text", "NEXT", "Special Summon monsters from your hand."),
    Chunk("cr-next", "card_rulings", "NEXT", "NEXT can be activated from the hand."),
    Chunk("ct-pot-w", "card_text", "Pot of Greed", "Draw 2 cards during your next turn."),
    Chunk("rb-banish", "rulebook", "Glossary", "Return banished cards for the next Duel."),
]


def test_common_words_are_lowercase_words_of_rulebook_and_card_text() -> None:
    words = common_words(WORDED)
    assert {"next", "banished", "cards"} <= words
    assert "draw" not in words  # only "Draw", capitalized
    assert "activated" not in words  # card_rulings text does not count
    assert "return" not in words  # capitalized here


def test_everyday_word_is_not_a_card_name(tmp_path: Path, embedder: FakeEmbedder) -> None:
    build_index(WORDED, embedder, tmp_path / "worded")
    retriever = Retriever(tmp_path / "worded", embedder, name_match=True)
    assert not any(h.name_match for h in retriever.search("Do I get it back for the next Duel?"))
    hits = retriever.search("Can NEXT be activated from the hand?", sources=["card_rulings"])
    assert _ids(hits) == ["cr-next"]
    assert hits[0].name_match


def test_name_match_property(named_dir: Path, embedder: FakeEmbedder) -> None:
    assert Retriever(named_dir, embedder, name_match=True).name_match is True
    assert Retriever(named_dir, embedder).name_match is False


# --- ranking a named card's chunks among themselves ---

GHOST = "Ghost Belle & Haunted Mansion"
# Like the real page: the answer sits in a longer chunk of general rulings, while short Q&A
# chunks repeat the card's 4-word name. Across the whole source "damage step" is common and the
# name is rare, so global BM25 favors the Q&A chunks; among the card's own chunks the name is in
# every chunk and "damage step" only in the answer.
GHOST_ANSWER = Chunk(
    "cr-ghost-0",
    "card_rulings",
    GHOST,
    "Rulings for Ghost Belle & Haunted Mansion: This is a Quick Effect from the hand. It "
    "responds to an effect that includes a bullet effect. It works even during the Damage "
    "Step. The resolution of the previous Chain Link is negated, including any other effects.",
)
GHOST_QA = [
    Chunk(
        f"cr-ghost-{i}",
        "card_rulings",
        GHOST,
        f"Ghost Belle & Haunted Mansion vs card {i}: Ghost Belle & Haunted Mansion can be "
        "activated; Ghost Belle & Haunted Mansion negates it.",
    )
    for i in range(1, 6)
]
DAMAGE_FILLER = [
    Chunk(
        f"cr-other-{i}",
        "card_rulings",
        f"Other Card {i}",
        f"Card {i} cannot be activated during the Damage Step.",
    )
    for i in range(30)
]
GHOST_INDEX = [GHOST_ANSWER, *GHOST_QA, *DAMAGE_FILLER]
GHOST_QUERY = "Can Ghost Belle & Haunted Mansion be activated during the Damage Step?"


@pytest.fixture
def ghost_dir(tmp_path: Path, embedder: FakeEmbedder) -> Path:
    build_index(GHOST_INDEX, embedder, tmp_path / "ghost")
    return tmp_path / "ghost"


def test_named_card_keeps_its_best_matching_chunk(ghost_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(ghost_dir, embedder, name_match=True)
    hits = retriever.search(GHOST_QUERY, per_source=4, sources=["card_rulings"])
    assert len(hits) == 4
    assert all(h.chunk.title == GHOST and h.name_match for h in hits)
    assert "cr-ghost-0" in _ids(hits)


def test_named_hits_keep_global_scores_and_order(ghost_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(ghost_dir, embedder, name_match=True)
    hits = retriever.search(GHOST_QUERY, per_source=4, sources=["card_rulings"])
    unnamed = Retriever(ghost_dir, embedder).search(
        GHOST_QUERY, per_source=40, sources=["card_rulings"]
    )
    global_hits = {h.chunk.id: h for h in unnamed}
    for h in hits:
        g = global_hits[h.chunk.id]
        assert (h.score, h.vector_rank, h.bm25_rank) == (g.score, g.vector_rank, g.bm25_rank)
    assert hits == sorted(hits, key=lambda h: (-h.score, h.chunk.id))


def test_named_set_within_k_keeps_every_chunk(ghost_dir: Path, embedder: FakeEmbedder) -> None:
    retriever = Retriever(ghost_dir, embedder, name_match=True)
    hits = retriever.search(GHOST_QUERY, per_source=10, sources=["card_rulings"])
    assert sorted(_ids(hits)) == sorted(c.id for c in [GHOST_ANSWER, *GHOST_QA])


def test_named_chunk_outside_global_candidates_can_be_kept(
    ghost_dir: Path, embedder: FakeEmbedder
) -> None:
    retriever = Retriever(ghost_dir, embedder, name_match=True, candidates=2)
    hits = retriever.search(GHOST_QUERY, per_source=4, sources=["card_rulings"])
    assert "cr-ghost-0" in _ids(hits)
    assert all(h.distance is not None for h in hits)
    outside = [h for h in hits if h.vector_rank is None and h.bm25_rank is None]
    assert outside and all(h.score == 0.0 for h in outside)


def test_union_of_named_cards_is_ranked_together(tmp_path: Path, embedder: FakeEmbedder) -> None:
    lone = Chunk(
        "cr-lone-0", "card_rulings", "Lone Wolf", "Lone Wolf is activated during the Damage Step."
    )
    build_index([*GHOST_INDEX, lone], embedder, tmp_path / "union")
    retriever = Retriever(tmp_path / "union", embedder, name_match=True)
    query = "Can Ghost Belle & Haunted Mansion or Lone Wolf be activated during the Damage Step?"
    # One shared ranking, no per-card quota: the single best chunk can come from the card
    # with fewer chunks, and k counts across both cards.
    (best,) = retriever.search(query, per_source=1, sources=["card_rulings"])
    assert best.chunk.id == "cr-lone-0"
    hits = retriever.search(query, per_source=10, sources=["card_rulings"])
    assert sorted(_ids(hits)) == sorted(["cr-lone-0", *(c.id for c in [GHOST_ANSWER, *GHOST_QA])])


def test_name_only_query_falls_back_to_vector_order(
    ghost_dir: Path, embedder: FakeEmbedder
) -> None:
    retriever = Retriever(ghost_dir, embedder, name_match=True)
    hits = retriever.search("the Ghost Belle", per_source=3, sources=["card_rulings"])
    assert len(hits) == 3
    assert all(h.chunk.title == GHOST for h in hits)


# --- merge order across sources ---


def test_unnamed_hits_are_grouped_rulebook_rulings_text(retriever: Retriever) -> None:
    hits = retriever.search("draw cards cost chain effect", per_source=3)
    sources = [h.chunk.source for h in hits]
    assert set(sources) == {"rulebook", "card_rulings", "card_text"}
    assert sources == sorted(sources, key=lambda s: SOURCE_RANK[s])
    for source in SOURCE_RANK:
        group = [h for h in hits if h.chunk.source == source]
        assert group == sorted(group, key=lambda h: (-h.score, h.chunk.id))


def test_named_rulings_come_before_named_text(named_dir: Path, embedder: FakeEmbedder) -> None:
    hits = Retriever(named_dir, embedder, name_match=True).search("Pot of Greed draw cards")
    keys = [(not h.name_match, SOURCE_RANK[h.chunk.source]) for h in hits]
    assert keys == sorted(keys)
    named = [h.chunk.source for h in hits if h.name_match]
    assert named[0] == "card_rulings" and named[-1] == "card_text"


def test_merge_order_covers_every_source_once() -> None:
    from yugioh_rag.retrieval.search import MERGE_ORDER

    assert sorted(MERGE_ORDER) == sorted(SOURCES)
    assert MERGE_ORDER == ("rulebook", "card_rulings", "card_text")

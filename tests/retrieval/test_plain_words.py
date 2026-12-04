import pytest

from yugioh_rag.retrieval.plain_words import PLAIN_WORDS, expand_plain_words


@pytest.mark.parametrize(
    ("question", "term"),
    [
        ("My card got removed from the game.", "banished"),
        ("Is it removed from play?", "banished"),
        ("What if I have nothing to pick up?", "draw"),
        ("Can I look at their discard pile?", "Graveyard"),
        ("Can I turn it sideways this turn?", "change battle position Defense Position"),
        ("Do I have to sacrifice two monsters?", "Tribute"),
        ("How much health do I start with?", "Life Points"),
        ("I put a monster down this turn.", "Normal Summon Set"),
        ("Can I flip it over to attack?", "flip face-up"),
    ],
)
def test_each_entry_appends_its_game_term(question: str, term: str) -> None:
    assert expand_plain_words(question) == f"{question} {term}"


def test_question_without_plain_words_is_unchanged() -> None:
    question = "Can Ash Blossom negate a draw?"
    assert expand_plain_words(question) == question


def test_matching_is_case_insensitive() -> None:
    assert expand_plain_words("REMOVED FROM THE GAME") == "REMOVED FROM THE GAME banished"


@pytest.mark.parametrize("question", ["I drove my pickup truck.", "Turnip pile", "healthy"])
def test_partial_words_do_not_match(question: str) -> None:
    assert expand_plain_words(question) == question


def test_two_phrases_add_both_terms_in_list_order() -> None:
    question = "I sacrificed it, then it was removed from play."
    assert expand_plain_words(question) == f"{question} banished Tribute"


def test_a_repeated_phrase_adds_its_term_once() -> None:
    question = "Pick up one, then pick up another."
    assert expand_plain_words(question) == f"{question} draw"


def test_blank_question_is_unchanged() -> None:
    assert expand_plain_words("") == ""


def test_shipped_entries_have_distinct_patterns_and_terms() -> None:
    patterns = [pattern.pattern for pattern, _ in PLAIN_WORDS]
    terms = [term for _, term in PLAIN_WORDS]
    assert len(set(patterns)) == len(patterns)
    assert len(set(terms)) == len(terms)
    assert all(term.strip() for term in terms)

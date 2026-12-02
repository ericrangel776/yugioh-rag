import pytest

from yugioh_rag.retrieval.card_names import CardNameIndex, normalize_name

TITLES = [
    "Mirror Force",
    "Mirror Force Launcher",
    "Called by the Grave",
    "Call of the Grave",
    'Maxx "C"',
    "7",
    "7 Completed",
    "Raigeki",
    "Fiendsmith's Agnumday",
    "???",
]


@pytest.fixture
def index() -> CardNameIndex:
    return CardNameIndex(TITLES)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Maxx "C"', "maxx c"),
        ('"A Case for K9"', "a case for k9"),
        ("Ash Blossom & Joyous Spring", "ash blossom joyous spring"),
        ("Fiendsmith’s Agnumday", "fiendsmith s agnumday"),
        ("  ???  ", ""),
    ],
)
def test_normalize_name(text: str, expected: str) -> None:
    assert normalize_name(text) == expected


def test_longest_name_wins(index: CardNameIndex) -> None:
    assert index.match("When can Mirror Force be activated?") == ["mirror force"]
    assert index.match("Is Mirror Force Launcher a Trap?") == ["mirror force launcher"]


def test_matches_are_case_insensitive_and_in_question_order(index: CardNameIndex) -> None:
    question = 'If I chain CALLED BY THE GRAVE to Maxx "C", does my opponent draw?'
    assert index.match(question) == ["called by the grave", "maxx c"]


def test_repeated_name_is_returned_once(index: CardNameIndex) -> None:
    assert index.match("Raigeki or Raigeki?") == ["raigeki"]


def test_whole_words_only(index: CardNameIndex) -> None:
    assert index.match("How many Raigekis are there?") == []


def test_curly_apostrophe_matches(index: CardNameIndex) -> None:
    assert index.match("What does Fiendsmith’s Agnumday do?") == ["fiendsmith s agnumday"]


@pytest.mark.parametrize(
    "question",
    ["Can I Tribute Summon a Level 7 monster?", "I have 7 cards in hand."],
)
def test_unquoted_digit_name_does_not_match(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == []


@pytest.mark.parametrize(
    "question",
    ['With three "7" cards, can I draw 9?', "With three “7” cards, can I draw 9?"],
)
def test_quoted_digit_name_matches(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == ["7"]


def test_longer_name_starting_with_digit_needs_no_quotes(index: CardNameIndex) -> None:
    assert index.match("If I equip 7 Completed to a Link Monster?") == ["7 completed"]


def test_short_name_needs_quotes() -> None:
    index = CardNameIndex(["Ra"])
    assert index.match("Is Ra a god?") == []
    assert index.match('Is "Ra" a god?') == ["ra"]


@pytest.mark.parametrize("question", ["", "   ", "What is the best pizza in Chicago?"])
def test_no_names(index: CardNameIndex, question: str) -> None:
    assert index.match(question) == []


def test_blank_titles_are_ignored() -> None:
    assert CardNameIndex(["???", ""]).match("??? what") == []

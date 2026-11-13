from yugioh_rag.ingestion.chunking import split_text


def test_blank_input_returns_empty_list() -> None:
    assert split_text("") == []
    assert split_text("   \n\n \t ") == []


def test_short_text_is_one_normalized_chunk() -> None:
    assert split_text("  Hello   world.  \n\n\n\n Second  para. ") == [
        "Hello world.\n\nSecond para."
    ]


def test_paragraphs_are_packed_greedily() -> None:
    paras = ["a" * 40, "b" * 40, "c" * 40]
    result = split_text("\n\n".join(paras), max_chars=90)
    assert result == ["a" * 40 + "\n\n" + "b" * 40, "c" * 40]


def test_long_paragraph_splits_at_sentence_ends() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(10))
    result = split_text(text, max_chars=60)
    assert len(result) > 1
    assert all(len(piece) <= 60 for piece in result)
    assert all(piece.endswith(".") for piece in result)
    assert " ".join(result) == text


def test_long_paragraph_without_sentence_breaks_is_hard_cut() -> None:
    result = split_text("x" * 250, max_chars=100)
    assert result == ["x" * 100, "x" * 100, "x" * 50]


def test_list_lines_split_at_line_breaks() -> None:
    text = "\n".join(f"- ruling {i} " + "y" * 30 for i in range(6))
    result = split_text(text, max_chars=100)
    assert all(len(piece) <= 100 for piece in result)
    assert all(line.startswith("- ") for piece in result for line in piece.split("\n"))


def test_never_returns_empty_pieces() -> None:
    text = "One.\n\n\n\n  \n\nTwo. " + "z" * 300 + "\n\n" + ". " * 50
    result = split_text(text, max_chars=50)
    assert result
    assert all(piece.strip() for piece in result)
    assert all(len(piece) <= 50 for piece in result)

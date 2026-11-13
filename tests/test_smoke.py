import yugioh_rag


def test_package_exposes_version() -> None:
    assert isinstance(yugioh_rag.__version__, str)
    assert yugioh_rag.__version__

import json
from pathlib import Path
from typing import Any

import pytest

from yugioh_rag import cli
from yugioh_rag.ingestion.fetch import FetchError, FetchReport
from yugioh_rag.ingestion.pipeline import IngestStats, NoSourcesError


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("YUGIOH_RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("YUGIOH_RAG_REQUEST_DELAY", raising=False)
    return tmp_path / "data"


class FakeClient:
    def __enter__(self) -> "FakeClient":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def fake_fetch(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> dict[str, Any]:
    """Stub the network layer; record what the CLI asked for."""
    calls: dict[str, Any] = {"card_db": 0, "report": FetchReport(fetched=2, missing=1)}

    def fetch_card_db(client: object, raw_dir: Path, refresh: bool = False) -> Path:
        calls["card_db"] += 1
        calls["refresh"] = refresh
        path = raw_dir / "cards" / "cardinfo.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        cards = [{"name": f"Card {i}"} for i in range(30)]
        path.write_text(json.dumps({"data": cards}), encoding="utf-8")
        return path

    def fetch_rulings(client: object, names: list[str], raw_dir: Path, **kw: Any) -> FetchReport:
        calls["names"] = names
        calls["delay"] = kw["delay"]
        report: FetchReport = calls["report"]
        return report

    monkeypatch.setattr(cli, "make_client", lambda settings: FakeClient())
    monkeypatch.setattr(cli, "fetch_card_db", fetch_card_db)
    monkeypatch.setattr(cli, "fetch_rulings", fetch_rulings)
    return calls


def test_fetch_defaults_to_first_20_cards(
    fake_fetch: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["fetch"]) == 0
    assert fake_fetch["card_db"] == 1
    assert fake_fetch["names"] == [f"Card {i}" for i in range(20)]
    assert fake_fetch["delay"] == 1.0
    assert "fetched 2, cached 0, missing 1, failed 0" in capsys.readouterr().out


def test_fetch_limit_zero_fetches_no_rulings(fake_fetch: dict[str, Any]) -> None:
    assert cli.main(["fetch", "--limit", "0"]) == 0
    assert fake_fetch["names"] == []


def test_fetch_returns_1_when_any_card_failed(
    fake_fetch: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_fetch["report"] = FetchReport(fetched=1, failed=["Bad Card"])
    assert cli.main(["fetch", "--refresh"]) == 1
    assert fake_fetch["refresh"] is True
    assert "failed: Bad Card" in capsys.readouterr().out


def test_fetch_returns_1_when_card_db_download_fails(
    fake_fetch: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> Path:
        raise FetchError("HTTP 503")

    monkeypatch.setattr(cli, "fetch_card_db", boom)
    assert cli.main(["fetch"]) == 1


def test_fetch_with_cards_file_and_skip_cards(fake_fetch: dict[str, Any], tmp_path: Path) -> None:
    cards = tmp_path / "cards.txt"
    cards.write_text("Ash Blossom & Joyous Spring\n# comment\nCalled by the Grave\n", "utf-8")
    assert cli.main(["fetch", "--cards", str(cards), "--skip-cards"]) == 0
    assert fake_fetch["card_db"] == 0
    assert fake_fetch["names"] == ["Ash Blossom & Joyous Spring", "Called by the Grave"]


def test_skip_cards_without_card_list_is_an_argument_error(fake_fetch: dict[str, Any]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--skip-cards"])
    assert exc.value.code == 2


@pytest.mark.parametrize("content", [None, "", "# only a comment\n\n"])
def test_missing_or_empty_cards_file_is_an_argument_error(
    fake_fetch: dict[str, Any], tmp_path: Path, content: str | None
) -> None:
    cards = tmp_path / "cards.txt"
    if content is not None:
        cards.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--cards", str(cards)])
    assert exc.value.code == 2


def test_negative_limit_is_an_argument_error(fake_fetch: dict[str, Any]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--limit", "-1"])
    assert exc.value.code == 2


@pytest.fixture
def fake_all_rulings(fake_fetch: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub fetch_all_rulings on top of fake_fetch; fetch_rulings must not be called."""
    calls: dict[str, Any] = {
        "count": 0,
        "report": FetchReport(fetched=3, cached=4, missing=1, listed=8),
    }

    def fetch_all_rulings(client: object, raw_dir: Path, **kw: Any) -> FetchReport:
        calls["count"] += 1
        calls.update(kw)
        if isinstance(calls["report"], Exception):
            raise calls["report"]
        report: FetchReport = calls["report"]
        return report

    def no_per_card(*args: Any, **kw: Any) -> FetchReport:
        raise AssertionError("fetch_rulings should not run with --all-rulings")

    monkeypatch.setattr(cli, "fetch_all_rulings", fetch_all_rulings)
    monkeypatch.setattr(cli, "fetch_rulings", no_per_card)
    return calls


def test_all_rulings_calls_batch_fetch_and_prints_summary(
    fake_all_rulings: dict[str, Any], fake_fetch: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["fetch", "--all-rulings", "--refresh"]) == 0
    assert fake_all_rulings["count"] == 1
    assert fake_all_rulings["refresh"] is True
    assert fake_all_rulings["delay"] == 1.0
    assert fake_fetch["card_db"] == 1
    out = capsys.readouterr().out
    assert "Rulings: listed 8, fetched 3, cached 4, missing 1, failed 0" in out


def test_all_rulings_with_skip_cards_needs_no_card_db(
    fake_all_rulings: dict[str, Any], fake_fetch: dict[str, Any], data_dir: Path
) -> None:
    assert not (data_dir / "raw" / "cards" / "cardinfo.json").exists()
    assert cli.main(["fetch", "--all-rulings", "--skip-cards"]) == 0
    assert fake_fetch["card_db"] == 0
    assert fake_all_rulings["count"] == 1


def test_all_rulings_returns_1_and_lists_failed_cards(
    fake_all_rulings: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_all_rulings["report"] = FetchReport(fetched=1, failed=["Bad Card"], listed=2)
    assert cli.main(["fetch", "--all-rulings", "--skip-cards"]) == 1
    out = capsys.readouterr().out
    assert "listed 2, fetched 1, cached 0, missing 0, failed 1" in out
    assert "  failed: Bad Card" in out


def test_all_rulings_listing_failure_exits_1_with_message(
    fake_all_rulings: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_all_rulings["report"] = FetchError("HTTP 500 from api")
    assert cli.main(["fetch", "--all-rulings", "--skip-cards"]) == 1
    assert "Could not list rulings pages: HTTP 500 from api" in capsys.readouterr().err


@pytest.mark.parametrize("other", [["--cards", "cards.txt"], ["--limit", "5"]])
def test_all_rulings_with_cards_or_limit_is_an_argument_error(
    fake_all_rulings: dict[str, Any], other: list[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--all-rulings", *other])
    assert exc.value.code == 2
    assert fake_all_rulings["count"] == 0


def test_cards_with_limit_is_an_argument_error(fake_fetch: dict[str, Any], tmp_path: Path) -> None:
    cards = tmp_path / "cards.txt"
    cards.write_text("Ash Blossom & Joyous Spring\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--cards", str(cards), "--limit", "5"])
    assert exc.value.code == 2


def test_no_command_is_an_argument_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


def test_ingest_prints_counts_and_uses_default_paths(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Path | str | None] = {}

    def fake_ingest(
        raw_dir: Path,
        out_path: Path,
        rulebook_path: Path | None = None,
        rulebook_edition: str | None = None,
    ) -> IngestStats:
        seen.update(raw=raw_dir, out=out_path, rulebook=rulebook_path, edition=rulebook_edition)
        return IngestStats(4, 3, 2, ["bad.json"], rulebook_edition="10")

    monkeypatch.setattr(cli, "run_ingest", fake_ingest)
    assert cli.main(["ingest"]) == 0
    assert seen == {
        "raw": data_dir / "raw",
        "out": data_dir / "processed" / "chunks.jsonl",
        "rulebook": data_dir / "raw" / "rulebook.pdf",
        "edition": None,
    }
    out = capsys.readouterr().out
    assert "rulebook: 4 (edition 10)" in out
    assert "card_text: 3" in out and "card_rulings: 2" in out
    assert "bad.json" in out
    assert "chunks.jsonl" in out


def test_ingest_custom_paths(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Path | str | None] = {}

    def fake_ingest(
        raw_dir: Path,
        out_path: Path,
        rulebook_path: Path | None = None,
        rulebook_edition: str | None = None,
    ) -> IngestStats:
        seen.update(out=out_path, rulebook=rulebook_path, edition=rulebook_edition)
        return IngestStats(1, 0, 0, [])

    monkeypatch.setattr(cli, "run_ingest", fake_ingest)
    argv = ["ingest", "--rulebook", "rb.pdf", "--out", "o.jsonl", "--rulebook-edition", "9"]
    assert cli.main(argv) == 0
    assert seen == {"out": Path("o.jsonl"), "rulebook": Path("rb.pdf"), "edition": "9"}


def test_ingest_returns_1_when_no_sources(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ingest(*args: object, **kwargs: object) -> IngestStats:
        raise NoSourcesError("nothing here")

    monkeypatch.setattr(cli, "run_ingest", fake_ingest)
    assert cli.main(["ingest"]) == 1
    assert "nothing here" in capsys.readouterr().err


def test_invalid_env_setting_is_an_argument_error(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_REQUEST_DELAY", "soon")
    with pytest.raises(SystemExit) as exc:
        cli.main(["ingest"])
    assert exc.value.code == 2

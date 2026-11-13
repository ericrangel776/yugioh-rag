"""Command-line entry point: `yugioh-rag fetch` and `yugioh-rag ingest`."""

import argparse
import logging
import sys
from pathlib import Path

from yugioh_rag.config import Settings, load_settings
from yugioh_rag.ingestion.fetch import (
    FetchError,
    cardinfo_path,
    fetch_card_db,
    fetch_rulings,
    make_client,
    select_card_names,
)
from yugioh_rag.ingestion.pipeline import NoSourcesError, run_ingest


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yugioh-rag", description="Yu-Gi-Oh rules assistant: data ingestion tools."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="Download card text and card rulings (network).")
    fetch.add_argument(
        "--limit",
        type=_non_negative_int,
        default=20,
        help="Fetch rulings for the first N cards (default 20).",
    )
    fetch.add_argument("--cards", type=Path, help="File with one card name per line.")
    fetch.add_argument("--refresh", action="store_true", help="Re-download cached files.")
    fetch.add_argument(
        "--skip-cards", action="store_true", help="Do not download the card database."
    )

    ingest = sub.add_parser("ingest", help="Build chunks.jsonl from downloaded data (offline).")
    ingest.add_argument(
        "--rulebook", type=Path, help="Rulebook PDF (default <data_dir>/raw/rulebook.pdf)."
    )
    ingest.add_argument(
        "--rulebook-edition",
        help="Rulebook edition, e.g. 10 (default: read from the PDF cover or title).",
    )
    ingest.add_argument(
        "--out", type=Path, help="Output file (default <data_dir>/processed/chunks.jsonl)."
    )
    return parser


def _cmd_fetch(
    args: argparse.Namespace, settings: Settings, parser: argparse.ArgumentParser
) -> int:
    raw_dir = settings.data_dir / "raw"
    cards_file: Path | None = args.cards
    if cards_file is not None:
        if not cards_file.is_file():
            parser.error(f"--cards file not found: {cards_file}")
        if not select_card_names(cardinfo_path(raw_dir), None, cards_file):
            parser.error(f"--cards file has no card names: {cards_file}")
    elif args.skip_cards and not cardinfo_path(raw_dir).exists():
        parser.error(
            "--skip-cards needs a card list: pass --cards or fetch the card database first"
        )

    with make_client(settings) as client:
        if not args.skip_cards:
            try:
                path = fetch_card_db(client, raw_dir, refresh=args.refresh)
            except FetchError as exc:
                print(f"Could not download the card database: {exc}", file=sys.stderr)
                return 1
            print(f"Card database: {path}")
        names = select_card_names(cardinfo_path(raw_dir), args.limit, cards_file)
        report = fetch_rulings(
            client, names, raw_dir, refresh=args.refresh, delay=settings.request_delay_seconds
        )

    print(
        f"Rulings: fetched {report.fetched}, cached {report.cached}, "
        f"missing {report.missing}, failed {len(report.failed)}"
    )
    for name in report.failed:
        print(f"  failed: {name}")
    return 1 if report.failed else 0


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    raw_dir = settings.data_dir / "raw"
    rulebook: Path = args.rulebook or raw_dir / "rulebook.pdf"
    out: Path = args.out or settings.data_dir / "processed" / "chunks.jsonl"
    try:
        stats = run_ingest(
            raw_dir, out, rulebook_path=rulebook, rulebook_edition=args.rulebook_edition
        )
    except NoSourcesError as exc:
        print(f"Nothing to ingest: {exc}", file=sys.stderr)
        return 1
    edition = f" (edition {stats.rulebook_edition})" if stats.rulebook_edition else ""
    print(f"rulebook: {stats.rulebook}{edition}")
    print(f"card_text: {stats.card_text}")
    print(f"card_rulings: {stats.card_rulings}")
    for path in stats.skipped_files:
        print(f"skipped (malformed): {path}")
    print(f"Wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise
    # pypdf warns about missing optional fontTools and about rotated text, which the
    # rulebook loader handles itself; both are noise for the rulebook.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        settings = load_settings()
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "fetch":
        return _cmd_fetch(args, settings, parser)
    return _cmd_ingest(args, settings)


if __name__ == "__main__":
    sys.exit(main())

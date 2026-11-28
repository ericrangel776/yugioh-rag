"""Command-line entry point: `yugioh-rag fetch`, `ingest`, `index`, and `search`."""

import argparse
import io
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
from yugioh_rag.ingestion.models import SOURCES, Source
from yugioh_rag.ingestion.pipeline import NoSourcesError, run_ingest
from yugioh_rag.retrieval.embed import EmbedderError, FastEmbedder
from yugioh_rag.retrieval.index import IndexNotFoundError, build_index, load_chunks
from yugioh_rag.retrieval.search import Hit, IndexMismatchError, Retriever

SNIPPET_CHARS = 240


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yugioh-rag", description="Yu-Gi-Oh rules assistant: data ingestion and search tools."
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

    index = sub.add_parser("index", help="Embed chunks into the local search index.")
    index.add_argument(
        "--chunks", type=Path, help="Chunks file (default <data_dir>/processed/chunks.jsonl)."
    )
    index.add_argument("--rebuild", action="store_true", help="Rebuild the index from scratch.")

    search = sub.add_parser("search", help="Search the index (hybrid BM25 + vector).")
    search.add_argument("query", metavar="QUERY", help="The question or keywords to search for.")
    search.add_argument("--k", type=_positive_int, default=4, help="Hits per source (default 4).")
    search.add_argument(
        "--source",
        action="append",
        choices=SOURCES,
        help="Only search this source (repeatable; default all).",
    )
    search.add_argument("--full", action="store_true", help="Print the whole text of each hit.")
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


def _chunks_path(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "chunks.jsonl"


def _embedder(settings: Settings) -> FastEmbedder:
    return FastEmbedder(settings.embed_model, settings.data_dir / "models")


def _cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    chunks_path: Path = args.chunks or _chunks_path(settings)
    index_dir = settings.data_dir / "index"
    try:
        chunks = load_chunks(chunks_path)
    except FileNotFoundError:
        print(f"No chunks at {chunks_path}: run `yugioh-rag ingest` first.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid chunks file: {exc}. Re-run `yugioh-rag ingest`.", file=sys.stderr)
        return 1
    if not chunks:
        print(
            f"No chunks to index in {chunks_path}: run `yugioh-rag ingest` first.",
            file=sys.stderr,
        )
        return 1
    embedder = _embedder(settings)
    try:
        stats = build_index(chunks, embedder, index_dir, rebuild=args.rebuild)
    except EmbedderError as exc:
        print(f"Embedding failed: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid chunks: {exc}. Re-run `yugioh-rag ingest`.", file=sys.stderr)
        return 1
    print(
        f"added {stats.added} / updated {stats.updated} / "
        f"deleted {stats.deleted} / unchanged {stats.unchanged}"
    )
    print(f"rebuilt: {'yes' if stats.rebuilt else 'no'}")
    print(f"model: {embedder.model_name}")
    print(f"index: {index_dir}")
    return 0


def _newest_mtime(path: Path) -> float:
    """The index dir's own mtime, or a newer one from the files Chroma writes inside it."""
    times = [path.stat().st_mtime]
    times.extend(child.stat().st_mtime for child in path.iterdir())
    return max(times)


def _format_hit(number: int, hit: Hit, full: bool) -> list[str]:
    chunk = hit.chunk
    pages = []
    if chunk.metadata.get("page"):
        pages.append(f"page {chunk.metadata['page']}")
    if chunk.metadata.get("printed_page"):
        pages.append(f"printed {chunk.metadata['printed_page']}")
    where = f" ({', '.join(pages)})" if pages else ""
    vec = f"#{hit.vector_rank}" if hit.vector_rank is not None else "-"
    bm25 = f"#{hit.bm25_rank}" if hit.bm25_rank is not None else "-"
    lines = [
        f"{number}. [{chunk.source}] {chunk.title}{where}  "
        f"rrf {hit.score:.4f}  vec {vec}  bm25 {bm25}"
    ]
    if full:
        lines.extend(f"   {line}" for line in chunk.text.splitlines())
    else:
        one_line = " ".join(chunk.text.split())
        if len(one_line) > SNIPPET_CHARS:
            one_line = one_line[:SNIPPET_CHARS].rstrip() + "…"
        lines.append(f"   {one_line}")
    if chunk.metadata.get("url"):
        lines.append(f"   {chunk.metadata['url']}")
    return lines


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    index_dir = settings.data_dir / "index"
    chunks_path = _chunks_path(settings)
    if index_dir.is_dir() and chunks_path.is_file():
        if chunks_path.stat().st_mtime > _newest_mtime(index_dir):
            print(
                f"Warning: {chunks_path} is newer than the index; it may be stale. "
                "Run `yugioh-rag index`.",
                file=sys.stderr,
            )
    sources: list[Source] | None = args.source
    try:
        retriever = Retriever(index_dir, _embedder(settings))
        hits = retriever.search(args.query, per_source=args.k, sources=sources)
    except IndexNotFoundError:
        print(f"No index at {index_dir}: run `yugioh-rag index` first.", file=sys.stderr)
        return 1
    except (IndexMismatchError, EmbedderError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not hits:
        print("No results.")
        return 0
    # Windows consoles and pipes often use cp1252; chunk text (e.g. PDF glyphs) may not fit.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    for number, hit in enumerate(hits, start=1):
        print("\n".join(_format_hit(number, hit, args.full)))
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
    if args.command == "index":
        return _cmd_index(args, settings)
    if args.command == "search":
        if not args.query.strip():
            parser.error("QUERY must not be blank")
        return _cmd_search(args, settings)
    return _cmd_ingest(args, settings)


if __name__ == "__main__":
    sys.exit(main())

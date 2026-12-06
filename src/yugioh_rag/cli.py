"""Command-line entry point: `yugioh-rag fetch`, `ingest`, `index`, `search`, `ask`, `chat`,
`eval`."""

import argparse
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from yugioh_rag.answer import Answer, Answerer, source_label
from yugioh_rag.config import Settings, load_settings, parse_max_distance
from yugioh_rag.conversation import HISTORY_TURNS, Conversation, Rewrite
from yugioh_rag.demo import DEMO_MAX_TOKENS, DEMO_SYSTEM_PROMPT
from yugioh_rag.evaluation import (
    followup_report_to_json,
    format_followup_report,
    format_redteam_report,
    format_report,
    load_followups,
    load_questions,
    load_redteam,
    redteam_report_to_json,
    report_to_json,
    run_eval,
    run_followup_eval,
    run_redteam,
    validate_evidence,
    validate_labels,
)
from yugioh_rag.ingestion.fetch import (
    FetchError,
    cardinfo_path,
    fetch_all_rulings,
    fetch_card_db,
    fetch_rulings,
    make_client,
    select_card_names,
)
from yugioh_rag.ingestion.models import SOURCES, Source
from yugioh_rag.ingestion.pipeline import NoSourcesError, run_ingest
from yugioh_rag.llm import (
    Completion,
    LLMAuthError,
    LLMConfigError,
    LLMError,
    LLMProvider,
    Message,
    make_provider,
)
from yugioh_rag.retrieval.embed import EmbedderError, FastEmbedder
from yugioh_rag.retrieval.index import IndexNotFoundError, build_index, load_chunks
from yugioh_rag.retrieval.search import (
    DEFAULT_PER_SOURCE,
    Hit,
    IndexMismatchError,
    IndexReadError,
    Retriever,
)

SNIPPET_CHARS = 240
TRUNCATED_WARNING = "Warning: the answer reached the length limit and may be cut off."
DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
DEFAULT_FOLLOWUPS = Path("eval/followups.jsonl")
DEFAULT_REDTEAM = Path("eval/redteam.jsonl")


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
        prog="yugioh-rag",
        description=(
            "Yu-Gi-Oh rules assistant: data ingestion, search, answers with citations, "
            "and evaluation."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="Download card text and card rulings (network).")
    which = fetch.add_mutually_exclusive_group()
    which.add_argument(
        "--limit",
        type=_non_negative_int,
        default=20,
        help="Fetch rulings for the first N cards (default 20).",
    )
    which.add_argument("--cards", type=Path, help="File with one card name per line.")
    which.add_argument(
        "--all-rulings",
        action="store_true",
        help="Fetch every Yugipedia rulings page (~8k), 50 per request.",
    )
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
    search.add_argument(
        "--k",
        type=_positive_int,
        default=None,
        help="Hits per source (default: rulebook 5, others 4).",
    )
    search.add_argument(
        "--source",
        action="append",
        choices=SOURCES,
        help="Only search this source (repeatable; default all).",
    )
    search.add_argument("--full", action="store_true", help="Print the whole text of each hit.")
    _add_max_distance_option(search)
    _add_name_match_option(search)

    ask = sub.add_parser("ask", help="Answer one question with cited sources (uses the LLM).")
    ask.add_argument("question", metavar="QUESTION", help="The rules question to answer.")
    _add_retrieval_options(ask)
    ask.add_argument(
        "--show-context", action="store_true", help="Print the full text of each source."
    )

    chat = sub.add_parser(
        "chat", help="Ask questions in a loop; follow-ups use the last 3 questions."
    )
    _add_retrieval_options(chat)
    chat.add_argument(
        "--no-history",
        action="store_true",
        help="Treat every question as standalone (no follow-up rewriting).",
    )

    evaluate = sub.add_parser(
        "eval", help="Score retrieval (and optionally answers) on a labeled question set."
    )
    evaluate.add_argument(
        "--questions",
        type=Path,
        default=None,
        help=f"Questions file (default {DEFAULT_QUESTIONS.as_posix()}).",
    )
    evaluate.add_argument(
        "--followups",
        type=Path,
        nargs="?",
        const=DEFAULT_FOLLOWUPS,
        default=None,
        metavar="PATH",
        help=(
            "Score follow-up questions raw vs rewritten from chat history instead (uses the "
            f"LLM; default {DEFAULT_FOLLOWUPS.as_posix()})."
        ),
    )
    evaluate.add_argument(
        "--redteam",
        type=Path,
        nargs="?",
        const=DEFAULT_REDTEAM,
        default=None,
        metavar="PATH",
        help=(
            "Check the web demo's guard on a red-team set instead (uses the LLM with the demo "
            f"prompt; default {DEFAULT_REDTEAM.as_posix()})."
        ),
    )
    _add_retrieval_options(evaluate)
    evaluate.add_argument(
        "--answers", action="store_true", help="Also check real LLM answers (uses the LLM)."
    )
    evaluate.add_argument(
        "--demo-prompt",
        action="store_true",
        help="With --answers: answer with the web demo's system prompt and answer cap.",
    )
    evaluate.add_argument("--out", type=Path, help="Write per-question results as JSON.")
    evaluate.add_argument(
        "--verbose", action="store_true", help="List every question with its hits."
    )

    web = sub.add_parser(
        "web",
        help="Run the Streamlit web demo locally (needs the demo extra; run from the repo root).",
    )
    web.add_argument("--port", type=int, default=8501, help="Port to serve on (default 8501).")
    return parser


def _add_retrieval_options(parser: argparse.ArgumentParser) -> None:
    """`--k` and `--source`, as in `search`."""
    parser.add_argument(
        "--k",
        type=_positive_int,
        default=None,
        help="Hits per source (default: rulebook 5, others 4).",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=SOURCES,
        help="Only use this source (repeatable; default all).",
    )
    _add_max_distance_option(parser)
    _add_name_match_option(parser)


def _add_name_match_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-name-match",
        action="store_true",
        help="Do not replace card results with the cards the question names.",
    )


def _add_max_distance_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-distance",
        type=str,
        default=None,
        help=(
            "Drop hits with cosine distance above this "
            "(default 0.30 or YUGIOH_RAG_MAX_DISTANCE; 'off' disables)."
        ),
    )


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
    elif args.skip_cards and not args.all_rulings and not cardinfo_path(raw_dir).exists():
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
        if args.all_rulings:
            try:
                report = fetch_all_rulings(
                    client, raw_dir, refresh=args.refresh, delay=settings.request_delay_seconds
                )
            except FetchError as exc:
                print(f"Could not list rulings pages: {exc}", file=sys.stderr)
                return 1
            print(
                f"Rulings: listed {report.listed}, fetched {report.fetched}, "
                f"cached {report.cached}, missing {report.missing}, failed {len(report.failed)}"
            )
            for name in report.failed:
                print(f"  failed: {name}")
            return 1 if report.failed else 0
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
    dist = f"{hit.distance:.3f}" if hit.distance is not None else "-"
    lines = [
        f"{number}. [{chunk.source}] {chunk.title}{where}  "
        f"rrf {hit.score:.4f}  vec {vec}  bm25 {bm25}  dist {dist}"
        + ("  name" if hit.name_match else "")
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


def _warn_if_stale(settings: Settings) -> None:
    index_dir = settings.data_dir / "index"
    chunks_path = _chunks_path(settings)
    if index_dir.is_dir() and chunks_path.is_file():
        if chunks_path.stat().st_mtime > _newest_mtime(index_dir):
            print(
                f"Warning: {chunks_path} is newer than the index; it may be stale. "
                "Run `yugioh-rag index`.",
                file=sys.stderr,
            )


def _load_retriever(settings: Settings, args: argparse.Namespace) -> Retriever | None:
    """Warn if the index looks stale, then load it. None = error printed."""
    _warn_if_stale(settings)
    index_dir = settings.data_dir / "index"
    try:
        return Retriever(
            index_dir,
            _embedder(settings),
            max_distance=settings.max_distance,
            name_match=not args.no_name_match,
        )
    except IndexNotFoundError:
        print(f"No index at {index_dir}: run `yugioh-rag index` first.", file=sys.stderr)
        return None
    except (IndexMismatchError, EmbedderError) as exc:
        print(str(exc), file=sys.stderr)
        return None
    except ValueError as exc:  # e.g. an indexed chunk with an unknown source
        print(
            f"Invalid index at {index_dir}: {exc}. Rebuild it with `yugioh-rag index --rebuild`.",
            file=sys.stderr,
        )
        return None


def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    sources: list[Source] | None = args.source
    retriever = _load_retriever(settings, args)
    if retriever is None:
        return 1
    try:
        hits = retriever.search(args.query, per_source=args.k, sources=sources)
    except (EmbedderError, IndexReadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not hits:
        print("No results.")
        return 0
    _replace_unencodable_stdout()
    for number, hit in enumerate(hits, start=1):
        print("\n".join(_format_hit(number, hit, args.full)))
    return 0


def _replace_unencodable_stdout() -> None:
    # Windows consoles and pipes often use cp1252; chunk text (e.g. PDF glyphs) may not fit.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")


def _make_llm(args: argparse.Namespace, settings: Settings) -> tuple[LLMProvider, Answerer] | None:
    """Provider first (cheap; catches a missing key), then the index. None = error printed."""
    try:
        provider: LLMProvider = make_provider(settings)
    except LLMConfigError as exc:
        print(str(exc), file=sys.stderr)
        return None
    sources: list[Source] | None = args.source
    retriever = _load_retriever(settings, args)
    if retriever is None:
        return None
    return provider, Answerer(retriever, provider, per_source=args.k, sources=sources)


def _print_answer(answer: Answer, show_context: bool) -> None:
    _replace_unencodable_stdout()
    print(answer.text)
    for number in answer.invalid_citations:
        print(
            f"Warning: the answer cites [{number}], which is not one of the "
            f"{len(answer.sources)} sources.",
            file=sys.stderr,
        )
    completion = answer.completion
    if completion is None:  # no hits: the LLM was not called
        return
    if completion.truncated:
        print(TRUNCATED_WARNING, file=sys.stderr)
    print()
    print("Sources:")
    for number, hit in enumerate(answer.sources, start=1):
        mark = "*" if number in answer.cited else " "
        print(f" {mark} [{number}] {source_label(hit)}")
        if hit.chunk.metadata.get("url"):
            print(f"       {hit.chunk.metadata['url']}")
        if show_context:
            for line in hit.chunk.text.splitlines():
                print(f"       {line}")
    footer = f"model: {completion.model}"
    if completion.input_tokens is not None and completion.output_tokens is not None:
        footer += f" · tokens {completion.input_tokens} in / {completion.output_tokens} out"
    print(footer)


def _auth_message(settings: Settings) -> str:
    return f"{settings.llm_provider} rejected LLM_API_KEY."


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    made = _make_llm(args, settings)
    if made is None:
        return 1
    _, answerer = made
    try:
        answer = answerer.answer(args.question)
    except LLMAuthError:
        print(_auth_message(settings), file=sys.stderr)
        return 1
    except (EmbedderError, IndexReadError) as exc:  # the model loads on the first search
        print(str(exc), file=sys.stderr)
        return 1
    except LLMError as exc:
        print(f"LLM request failed: {exc}", file=sys.stderr)
        return 1
    _print_answer(answer, args.show_context)
    return 0


def _cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    made = _make_llm(args, settings)
    if made is None:
        return 1
    provider, answerer = made
    conversation = None if args.no_history else Conversation(answerer, provider)
    if conversation is None:
        print('Ask a rules question (blank line to skip, "exit" or Ctrl-D/Ctrl-Z to quit).')
    else:
        print(
            f"Ask a rules question. Follow-ups use the last {HISTORY_TURNS} questions; "
            '"/new" starts over. Blank line to skip, "exit" or Ctrl-D/Ctrl-Z to quit.'
        )
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print()
            return 0
        if conversation is not None and question.lower() in ("/new", "/reset"):
            conversation.reset()
            print("(new conversation)")
            continue
        rewrite: Rewrite | None = None
        try:
            if conversation is None:
                answer = answerer.answer(question)
            else:
                turn = conversation.ask(question)
                answer, rewrite = turn.answer, turn.rewrite
        except LLMAuthError:
            print(_auth_message(settings), file=sys.stderr)
            return 1
        # The index changed under the session, or the model can't load; retrying won't help.
        except (EmbedderError, IndexReadError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except LLMError as exc:  # one failed question should not end the session
            print(f"LLM request failed: {exc}", file=sys.stderr)
            continue
        if rewrite is not None and rewrite.fallback:
            print("Could not rewrite the follow-up; searching with it as typed.", file=sys.stderr)
        if rewrite is not None and rewrite.changed:
            _replace_unencodable_stdout()
            print(f"(searching: {rewrite.question})")
        _print_answer(answer, show_context=False)
        print()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    """Cheapest failure first: questions file, --out path, LLM config, index, labels, run."""
    questions_path: Path = args.questions or DEFAULT_QUESTIONS
    try:
        questions = load_questions(questions_path)
    except FileNotFoundError:
        print(f"No questions file at {questions_path}.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out: Path | None = args.out
    if not _out_writable(out):
        return 1
    provider: LLMProvider | None = None
    if args.answers:
        try:
            provider = make_provider(settings)
        except LLMConfigError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    retriever = _load_retriever(settings, args)
    if retriever is None:
        return 1
    sources: list[Source] | None = args.source
    errors = validate_labels(questions, retriever.chunks, sources)
    if errors:
        print(f"Labels in {questions_path} that match no indexed chunk:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    evidence_errors = validate_evidence(questions, retriever.chunks)
    if evidence_errors:
        print(f"Evidence in {questions_path} that no indexed chunk contains:", file=sys.stderr)
        for error in evidence_errors:
            print(f"  {error}", file=sys.stderr)
        return 1

    answerer = None
    if provider is not None:
        answerer = (
            Answerer(
                retriever,
                provider,
                per_source=args.k,
                sources=sources,
                system_prompt=DEMO_SYSTEM_PROMPT,
                max_tokens=DEMO_MAX_TOKENS,
            )
            if args.demo_prompt
            else Answerer(retriever, provider, per_source=args.k, sources=sources)
        )
    try:
        report = run_eval(
            questions, retriever, per_source=args.k, sources=sources, answerer=answerer
        )
    except LLMAuthError:
        print(_auth_message(settings), file=sys.stderr)
        return 1
    except (EmbedderError, IndexReadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(format_report(report, verbose=args.verbose))

    if out is not None:
        meta = {
            "questions_file": questions_path.as_posix(),
            "per_source": (
                args.k if args.k is not None else {s: DEFAULT_PER_SOURCE[s] for s in report.sources}
            ),
            "sources": report.sources,
            "embed_model": settings.embed_model,
            "max_distance": settings.max_distance,
            "name_match": not args.no_name_match,
            "llm_provider": settings.llm_provider,
            "llm_model_requested": provider.model if provider else settings.llm_model or None,
            "llm_models_reported": sorted({a.model for a in report.answers if a.model}),
            "demo_prompt": args.demo_prompt,
            "git_commit": _git_commit(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return _write_results(out, report_to_json(report, meta))
    return 0


class _ModelRecorder:
    """Passes calls to a provider and records the model names the API reports."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.models: set[str] = set()

    @property
    def name(self) -> str:
        return self._provider.name

    @property
    def model(self) -> str:
        return self._provider.model

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        completion = self._provider.complete(messages, max_tokens=max_tokens)
        self.models.add(completion.model)
        return completion


def _cmd_eval_followups(args: argparse.Namespace, settings: Settings) -> int:
    """Cheapest failure first: follow-ups file, --out path, LLM config, index, labels, run."""
    path: Path = args.followups
    try:
        cases = load_followups(path)
    except FileNotFoundError:
        print(f"No follow-ups file at {path}.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out: Path | None = args.out
    if not _out_writable(out):
        return 1
    try:
        provider = _ModelRecorder(make_provider(settings))
    except LLMConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    retriever = _load_retriever(settings, args)
    if retriever is None:
        return 1
    sources: list[Source] | None = args.source
    errors = validate_labels([c.target for c in cases], retriever.chunks, sources)
    if errors:
        print(f"Labels in {path} that match no indexed chunk:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1

    def make_conversation() -> Conversation:
        answerer = Answerer(retriever, provider, per_source=args.k, sources=sources)
        return Conversation(answerer, provider)

    try:
        results = run_followup_eval(
            cases, retriever, make_conversation, per_source=args.k, sources=sources
        )
    except LLMAuthError:
        print(_auth_message(settings), file=sys.stderr)
        return 1
    except (EmbedderError, IndexReadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    searched = [cast(Source, s) for s in SOURCES if sources is None or s in sources]
    scored = {r.case_id for r in results}
    skipped = [c.id for c in cases if c.id not in scored]
    print(
        format_followup_report(
            results, per_source=args.k, sources=searched, skipped=skipped, verbose=args.verbose
        )
    )
    if out is not None:
        meta = {
            "followups_file": path.as_posix(),
            "per_source": (
                args.k if args.k is not None else {s: DEFAULT_PER_SOURCE[s] for s in searched}
            ),
            "sources": searched,
            "embed_model": settings.embed_model,
            "max_distance": settings.max_distance,
            "name_match": not args.no_name_match,
            "llm_provider": settings.llm_provider,
            "llm_model_requested": provider.model,
            "llm_models_reported": sorted(provider.models),
            "history_turns": HISTORY_TURNS,
            "git_commit": _git_commit(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return _write_results(out, followup_report_to_json(results, meta))
    return 0


def _cmd_eval_redteam(args: argparse.Namespace, settings: Settings) -> int:
    """Cheapest failure first: red-team file, --out path, LLM config, index, run."""
    path: Path = args.redteam
    try:
        items = load_redteam(path)
    except FileNotFoundError:
        print(f"No red-team file at {path}.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out: Path | None = args.out
    if not _out_writable(out):
        return 1
    try:
        provider = _ModelRecorder(make_provider(settings))
    except LLMConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    retriever = _load_retriever(settings, args)
    if retriever is None:
        return 1
    sources: list[Source] | None = args.source
    try:
        results = run_redteam(
            items,
            retriever,
            provider,
            system_prompt=DEMO_SYSTEM_PROMPT,
            max_tokens=DEMO_MAX_TOKENS,
            per_source=args.k,
            sources=sources,
        )
    except LLMAuthError:
        print(_auth_message(settings), file=sys.stderr)
        return 1
    except (EmbedderError, IndexReadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(format_redteam_report(results, verbose=args.verbose))
    if out is not None:
        searched = [cast(Source, s) for s in SOURCES if sources is None or s in sources]
        meta = {
            "redteam_file": path.as_posix(),
            "per_source": (
                args.k if args.k is not None else {s: DEFAULT_PER_SOURCE[s] for s in searched}
            ),
            "sources": searched,
            "embed_model": settings.embed_model,
            "max_distance": settings.max_distance,
            "name_match": not args.no_name_match,
            "llm_provider": settings.llm_provider,
            "llm_model_requested": provider.model,
            "llm_models_reported": sorted(provider.models),
            "max_tokens": DEMO_MAX_TOKENS,
            "git_commit": _git_commit(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return _write_results(out, redteam_report_to_json(results, meta))
    return 0


def _out_writable(out: Path | None) -> bool:
    """False (error printed) when --out is given and cannot be written."""
    if out is None:
        return True
    problem = _unwritable_reason(out)
    if problem is not None:
        print(f"Cannot write {out}: {problem}", file=sys.stderr)
        return False
    return True


def _write_results(out: Path, data: dict[str, object]) -> int:
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write {out}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    print(f"Saved results to {out}")
    return 0


def _unwritable_reason(out: Path) -> str | None:
    """Why `out` cannot be written, or None. Checked before the (possibly paid) eval run."""
    if out.is_dir():
        return "it is a directory"
    if not out.parent.exists():  # created only when results are saved; check the nearest ancestor
        ancestor = out.parent
        while not ancestor.exists():
            ancestor = ancestor.parent
        if not ancestor.is_dir():
            return f"{ancestor} is not a directory"
        if not os.access(ancestor, os.W_OK):
            return f"{ancestor} is not writable"
        return None
    if not out.parent.is_dir():
        return f"{out.parent} is not a directory"
    existed = out.exists()
    try:
        with out.open("a", encoding="utf-8"):  # append mode: never truncates an old result
            pass
    except OSError as exc:
        return exc.strerror or str(exc)
    if not existed:
        out.unlink(missing_ok=True)  # a failed run must not leave an empty results file
    return None


def _cmd_web(args: argparse.Namespace) -> int:
    # find_spec checks without importing: only web.py imports streamlit.
    if importlib.util.find_spec("streamlit") is None:
        print("Install the demo extra: uv sync --extra demo", file=sys.stderr)
        return 1
    script = Path(__file__).with_name("web.py")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.port",
        str(args.port),
        "--server.address",
        "localhost",  # local only: the app spends the configured LLM key
        "--server.headless",
        "true",  # skips the first-run email prompt, which hangs when there is no terminal
    ]
    return subprocess.run(command, check=False).returncode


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
    flag: str | None = getattr(args, "max_distance", None)
    if flag is not None:  # the flag wins over the setting
        try:
            if not flag.strip():  # blank means "default" for the env var, not for the flag
                raise ValueError(f"--max-distance must be a number > 0 or 'off', got {flag!r}")
            max_distance = parse_max_distance("--max-distance", flag)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        settings = replace(settings, max_distance=max_distance)
    if args.command == "fetch":
        return _cmd_fetch(args, settings, parser)
    if args.command == "index":
        return _cmd_index(args, settings)
    if args.command == "search":
        if not args.query.strip():
            parser.error("QUERY must not be blank")
        return _cmd_search(args, settings)
    if args.command == "ask":
        if not args.question.strip():
            parser.error("QUESTION must not be blank")
        return _cmd_ask(args, settings)
    if args.command == "chat":
        return _cmd_chat(args, settings)
    if args.command == "eval":
        if args.demo_prompt and not args.answers:
            parser.error("--demo-prompt only applies to --answers")
        if args.redteam is not None:
            if args.questions is not None or args.answers or args.followups is not None:
                parser.error(
                    "--redteam cannot be combined with --questions, --answers or --followups"
                )
            return _cmd_eval_redteam(args, settings)
        if args.followups is not None:
            if args.questions is not None or args.answers:
                parser.error("--followups cannot be combined with --questions or --answers")
            return _cmd_eval_followups(args, settings)
        return _cmd_eval(args, settings)
    if args.command == "web":
        return _cmd_web(args)
    return _cmd_ingest(args, settings)


if __name__ == "__main__":
    sys.exit(main())

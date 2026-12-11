#!/usr/bin/env python
"""Index The Rust Book, rustdoc JSON, or a Markdown directory into Pinecone.

Examples:
    uv run python scripts/ingest_docs.py book --fetch
    uv run python scripts/ingest_docs.py book --path data/raw/book --recreate
    uv run python scripts/ingest_docs.py rustdoc --path data/raw/serde.json --crate serde
    uv run python scripts/ingest_docs.py markdown --path ./notes --base-url https://example.com/docs/
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.ingestion.indexer import (  # noqa: E402
    EmbeddingProvider,
    Indexer,
    create_pinecone_client,
)
from app.ingestion.markdown_parser import (  # noqa: E402
    parse_markdown_file,
    parse_markdown_tree,
)
from app.ingestion.rustdoc_parser import parse_rustdoc_json  # noqa: E402
from app.models.schemas import DocumentChunk  # noqa: E402

logger = logging.getLogger("ingest")


def _clone_book(destination: Path, repo: str, update: bool) -> None:
    if not (destination / "src").is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning %s -> %s", repo, destination)
        subprocess.run(
            ["git", "clone", "--depth", "1", repo, str(destination)],
            check=True,
        )
    elif update:
        logger.info("Updating %s", destination)
        subprocess.run(["git", "-C", str(destination), "pull", "--ff-only"], check=True)
    else:
        logger.info("Using existing clone at %s (pass --update to pull)", destination)


def _print_summary(chunks: list[DocumentChunk]) -> None:
    by_type: dict[str, int] = {}
    for chunk in chunks:
        by_type[chunk.source_type] = by_type.get(chunk.source_type, 0) + 1
    logger.info("Parsed %s chunks: %s", len(chunks), by_type)
    if chunks:
        sample = chunks[0]
        logger.info("Sample citation: %s | %s", sample.title, sample.url)


def _index(chunks: list[DocumentChunk], *, recreate: bool, batch_size: int) -> None:
    settings = get_settings()
    client = create_pinecone_client(settings)
    embeddings = EmbeddingProvider(settings)
    indexer = Indexer(settings, client, embeddings)

    try:
        indexer.ensure_collection(recreate=recreate)
        before = indexer.count()
        indexed = indexer.upsert(chunks, delete_existing=True, batch_size=batch_size)
        after = indexer.count()
        logger.info(
            "Done. Upserted %s chunks into '%s' (%s -> %s vectors).",
            indexed,
            settings.pinecone_index,
            before,
            after,
        )
    finally:
        client.close()


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild the index")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-chars", type=int, default=1_400)
    parser.add_argument(
        "--dry-run", action="store_true", help="Parse only; do not write to Pinecone"
    )


def cmd_book(args: argparse.Namespace) -> int:
    destination = Path(args.path)
    if args.fetch or args.update:
        _clone_book(destination, args.repo, args.update)
    if not destination.exists():
        logger.error("Book path does not exist: %s (use --fetch)", destination)
        return 1

    chunks = parse_markdown_tree(
        destination,
        base_url=args.base_url,
        source_type="book",
        max_chars=args.max_chars,
        exclude=args.exclude,
    )
    _print_summary(chunks)
    if not args.dry_run:
        _index(chunks, recreate=args.recreate, batch_size=args.batch_size)
    return 0


def cmd_rustdoc(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        logger.error("rustdoc JSON not found: %s", path)
        return 1

    crate = args.crate or path.stem
    chunks = parse_rustdoc_json(
        path,
        crate=crate,
        version=args.version,
        base_url=args.base_url,
        max_chars=args.max_chars,
    )
    _print_summary(chunks)
    if not args.dry_run:
        _index(chunks, recreate=args.recreate, batch_size=args.batch_size)
    return 0


def cmd_markdown(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        logger.error("Markdown path does not exist: %s", path)
        return 1

    if path.is_file():
        chunks = parse_markdown_file(
            path,
            root=path.parent,
            base_url=args.base_url,
            source_type="markdown",
            max_chars=args.max_chars,
        )
    else:
        chunks = parse_markdown_tree(
            path,
            base_url=args.base_url,
            source_type="markdown",
            max_chars=args.max_chars,
            exclude=args.exclude,
        )
    _print_summary(chunks)
    if not args.dry_run:
        _index(chunks, recreate=args.recreate, batch_size=args.batch_size)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    book = subparsers.add_parser("book", help="Index The Rust Book")
    book.add_argument("--path", default="data/raw/book")
    book.add_argument("--repo", default="https://github.com/rust-lang/book.git")
    book.add_argument("--base-url", default="https://doc.rust-lang.org/book/")
    book.add_argument("--fetch", action="store_true", help="Clone the book if missing")
    book.add_argument("--update", action="store_true", help="Pull the existing clone")
    book.add_argument("--exclude", nargs="*", default=["theme", "target"])
    _add_common(book)
    book.set_defaults(func=cmd_book)

    rustdoc = subparsers.add_parser("rustdoc", help="Index a rustdoc JSON file")
    rustdoc.add_argument("--path", required=True)
    rustdoc.add_argument("--crate", required=True)
    rustdoc.add_argument("--version", default="latest")
    rustdoc.add_argument("--base-url", default="https://docs.rs")
    _add_common(rustdoc)
    rustdoc.set_defaults(func=cmd_rustdoc)

    markdown = subparsers.add_parser("markdown", help="Index a Markdown file or directory")
    markdown.add_argument("--path", required=True)
    markdown.add_argument(
        "--base-url",
        default="",
        help="Public base URL used to build citation links",
    )
    markdown.add_argument("--exclude", nargs="*", default=[])
    _add_common(markdown)
    markdown.set_defaults(func=cmd_markdown)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except Exception:
        logger.exception("Ingestion failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

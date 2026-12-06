"""Header-aware Markdown splitter for The Rust Book and other guides.

Each produced chunk keeps its heading breadcrumb, source path and a citation URL
that points at the exact section anchor.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from app.models.schemas import DocumentChunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
SUMMARY_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+\.md(?:#[^)]*)?)\)")
MD_BOOK_DIRECTIVE_RE = re.compile(r"^\s*\{\{[#/].*\}\}\s*$")
INCLUDE_RE = re.compile(r"\{\{#(?:rustdoc_)?include\s+([^}]+)\}\}")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_ANCHOR_RE = re.compile(r"^\s*<a\s+[^>]*>\s*</a>\s*$", re.IGNORECASE)
LISTING_TAG_RE = re.compile(r"^\s*</?Listing\b[^>]*>\s*$", re.IGNORECASE)

DEFAULT_MAX_CHARS = 1_400
DEFAULT_MIN_CHARS = 120


@dataclass
class _Section:
    title: str
    level: int
    breadcrumb: list[str]
    lines: list[str]


@dataclass
class SummaryEntry:
    url_path: str
    title: str


def slugify(text: str) -> str:
    """Approximate mdBook's heading anchor generation."""
    text = re.sub(r"[`*_~<>]", "", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_]+", "-", text)
    return text.strip("-")


def _is_fence(line: str) -> str | None:
    match = FENCE_RE.match(line)
    return match.group(1)[0] if match else None


def _read_include(raw_target: str, base_dir: Path) -> str:
    """Resolve an mdBook `{{#include ...}}` target, including anchors and line ranges."""
    target = raw_target.strip()
    if not target:
        return ""

    path_part, *selectors = target.split(":")
    include_path = (base_dir / path_part.strip()).resolve()
    if not include_path.is_file():
        return ""

    lines = include_path.read_text(encoding="utf-8", errors="replace").splitlines()

    if len(selectors) == 1 and selectors[0] and not selectors[0].isdigit():
        anchor = selectors[0].strip()
        start = end = None
        for index, line in enumerate(lines):
            if f"ANCHOR_END: {anchor}" in line:
                end = index
                break
            if f"ANCHOR: {anchor}" in line and start is None:
                start = index
        if start is not None and end is not None and end > start:
            lines = lines[start + 1 : end]
    elif selectors:
        start = int(selectors[0]) if selectors[0].isdigit() else 1
        end = None
        if len(selectors) > 1 and selectors[1].isdigit():
            end = int(selectors[1])
        lines = lines[start - 1 : end]

    return "\n".join(lines)


def _resolve_includes(text: str, base_dir: Path) -> str:
    """Inline mdBook include directives so code examples are real code."""
    text = INCLUDE_RE.sub(lambda match: _read_include(match.group(1), base_dir), text)
    # Drop any leftover mdBook directives that we could not resolve.
    kept = [line for line in text.splitlines() if not MD_BOOK_DIRECTIVE_RE.match(line)]
    return "\n".join(kept)


def _split_sections(text: str) -> list[_Section]:
    """Split a Markdown document into heading-delimited sections."""
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current_title: str | None = None
    current_level = 0
    current_breadcrumb: list[str] = []
    current_lines: list[str] = []
    fence: str | None = None

    def flush() -> None:
        if current_title is None and not any(line.strip() for line in current_lines):
            return
        sections.append(
            _Section(
                title=current_title or "",
                level=current_level,
                breadcrumb=list(current_breadcrumb),
                lines=list(current_lines),
            )
        )

    for line in text.splitlines():
        marker = _is_fence(line)
        if fence is None and marker:
            fence = marker
            current_lines.append(line)
            continue
        if fence is not None:
            current_lines.append(line)
            if line.strip().startswith(fence * 3):
                fence = None
            continue

        if MD_BOOK_DIRECTIVE_RE.match(line):
            continue
        if HTML_ANCHOR_RE.match(line) or LISTING_TAG_RE.match(line):
            continue

        heading = HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_title = title
            current_level = level
            current_breadcrumb = [name for _, name in stack]
            current_lines = []
        else:
            current_lines.append(line)

    flush()
    return sections


def _split_blocks(text: str) -> list[str]:
    """Split Markdown into paragraph/code blocks, keeping fences intact."""
    blocks: list[str] = []
    buffer: list[str] = []
    fence: str | None = None

    def flush() -> None:
        block = "\n".join(buffer).strip("\n")
        if block.strip():
            blocks.append(block)
        buffer.clear()

    for line in text.splitlines():
        marker = _is_fence(line)
        if fence is None and marker:
            flush()
            fence = marker
            buffer.append(line)
            continue
        if fence is not None:
            buffer.append(line)
            if line.strip().startswith(fence * 3):
                fence = None
                flush()
            continue
        if not line.strip():
            flush()
        else:
            buffer.append(line)
    flush()
    return blocks


def _split_long_block(block: str, max_chars: int) -> list[str]:
    """Split an oversized block, re-opening code fences in each piece."""
    if len(block) <= max_chars:
        return [block]

    lines = block.splitlines()
    marker = _is_fence(lines[0]) if lines else None
    if marker:
        opening = lines[0]
        closing = lines[-1] if len(lines) > 1 and lines[-1].strip().startswith(marker * 3) else None
        body = lines[1:-1] if closing is not None else lines[1:]
        fence_line = marker * 3
        budget = max(max_chars - len(opening) - len(fence_line) - 2, 80)
        pieces: list[str] = []
        buffer: list[str] = []

        def flush_code() -> None:
            if buffer:
                pieces.append("\n".join([opening, *buffer, fence_line]))
                buffer.clear()

        for line in body:
            if buffer and sum(len(item) + 1 for item in buffer) + len(line) > budget:
                flush_code()
            buffer.append(line)
        flush_code()
        return pieces or [block]

    # Prose: pack whole lines, then hard-wrap anything still too long.
    pieces = []
    buffer = []
    for line in lines:
        while len(line) > max_chars:
            if buffer:
                pieces.append("\n".join(buffer))
                buffer = []
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        if buffer and sum(len(item) + 1 for item in buffer) + len(line) > max_chars:
            pieces.append("\n".join(buffer))
            buffer = []
        if line:
            buffer.append(line)
    if buffer:
        pieces.append("\n".join(buffer))
    return pieces or [block]


def split_markdown_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Chunk Markdown text without breaking fenced code blocks where possible."""
    if not text.strip():
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in _split_blocks(text):
        for piece in _split_long_block(block, max_chars):
            extra = len(piece) + (2 if current else 0)
            if current and current_len + extra > max_chars:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            current.append(piece)
            current_len += extra

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def resolve_source_root(root: Path) -> Path:
    """Accept either a repo root containing `src/` or the `src/` dir itself."""
    candidate = root / "src"
    if candidate.is_dir() and any(candidate.glob("*.md")):
        return candidate
    return root


def parse_summary(summary_path: Path) -> dict[str, SummaryEntry]:
    """Map `doc_id` (relative Markdown path) to its mdBook URL and chapter title."""
    if not summary_path.is_file():
        return {}

    mapping: dict[str, SummaryEntry] = {}
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    for raw_title, raw_link in SUMMARY_LINK_RE.findall(text):
        link = raw_link.split("#", 1)[0].strip()
        if link.startswith(("http://", "https://", "../")):
            continue
        link = link.removeprefix("./")
        entry = SummaryEntry(
            url_path=link[:-3] + ".html",
            title=raw_title.replace("`", "").strip(),
        )
        mapping[link] = entry
        mapping[Path(link).name] = entry
    return mapping


def _url_path_for(doc_id: str, mapping: dict[str, SummaryEntry]) -> str:
    normalized = doc_id.replace("\\", "/").removeprefix("./")
    if normalized in mapping:
        return mapping[normalized].url_path
    if Path(normalized).name in mapping:
        return mapping[Path(normalized).name].url_path

    path = Path(normalized)
    if path.name == "README.md":
        return (path.parent / "index.html").as_posix() if path.parent != Path(".") else "index.html"
    return path.with_suffix(".html").as_posix()


def _document_title(text: str, fallback: str) -> str:
    fence = None
    for line in text.splitlines():
        marker = _is_fence(line)
        if fence is None and marker:
            fence = marker
            continue
        if fence is not None:
            if line.strip().startswith(fence * 3):
                fence = None
            continue
        heading = HEADING_RE.match(line)
        if heading and len(heading.group(1)) == 1:
            return heading.group(2).strip()
    return fallback


def parse_markdown_file(
    path: Path,
    *,
    root: Path,
    base_url: str = "",
    source_type: str = "markdown",
    url_path: str | None = None,
    title_override: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[DocumentChunk]:
    """Parse one Markdown file into citation-ready chunks."""
    raw_text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    text = HTML_COMMENT_RE.sub("", _resolve_includes(raw_text, path.parent))
    try:
        doc_id = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        doc_id = path.name

    h1_title = _document_title(text, fallback="")
    doc_title = h1_title or title_override or path.stem.replace("-", " ").title()
    prepend_root = bool(title_override) and not h1_title
    if url_path is None:
        url_path = _url_path_for(doc_id, {})
    base = base_url.rstrip("/")
    anchor_counts: dict[str, int] = {}

    chunks: list[DocumentChunk] = []
    order = 0

    for section in _split_sections(text):
        body = "\n".join(section.lines).strip()
        if not body:
            continue

        if section.title:
            key = slugify(section.title)
            count = anchor_counts.get(key, 0)
            anchor_counts[key] = count + 1
            anchor = key if count == 0 else f"{key}-{count}"
            title = section.title
            breadcrumb = section.breadcrumb or [title]
            if prepend_root and doc_title not in breadcrumb:
                breadcrumb = [doc_title, *breadcrumb]
            section_path = " > ".join(breadcrumb)
            url = f"{base}/{url_path}" if base else url_path
            if anchor:
                url = f"{url}#{anchor}"
        else:
            title = doc_title
            breadcrumb = [doc_title]
            section_path = doc_title
            url = f"{base}/{url_path}" if base else url_path

        parts = split_markdown_text(body, max_chars=max_chars)
        if len(parts) > 1:
            # Merge a tiny trailing chunk into the previous one when there is room.
            if len(parts[-1]) < min_chars and len(parts[-2]) + len(parts[-1]) < max_chars * 1.2:
                parts[-2] = f"{parts[-2]}\n\n{parts[-1]}"
                parts.pop()

        for part in parts:
            chunks.append(
                DocumentChunk(
                    text=part,
                    title=title,
                    url=url,
                    source_type=source_type,  # type: ignore[arg-type]
                    doc_id=doc_id,
                    section=section_path,
                    path=doc_id,
                    order=order,
                )
            )
            order += 1

    return chunks


def parse_markdown_tree(
    root: Path,
    *,
    base_url: str = "",
    source_type: str = "markdown",
    max_chars: int = DEFAULT_MAX_CHARS,
    exclude: Iterable[str] = (),
) -> list[DocumentChunk]:
    """Parse every Markdown file under a directory (recursively)."""
    source_root = resolve_source_root(root)
    summary = parse_summary(source_root / "SUMMARY.md")
    excluded = {item.lower() for item in exclude}

    chunks: list[DocumentChunk] = []
    for path in sorted(source_root.rglob("*.md")):
        if path.name == "SUMMARY.md":
            continue
        if any(part.lower() in excluded for part in path.parts):
            continue
        if path.name.lower() in excluded:
            continue
        doc_id = path.relative_to(source_root).as_posix()
        entry = summary.get(doc_id) or summary.get(Path(doc_id).name)
        chunks.extend(
            parse_markdown_file(
                path,
                root=source_root,
                base_url=base_url,
                source_type=source_type,
                url_path=entry.url_path if entry else _url_path_for(doc_id, {}),
                title_override=entry.title if entry else None,
                max_chars=max_chars,
            )
        )
    return chunks

from pathlib import Path

from app.ingestion.markdown_parser import (
    parse_markdown_file,
    parse_markdown_tree,
    slugify,
    split_markdown_text,
)


def test_slugify_matches_mdbook_style():
    assert slugify("Scalar Types") == "scalar-types"
    assert slugify("`String` vs `&str`") == "string-vs-str"
    assert slugify("What's a slice?") == "whats-a-slice"


def test_header_aware_chunks_and_anchors(tmp_path: Path):
    doc = tmp_path / "ch03-02-data-types.md"
    doc.write_text(
        "# Data Types\n\n"
        "Every value in Rust has a type.\n\n"
        "## Scalar Types\n\n"
        "Rust has four scalar types.\n\n"
        "```rust\n"
        "let x: i32 = 5;\n"
        "let y = 2.0;\n"
        "```\n\n"
        "## Compound Types\n\n"
        "Tuples and arrays are compound types.\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_file(
        doc,
        root=tmp_path,
        base_url="https://doc.rust-lang.org/book/",
        source_type="book",
    )

    assert len(chunks) == 3
    scalar = next(chunk for chunk in chunks if chunk.title == "Scalar Types")
    assert scalar.section == "Data Types > Scalar Types"
    assert scalar.url.endswith("ch03-02-data-types.html#scalar-types")
    assert "```rust" in scalar.text and "let x: i32 = 5;" in scalar.text
    assert scalar.source_type == "book"

    compound = next(chunk for chunk in chunks if chunk.title == "Compound Types")
    assert compound.section == "Data Types > Compound Types"
    assert compound.url.endswith("#compound-types")


def test_summary_mapping_drives_citation_urls(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "SUMMARY.md").write_text(
        "# Summary\n\n- [Data Types](ch03-02-data-types.md)\n",
        encoding="utf-8",
    )
    (src / "ch03-02-data-types.md").write_text(
        "# Data Types\n\nSome text about types.\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_tree(
        tmp_path,
        base_url="https://doc.rust-lang.org/book/",
        source_type="book",
    )

    assert len(chunks) == 1
    assert chunks[0].url == "https://doc.rust-lang.org/book/ch03-02-data-types.html#data-types"
    assert chunks[0].doc_id == "ch03-02-data-types.md"


def test_long_code_blocks_stay_fenced():
    code = "\n".join(f"let value_{index} = {index};" for index in range(1_000))
    text = f"```rust\n{code}\n```\n"
    chunks = split_markdown_text(text, max_chars=1_000)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.startswith("```rust")
        assert chunk.rstrip().endswith("```")
    assert any("let value_999 = 999;" in chunk for chunk in chunks)


def test_include_anchors_are_inlined_as_real_code(tmp_path: Path):
    listing = tmp_path / "listings" / "demo" / "src" / "main.rs"
    listing.parent.mkdir(parents=True)
    listing.write_text(
        "fn main() {\n"
        "    // ANCHOR: here\n"
        "    let spaces = \"   \";\n"
        "    let spaces = spaces.len();\n"
        "    // ANCHOR_END: here\n"
        "}\n",
        encoding="utf-8",
    )

    src = tmp_path / "src"
    src.mkdir()
    doc = src / "shadowing.md"
    doc.write_text(
        "# Shadowing\n\n"
        "```rust\n"
        "{{#rustdoc_include ../listings/demo/src/main.rs:here}}\n"
        "```\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_file(doc, root=tmp_path)

    assert len(chunks) == 1
    text = chunks[0].text
    assert "let spaces = spaces.len();" in text
    assert "ANCHOR" not in text
    assert "{{#" not in text


def test_html_comments_and_empty_anchors_are_stripped(tmp_path: Path):
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Traits\n\n"
        "<!-- a note for editors -->\n"
        "<a id=\"traits\"></a>\n"
        "Traits define shared behavior.\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_file(doc, root=tmp_path)

    assert len(chunks) == 1
    assert chunks[0].text == "Traits define shared behavior."
    assert chunks[0].title == "Traits"


def test_heading_inside_fence_is_not_a_section(tmp_path: Path):
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Real Title\n\n"
        "```text\n"
        "# not a heading\n"
        "```\n\n"
        "Body text.\n",
        encoding="utf-8",
    )

    chunks = parse_markdown_file(doc, root=tmp_path, base_url="https://example.com")
    assert len(chunks) == 1
    assert chunks[0].title == "Real Title"
    assert "# not a heading" in chunks[0].text

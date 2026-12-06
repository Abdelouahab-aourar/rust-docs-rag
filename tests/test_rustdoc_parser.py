from app.ingestion.rustdoc_parser import parse_rustdoc_data

RUSTDOC = {
    "format_version": 37,
    "crate_version": "1.2.3",
    "index": {
        "1": {
            "id": 1,
            "name": "mylib",
            "docs": "A small example crate.",
            "inner": {"module": {"items": [2, 4]}},
            "visibility": "public",
        },
        "2": {
            "id": 2,
            "name": "Point",
            "docs": "A point in two dimensions.",
            "inner": {"struct": {"kind": {"plain": {"fields": [3]}}}},
            "visibility": "public",
        },
        "3": {
            "id": 3,
            "name": "x",
            "docs": "The x coordinate.",
            "inner": {"struct_field": {"primitive": "i32"}},
            "visibility": "public",
        },
        "4": {
            "id": 4,
            "name": "origin",
            "docs": "Creates a point at the origin.",
            "inner": {
                "function": {
                    "sig": {
                        "inputs": [],
                        "output": {"resolved_path": {"name": "Point", "args": None}},
                    },
                    "header": {"is_const": False, "is_async": False, "is_unsafe": False},
                }
            },
            "visibility": "public",
        },
    },
    "paths": {
        "1": {"path": ["mylib"], "kind": "module"},
        "2": {"path": ["mylib", "Point"], "kind": "struct"},
        "3": {"path": ["mylib", "Point", "x"], "kind": "struct_field"},
        "4": {"path": ["mylib", "origin"], "kind": "function"},
    },
}


def test_rustdoc_items_become_citable_chunks():
    chunks = parse_rustdoc_data(RUSTDOC, crate="mylib")

    by_title = {chunk.title: chunk for chunk in chunks}
    assert "mylib::Point" in by_title
    assert "mylib::origin" in by_title

    point = by_title["mylib::Point"]
    assert "struct Point" in point.text
    assert "x: i32" in point.text
    assert "The x coordinate." in point.text
    assert point.url == "https://docs.rs/mylib/1.2.3/mylib/struct.Point.html"
    assert point.source_type == "rustdoc"
    assert point.crate == "mylib"
    assert point.version == "1.2.3"

    origin = by_title["mylib::origin"]
    assert "fn origin() -> Point" in origin.text
    assert origin.url == "https://docs.rs/mylib/1.2.3/mylib/fn.origin.html"

    module = by_title["mylib"]
    assert module.url == "https://docs.rs/mylib/1.2.3/mylib/index.html"


def test_rustdoc_skips_use_items_and_keeps_long_docs_chunked():
    data = {
        "index": {
            "1": {
                "id": 1,
                "name": "left",
                "docs": None,
                "inner": {"use": {}},
                "visibility": "public",
            },
            "2": {
                "id": 2,
                "name": "long_fn",
                "docs": "word " * 1_000,
                "inner": {"function": {"sig": {"inputs": [], "output": None}}},
                "visibility": "public",
            },
        },
        "paths": {"2": {"path": ["demo", "long_fn"], "kind": "function"}},
        "crate_version": "0.1.0",
    }

    chunks = parse_rustdoc_data(data, crate="demo", max_chars=500)
    assert chunks
    assert all(chunk.title == "demo::long_fn" for chunk in chunks)
    assert len(chunks) > 1
    assert all(chunk.doc_id.startswith("demo::function::demo::long_fn") for chunk in chunks)

"""Turn rustdoc JSON into atomic, citable chunks.

Generate JSON with nightly Cargo:

    cargo +nightly rustdoc --lib -- -Z unstable-options --output-format json

The parser is schema-tolerant and works with recent rustdoc format versions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.ingestion.markdown_parser import split_markdown_text
from app.models.schemas import DocumentChunk

SKIP_KINDS = {"impl", "use", "import", "extern_crate", "assoc_const", "assoc_type"}

KIND_PREFIX = {
    "struct": "struct",
    "enum": "enum",
    "trait": "trait",
    "union": "union",
    "function": "fn",
    "macro": "macro",
    "constant": "constant",
    "static": "static",
    "type_alias": "type",
    "primitive": "primitive",
    "module": "index",
}

REFERENCE_DEF_RE = re.compile(r"^\[[^\]]+\]:\s+\S+\s*$")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _kind(item: dict[str, Any]) -> str:
    inner = item.get("inner")
    if isinstance(inner, str):
        return inner
    if isinstance(inner, dict) and inner:
        return next(iter(inner))
    return "unknown"


def _inner(item: dict[str, Any], kind: str) -> dict[str, Any]:
    inner = item.get("inner")
    if isinstance(inner, dict):
        value = inner.get(kind)
        return value if isinstance(value, dict) else {}
    return {}


def _render_generic_args(args: Any) -> str:
    if not args or not isinstance(args, dict):
        return ""
    if "angle_bracketed" in args:
        parts: list[str] = []
        for arg in args["angle_bracketed"].get("args", []) or []:
            if isinstance(arg, str):
                parts.append(arg)
            elif isinstance(arg, dict):
                if "lifetime" in arg:
                    parts.append(str(arg["lifetime"]))
                elif "type" in arg:
                    parts.append(_render_type(arg["type"]))
                elif "const" in arg:
                    const = arg["const"]
                    rendered = (
                        str(const.get("expr", "?"))
                        if isinstance(const, dict)
                        else str(const)
                    )
                    parts.append(rendered)
        return f"<{', '.join(part for part in parts if part)}>" if parts else ""
    if "parenthesized" in args:
        parenthesized = args["parenthesized"]
        inputs = ", ".join(_render_type(item) for item in parenthesized.get("inputs", []))
        output = _render_type(parenthesized.get("output"))
        return f"({inputs})" + (f" -> {output}" if output else "")
    return ""


def _render_type(type_info: Any) -> str:
    if type_info is None:
        return ""
    if isinstance(type_info, str):
        return type_info
    if not isinstance(type_info, dict):
        return str(type_info)

    if "generic" in type_info:
        return str(type_info["generic"])
    if "primitive" in type_info:
        return str(type_info["primitive"])
    if "infer" in type_info:
        return "_"
    if "never" in type_info:
        return "!"
    if "resolved_path" in type_info:
        resolved = type_info["resolved_path"] or {}
        return f"{resolved.get('name', '?')}{_render_generic_args(resolved.get('args'))}"
    if "borrowed_ref" in type_info:
        borrowed = type_info["borrowed_ref"] or {}
        lifetime = f"{borrowed['lifetime']} " if borrowed.get("lifetime") else ""
        mutability = "mut " if borrowed.get("is_mutable") else ""
        return f"&{lifetime}{mutability}{_render_type(borrowed.get('type'))}"
    if "raw_pointer" in type_info:
        pointer = type_info["raw_pointer"] or {}
        mutability = "mut" if pointer.get("is_mutable") else "const"
        return f"*{mutability} {_render_type(pointer.get('type'))}"
    if "slice" in type_info:
        return f"[{_render_type(type_info['slice'])}]"
    if "array" in type_info:
        array = type_info["array"] or {}
        return f"[{_render_type(array.get('type'))}; {array.get('len', '?')}]"
    if "tuple" in type_info:
        return f"({', '.join(_render_type(item) for item in type_info['tuple'])})"
    if "impl_trait" in type_info:
        bounds = " + ".join(_render_trait_bound(bound) for bound in type_info["impl_trait"])
        return f"impl {bounds}"
    if "dyn_trait" in type_info:
        dyn_trait = type_info["dyn_trait"] or {}
        traits = " + ".join(_render_trait_bound(bound) for bound in dyn_trait.get("traits", []))
        return f"dyn {traits}"
    if "qualified_path" in type_info:
        qualified = type_info["qualified_path"] or {}
        self_type = _render_type(qualified.get("self_type"))
        return f"<{self_type} as {qualified.get('trait', '?')}>::{qualified.get('name', '?')}"
    return "?"


def _render_trait_bound(bound: Any) -> str:
    if not isinstance(bound, dict):
        return str(bound)
    trait = bound.get("trait") or {}
    name = trait.get("name", "?")
    args = _render_generic_args(trait.get("args"))
    return f"{name}{args}"


def _render_function(name: str | None, item: dict[str, Any], kind: str) -> str:
    data = _inner(item, kind)
    signature = data.get("sig") or {}
    header = data.get("header") or {}
    inputs = []
    for input_name, input_type in signature.get("inputs", []) or []:
        inputs.append(f"{input_name}: {_render_type(input_type)}")
    output = _render_type(signature.get("output")) if signature.get("output") is not None else ""
    qualifiers = ""
    if header.get("is_const"):
        qualifiers += "const "
    if header.get("is_async"):
        qualifiers += "async "
    if header.get("is_unsafe"):
        qualifiers += "unsafe "
    rendered = f"{qualifiers}fn {name}({', '.join(inputs)})"
    if output:
        rendered += f" -> {output}"
    return rendered


def _field_render(index: dict[str, Any], field_id: Any) -> tuple[str, str, str] | None:
    field = index.get(str(field_id))
    if not field:
        return None
    visibility = field.get("visibility")
    prefix = "pub " if visibility == "public" else ""
    field_inner = field.get("inner") or {}
    type_info = field_inner.get("struct_field") if isinstance(field_inner, dict) else None
    docs = _clean_docs(field.get("docs"))
    return prefix, _render_type(type_info), docs


def _render_struct(name: str, item: dict[str, Any], index: dict[str, Any]) -> tuple[str, str]:
    data = _inner(item, "struct")
    kind = data.get("kind")
    extra_docs: list[str] = []

    if kind == "unit":
        return f"struct {name}", ""
    if isinstance(kind, dict) and "tuple" in kind:
        rendered_fields = []
        for field_id in kind["tuple"] or []:
            field = _field_render(index, field_id)
            if field:
                prefix, type_text, docs = field
                rendered_fields.append(f"{prefix}{type_text}")
                if docs:
                    extra_docs.append(f"- `{type_text}`: {docs}")
        return f"struct {name}({', '.join(rendered_fields)});", "\n".join(extra_docs)
    if isinstance(kind, dict) and "plain" in kind:
        plain = kind["plain"] or {}
        rendered_fields = []
        for field_id in plain.get("fields", []) or []:
            field = _field_render(index, field_id)
            if not field:
                continue
            prefix, type_text, docs = field
            field_name = (index.get(str(field_id)) or {}).get("name") or "field"
            rendered_fields.append(f"    {prefix}{field_name}: {type_text},")
            if docs:
                extra_docs.append(f"- `{field_name}`: {docs}")
        body = "\n".join(rendered_fields)
        return f"struct {name} {{\n{body}\n}}", "\n".join(extra_docs)
    return f"struct {name}", ""


def _render_enum(name: str, item: dict[str, Any], index: dict[str, Any]) -> tuple[str, str]:
    data = _inner(item, "enum")
    variants = []
    extra_docs = []
    for variant_id in data.get("variants", []) or []:
        variant = index.get(str(variant_id))
        if not variant:
            continue
        variant_name = variant.get("name") or "Variant"
        variant_data = (variant.get("inner") or {}).get("variant") or {}
        variant_kind = variant_data.get("kind")
        if isinstance(variant_kind, dict) and "tuple" in variant_kind:
            fields = []
            for field_id in variant_kind["tuple"] or []:
                field = _field_render(index, field_id)
                if field:
                    fields.append(field[1])
            variants.append(f"{variant_name}({', '.join(fields)})")
        elif isinstance(variant_kind, dict) and "struct" in variant_kind:
            variants.append(f"{variant_name} {{ ... }}")
        else:
            variants.append(variant_name)
        docs = _clean_docs(variant.get("docs"))
        if docs:
            extra_docs.append(f"- `{variant_name}`: {docs}")
    body = ",\n    ".join(variants)
    rendered = f"enum {name} {{\n    {body}\n}}" if variants else f"enum {name}"
    return rendered, "\n".join(extra_docs)


def _render_trait(name: str, item: dict[str, Any], index: dict[str, Any]) -> str:
    data = _inner(item, "trait")
    methods = []
    for method_id in data.get("items", []) or []:
        method = index.get(str(method_id))
        if not method:
            continue
        kind = _kind(method)
        if kind in {"method", "tymethod"}:
            methods.append(_render_function(method.get("name"), method, kind))
        elif kind == "associatedtype":
            methods.append(f"type {method.get('name')}")
        elif kind == "associatedconstant":
            methods.append(f"const {method.get('name')}")
    if not methods:
        return f"trait {name}"
    lines = "\n".join(f"    {method};" for method in methods)
    return f"trait {name} {{\n{lines}\n}}"


def _render_signature(
    name: str | None,
    item: dict[str, Any],
    kind: str,
    index: dict[str, Any],
) -> str:
    name = name or "?"
    if kind in {"function", "method", "tymethod"}:
        return _render_function(name, item, kind)
    if kind == "struct":
        return _render_struct(name, item, index)[0]
    if kind == "enum":
        return _render_enum(name, item, index)[0]
    if kind == "trait":
        return _render_trait(name, item, index)
    if kind == "union":
        return f"union {name}"
    if kind == "constant":
        data = _inner(item, "constant")
        return f"const {name}: {_render_type(data.get('type'))}"
    if kind == "static":
        data = _inner(item, "static")
        return f"static {name}: {_render_type(data.get('type'))}"
    if kind == "type_alias":
        data = _inner(item, "type_alias")
        return f"type {name} = {_render_type(data.get('type'))}"
    if kind == "macro":
        return f"macro_rules! {name}"
    if kind == "struct_field":
        data = _inner(item, "struct_field")
        return f"{name}: {_render_type(data)}"
    if kind == "variant":
        return f"variant {name}"
    return f"{kind} {name}"


def _render_extra_docs(name: str, item: dict[str, Any], kind: str, index: dict[str, Any]) -> str:
    if kind == "struct":
        return _render_struct(name, item, index)[1]
    if kind == "enum":
        return _render_enum(name, item, index)[1]
    return ""


def _clean_docs(docs: Any) -> str:
    if not isinstance(docs, str):
        return ""
    docs = HTML_COMMENT_RE.sub("", docs)
    lines = [
        line
        for line in docs.splitlines()
        if not REFERENCE_DEF_RE.match(line.strip())
    ]
    return "\n".join(lines).strip()


def _index_map(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items()}
    if isinstance(raw, list):
        return {str(item.get("id")): item for item in raw if isinstance(item, dict)}
    return {}


def _build_url(
    *,
    base_url: str,
    crate: str,
    version: str,
    path: list[str] | None,
    kind: str,
    name: str | None,
    path_kinds: dict[tuple[str, ...], str],
) -> str:
    root = f"{base_url.rstrip('/')}/{crate}/{version}/{crate}"
    if not path:
        return f"{root}/index.html"

    segments = list(path)
    if segments and segments[0] == crate:
        segments = segments[1:]
    if not segments:
        return f"{root}/index.html"

    def page(module: list[str], prefix: str, item_name: str) -> str:
        base = root + ("/" + "/".join(module) if module else "")
        return f"{base}/{prefix}.{item_name}.html"

    leaf = segments[-1]
    module = segments[:-1]

    if kind == "module":
        return f"{root}/{'/'.join(segments)}/index.html"
    if kind in {"function", "macro", "struct", "enum", "trait", "union", "constant",
                "static", "type_alias", "primitive"}:
        return page(module, KIND_PREFIX.get(kind, kind), leaf)
    if kind in {"method", "tymethod", "associatedconstant", "associatedtype"}:
        parent_path = tuple(path[:-1])
        parent_kind = path_kinds.get(parent_path, "struct")
        parent_name = parent_path[-1] if parent_path else crate
        parent_prefix = KIND_PREFIX.get(parent_kind, "struct")
        anchor_prefix = {
            "method": "method",
            "tymethod": "tymethod",
            "associatedconstant": "associatedconstant",
            "associatedtype": "associatedtype",
        }[kind]
        return page(module[:-1], parent_prefix, parent_name) + f"#{anchor_prefix}.{name}"
    if kind == "variant":
        parent_path = tuple(path[:-1])
        parent_name = parent_path[-1] if parent_path else crate
        return page(module[:-1], "enum", parent_name) + f"#variant.{name}"
    if kind == "struct_field":
        parent_path = tuple(path[:-1])
        parent_name = parent_path[-1] if parent_path else crate
        return page(module[:-1], "struct", parent_name) + f"#structfield.{name}"
    return f"{root}/index.html"


def parse_rustdoc_data(
    data: dict[str, Any],
    *,
    crate: str | None = None,
    version: str = "latest",
    base_url: str = "https://docs.rs",
    max_chars: int = 1_400,
) -> list[DocumentChunk]:
    """Parse an already-loaded rustdoc JSON document."""
    index = _index_map(data.get("index"))
    paths = _index_map(data.get("paths"))
    crate = crate or "crate"
    version = str(data.get("crate_version") or version)

    path_kinds: dict[tuple[str, ...], str] = {}
    for entry in paths.values():
        entry_path = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(entry_path, list):
            path_kinds[tuple(str(part) for part in entry_path)] = str(entry.get("kind") or "")

    prepared = []
    for item_id, item in index.items():
        if not isinstance(item, dict):
            continue
        kind = _kind(item)
        if kind in SKIP_KINDS:
            continue
        visibility = item.get("visibility")
        if isinstance(visibility, dict) and "restricted" in visibility:
            continue
        docs = _clean_docs(item.get("docs"))
        name = item.get("name")
        if not docs and not name:
            continue
        path_entry = paths.get(item_id) or {}
        path = path_entry.get("path") if isinstance(path_entry, dict) else None
        path = [str(part) for part in path] if isinstance(path, list) else None
        path_text = "::".join(path) if path else f"{crate}::{name or kind}"
        prepared.append((path_text, kind, item_id, item, name, path))

    prepared.sort(key=lambda entry: (entry[0], entry[1], entry[2]))

    chunks: list[DocumentChunk] = []
    for path_text, kind, _item_id, item, name, path in prepared:
        docs = _clean_docs(item.get("docs"))
        signature = _render_signature(name, item, kind, index)
        extra_docs = _render_extra_docs(name or "?", item, kind, index)

        body_parts = [f"```rust\n{signature}\n```"]
        if docs:
            body_parts.append(docs)
        if extra_docs:
            body_parts.append(extra_docs)
        body = "\n\n".join(part for part in body_parts if part).strip()
        if not body:
            continue

        title = path_text or f"{crate}::{name or kind}"
        doc_id = f"{crate}::{kind}::{title}"
        url = _build_url(
            base_url=base_url,
            crate=crate,
            version=version,
            path=path,
            kind=kind,
            name=name,
            path_kinds=path_kinds,
        )

        parts = split_markdown_text(body, max_chars=max_chars)
        if not parts and body:
            parts = [body]
        for order, part in enumerate(parts):
            chunks.append(
                DocumentChunk(
                    text=part,
                    title=title,
                    url=url,
                    source_type="rustdoc",
                    doc_id=doc_id,
                    section=kind,
                    path=path_text,
                    crate=crate,
                    version=version,
                    order=order,
                )
            )
    return chunks


def parse_rustdoc_json(
    path: Path,
    *,
    crate: str | None = None,
    version: str = "latest",
    base_url: str = "https://docs.rs",
    max_chars: int = 1_400,
) -> list[DocumentChunk]:
    """Parse a rustdoc JSON file into chunks."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        data = json.load(handle)
    return parse_rustdoc_data(
        data,
        crate=crate,
        version=version,
        base_url=base_url,
        max_chars=max_chars,
    )

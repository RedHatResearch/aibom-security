#!/usr/bin/env python3
"""Build the annotated fixture gallery under docs/records/examples-gallery/.

Reads the fixture index, every valid and invalid fixture, and the JSON
Schemas from provenancebench/records/, then writes one static HTML page per
domain plus an index page:

- every record renders as a collapsible tree (details/summary, no JS);
- each key's tooltip is the JSON Schema description for that property path
  ($defs refs resolved; keys with no matching schema get no tooltip);
- result.value members resolve against the payload schema named by
  result.type;
- invalid fixtures show a red banner with the failure layer and reason
  from the fixture index;
- fixtures the parse layer rejects are shown as raw bytes, not a tree.

Stdlib only; no external assets; pages work offline from file://.

Regenerate with:
  uv run python scripts/build-example-gallery.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "provenancebench/records/fixtures"
SCHEMAS = ROOT / "provenancebench/records/schemas"
OUT = ROOT / "docs/records/examples-gallery"
SCRIPT = "scripts/build-example-gallery.py"
REGEN = f"uv run python {SCRIPT}"

DOMAIN_ORDER = ["lineage", "licence", "cve", "mcp", "skills", "benchmark", "core"]
DOMAIN_TITLES = {
    "lineage": "Lineage",
    "licence": "Licence",
    "cve": "CVE",
    "mcp": "MCP",
    "skills": "Skills",
    "benchmark": "Benchmark",
    "core": "Core envelope",
}

STATS = {"nodes": 0, "tipped": 0}

CSS = """
body { font-family: -apple-system, "Segoe UI", sans-serif; margin: 0 auto;
       max-width: 60rem; padding: 1rem 1.5rem 3rem; color: #1f2328; }
header.gen { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px;
             padding: .5rem .9rem; font-size: .85rem; margin-bottom: 1rem; }
h1 { font-size: 1.5rem; }
h2 { font-size: 1.05rem; margin: .2rem 0; }
p.intro { color: #57606a; }
section.fixture { border: 1px solid #d0d7de; border-radius: 6px;
                  padding: .6rem 1rem; margin: 1rem 0; }
section.fixture.invalid { border-color: #cf222e; }
p.meta { color: #57606a; font-size: .85rem; margin: .2rem 0 .6rem; }
div.banner { background: #ffebe9; border: 1px solid #cf222e; color: #86181d;
             padding: .5rem .8rem; border-radius: 6px; margin: .4rem 0 .8rem; }
span.tag { display: inline-block; font-size: .75rem; padding: 0 .45rem;
           border-radius: 10px; vertical-align: middle; font-weight: 400; }
span.tag.valid { background: #dafbe1; color: #116329; border: 1px solid #2da44e; }
span.tag.invalid { background: #ffebe9; color: #86181d; border: 1px solid #cf222e; }
ul.tree { list-style: none; padding-left: 1.1rem; margin: .15rem 0; }
ul.tree ul.tree { border-left: 1px solid #d0d7de; margin: 0; }
details > summary { cursor: pointer; font-weight: 600; }
details.root > summary { font-size: 1rem; }
details.raw { margin-top: .6rem; }
span.k { font-weight: 600; }
span.v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .85rem; }
span.t-str { color: #0a3069; }
span.t-num { color: #953800; }
span.t-bool, span.t-null { color: #0550ae; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px;
      padding: .6rem; overflow-x: auto; font-size: .8rem; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #d0d7de; padding: .3rem .55rem; text-align: left;
         font-size: .88rem; }
code { background: #f6f8fa; padding: 0 .3rem; border-radius: 4px; font-size: .85em; }
"""


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def tip_attr(tip: str | None) -> str:
    return f' title="{esc(tip)}"' if tip else ""


def bump(tip: str | None) -> None:
    STATS["nodes"] += 1
    if tip:
        STATS["tipped"] += 1


def deref(node, doc_root, _depth: int = 0):
    """Follow local #/$defs/ ref chains inside one schema document."""
    while isinstance(node, dict) and "$ref" in node and _depth < 32:
        ref = node["$ref"]
        if not ref.startswith("#/$defs/"):
            break
        target = doc_root.get("$defs", {}).get(ref[len("#/$defs/") :])
        if not isinstance(target, dict):
            break
        node = target
        _depth += 1
    return node


def describe(node, doc_root) -> str | None:
    """Description for a schema node: sibling description wins over $ref target."""
    if not isinstance(node, dict):
        return None
    if isinstance(node.get("description"), str):
        return node["description"]
    target = deref(node, doc_root)
    if isinstance(target, dict) and isinstance(target.get("description"), str):
        return target["description"]
    return None


def scalar_html(value) -> str:
    if value is None:
        return '<span class="v t-null">null</span>'
    if isinstance(value, bool):
        return f'<span class="v t-bool">{str(value).lower()}</span>'
    if isinstance(value, (int, float)):
        return f'<span class="v t-num">{json.dumps(value)}</span>'
    return f'<span class="v t-str">{esc(json.dumps(value))}</span>'


def render_children(value: dict, schema, doc_root, in_result: bool, payload_root):
    """Render the <li> items for an object's members."""
    props = {}
    if isinstance(schema, dict):
        props = deref(schema, doc_root).get("properties", {}) or {}
    out = []
    for key in sorted(value):
        child = props.get(key)
        tip = describe(child, doc_root) if isinstance(child, dict) else None
        if key == "value" and in_result and payload_root is not None:
            child_schema, child_doc = payload_root, payload_root
        else:
            child_schema, child_doc = child, doc_root
        out.append(
            render_node(
                key,
                value[key],
                tip,
                child_schema,
                child_doc,
                in_result=(key == "result"),
                payload_root=payload_root,
            )
        )
    return "".join(out)


def render_node(label, value, tip, schema, doc_root, in_result, payload_root):
    """Render one tree node (a key or array element) as an <li>."""
    bump(tip)
    if isinstance(value, dict) and value:
        inner = render_children(value, schema, doc_root, in_result, payload_root)
        return (
            f"<li><details><summary{tip_attr(tip)}>{esc(label)}</summary>"
            f'<ul class="tree">{inner}</ul></details></li>'
        )
    if isinstance(value, list) and value:
        items_schema = None
        if isinstance(schema, dict):
            items_schema = deref(schema, doc_root).get("items")
        parts = []
        for i, el in enumerate(value):
            etip = describe(items_schema, doc_root) if isinstance(items_schema, dict) else None
            if isinstance(el, (dict, list)) and el:
                parts.append(render_node(f"[{i}]", el, etip, items_schema, doc_root, False, None))
            else:
                bump(etip)
                parts.append(
                    f'<li><span class="k"{tip_attr(etip)}>[{i}]</span>: {scalar_html(el)}</li>'
                )
        return (
            f"<li><details><summary{tip_attr(tip)}>{esc(label)}</summary>"
            f'<ul class="tree">{"".join(parts)}</ul></details></li>'
        )
    return f'<li><span class="k"{tip_attr(tip)}>{esc(label)}</span>: {scalar_html(value)}</li>'


def payload_schema_for(record):
    """Payload schema document named by result.type, if present."""
    rtype = record.get("result", {}).get("type") if isinstance(record, dict) else None
    if not isinstance(rtype, str):
        return None
    parts = rtype.split(":")
    if len(parts) < 4 or parts[:3] != ["urn", "aibom", "result"]:
        return None
    path = SCHEMAS / f"{parts[3]}.schema.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


class DuplicateMember(ValueError):
    pass


def _pairs_hook(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise DuplicateMember(key)
        seen.add(key)
    return dict(pairs)


def schema_link(rtype: str) -> str:
    parts = rtype.split(":")
    if len(parts) >= 4:
        name = parts[3]
        if (ROOT / f"docs/records/reference/{name}.schema.html").exists():
            return f'<a href="../reference/{name}.schema.html"><code>{esc(rtype)}</code></a>'
    return f"<code>{esc(rtype)}</code>"


def load_envelope():
    return json.loads((SCHEMAS / "envelope.schema.json").read_text())


def render_root(name: str, record: dict, envelope: dict, payload_root: dict | None) -> str:
    tip = envelope.get("description")
    bump(tip)
    inner = render_children(record, envelope, envelope, False, payload_root)
    kind = record.get("kind", "record")
    return (
        f'<details open class="root"><summary{tip_attr(tip)}>'
        f"{esc(name)} ({esc(kind)})</summary>"
        f'<ul class="tree">{inner}</ul></details>'
    )


def fixture_section(entry: dict, valid: bool, envelope: dict, case_info) -> str:
    name = entry["name"]
    path = FIXTURES / entry["file"]
    if not path.exists():
        raise SystemExit(f"fixture index references missing file: {path}")
    raw = path.read_text()
    parse_failed = False
    try:
        record = json.loads(raw, object_pairs_hook=_pairs_hook)
    except ValueError:
        record = None
        parse_failed = True

    cls = "valid" if valid else "invalid"
    parts = [
        f'<section class="fixture {cls}" id="f-{esc(name)}">',
        f'<h2>{esc(name)} <span class="tag {cls}">{"valid" if valid else "invalid"}</span></h2>',
    ]
    meta = []
    if isinstance(record, dict):
        if isinstance(record.get("kind"), str):
            meta.append(f"kind: <code>{esc(record['kind'])}</code>")
        rtype = record.get("result", {}).get("type")
        if isinstance(rtype, str):
            meta.append(f"result: {schema_link(rtype)}")
        if isinstance(record.get("id"), str):
            meta.append(f"id: <code>{esc(record['id'])}</code>")
    if case_info and isinstance(record, dict):
        if record.get("kind") == "decision":
            meta.append(
                f"outcome: <code>{esc(case_info['outcome'])}</code> · "
                f"gate: <code>{esc(case_info['gate'])}</code>"
            )
        else:
            meta.append(f"run status: <code>{esc(case_info['runStatus'])}</code>")
    if meta:
        parts.append(f'<p class="meta">{" · ".join(meta)}</p>')
    if not valid:
        parts.append(
            '<div class="banner"><strong>Invalid fixture — must fail verification.</strong> '
            f"Layer: <code>{esc(entry['layer'])}</code> · "
            f"reason: <code>{esc(entry['reason'])}</code>. "
            f"Mutation: {esc(entry['mutation'])}.</div>"
        )
    if parse_failed:
        parts.append(
            '<p class="meta">Raw bytes shown as-is; the parse layer rejects this '
            "document before a record tree exists.</p>"
        )
        parts.append(f"<pre>{esc(raw)}</pre>")
    else:
        assert isinstance(record, dict)
        payload = payload_schema_for(record)
        parts.append(render_root(name, record, envelope, payload))
        parts.append(
            f'<details class="raw"><summary>raw JSON</summary><pre>{esc(raw)}</pre></details>'
        )
    parts.append("</section>")
    return "".join(parts)


def valid_desc(entry: dict, case_by_file: dict) -> str:
    case = case_by_file.get(entry["file"])
    if case:
        if entry.get("kind") == "decision":
            return (
                f"Lineage case {case['case']} decision: "
                f"outcome {case['outcome']}, gate {case['gate']}."
            )
        return f"Lineage case {case['case']} run: status {case['runStatus']}."
    return f"{entry['kind']} record for the {entry['domain']} contract."


def page_shell(title: str, body: str, with_index_link: bool) -> str:
    nav = '<p><a href="index.html">Fixture gallery index</a></p>' if with_index_link else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} — assessment-record fixture gallery</title>
<style>{CSS}</style>
</head>
<body>
<!-- GENERATED from provenancebench/records/fixtures by {SCRIPT} — DO NOT EDIT. -->
<!-- Regenerate: {REGEN} -->
<header class="gen">
<p><strong>Generated</strong> — do not edit by hand. Regenerate with: <code>{REGEN}</code></p>
{nav}
</header>
{body}
</body>
</html>
"""


def domain_page(domain: str, valid_entries, invalid_entries, envelope, case_by_file) -> str:
    title = f"{DOMAIN_TITLES[domain]} fixtures"
    n_valid, n_invalid = len(valid_entries), len(invalid_entries)
    valid_noun = "fixture" if n_valid == 1 else "fixtures"
    invalid_noun = "fixture" if n_invalid == 1 else "fixtures"
    body = [
        f"<h1>{esc(title)}</h1>",
        f'<p class="intro">{n_valid} valid {valid_noun} and {n_invalid} invalid {invalid_noun}. '
        "Hover a key for the JSON Schema description of that property path; "
        "keys with no matching schema have no tooltip.</p>",
    ]
    for entry in valid_entries:
        body.append(fixture_section(entry, True, envelope, case_by_file.get(entry["file"])))
    for entry in invalid_entries:
        body.append(fixture_section(entry, False, envelope, None))
    return page_shell(title, "".join(body), with_index_link=True)


def index_page(grouped, case_by_file) -> str:
    rows_valid, rows_invalid = [], []
    for domain in DOMAIN_ORDER:
        for entry in grouped[domain]["valid"]:
            rows_valid.append(
                f'<tr><td><a href="{domain}.html#f-{esc(entry["name"])}">'
                f"{esc(entry['name'])}</a></td>"
                f"<td>{esc(domain)}</td><td>{esc(entry['kind'])}</td>"
                f"<td><code>{esc(entry['resultType'])}</code></td>"
                f"<td>{esc(valid_desc(entry, case_by_file))}</td></tr>"
            )
        for entry in grouped[domain]["invalid"]:
            rows_invalid.append(
                f'<tr><td><a href="{domain}.html#f-{esc(entry["name"])}">'
                f"{esc(entry['name'])}</a></td>"
                f"<td>{esc(domain)}</td><td>{esc(entry['layer'])}</td>"
                f"<td><code>{esc(entry['reason'])}</code></td>"
                f"<td>{esc(entry['mutation'])}</td></tr>"
            )
    body = [
        "<h1>Assessment-record fixture gallery</h1>",
        '<p class="intro">Every fixture from <code>provenancebench/records/fixtures/</code> '
        "as a collapsible HTML tree. Tooltips are the JSON Schema descriptions "
        "for each property path; invalid fixtures carry a red banner naming the "
        "layer and reason that reject them.</p>",
        f"<h2>Valid fixtures ({len(rows_valid)})</h2>",
        "<table><tr><th>Fixture</th><th>Domain</th><th>Kind</th>"
        "<th>Result type</th><th>Description</th></tr>" + "".join(rows_valid) + "</table>",
        f"<h2>Invalid fixtures ({len(rows_invalid)})</h2>",
        "<table><tr><th>Fixture</th><th>Domain</th><th>Layer</th>"
        "<th>Reason</th><th>Mutation</th></tr>" + "".join(rows_invalid) + "</table>",
    ]
    return page_shell("Fixture gallery", "".join(body), with_index_link=False)


README = f"""Generated, self-contained HTML gallery of the records fixtures (do not edit by hand).
Tooltips are the JSON Schema descriptions per property path.
Invalid fixtures carry a failure banner naming the rejecting layer.
Regenerate with: `uv run {SCRIPT}` (from the repository root).
"""


def main() -> None:
    index = json.loads((FIXTURES / "index.json").read_text())
    envelope = load_envelope()
    case_by_file = {}
    for case in index.get("lineageCases", []):
        case_by_file[case["file"]] = case
        case_by_file[case["run"]] = case

    grouped = {d: {"valid": [], "invalid": []} for d in DOMAIN_ORDER}
    for entry in index["valid"]:
        grouped[entry["domain"]]["valid"].append(entry)
    for entry in index["invalid"]:
        grouped[entry["domain"]]["invalid"].append(entry)
    for domain in DOMAIN_ORDER:
        grouped[domain]["valid"].sort(key=lambda e: e["name"])
        grouped[domain]["invalid"].sort(key=lambda e: e["name"])

    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for domain in DOMAIN_ORDER:
        page = domain_page(
            domain,
            grouped[domain]["valid"],
            grouped[domain]["invalid"],
            envelope,
            case_by_file,
        )
        target = OUT / f"{domain}.html"
        target.write_text(page)
        written.append(target)
    target = OUT / "index.html"
    target.write_text(index_page(grouped, case_by_file))
    written.append(target)
    (OUT / "README.md").write_text(README)
    written.append(OUT / "README.md")

    n_valid = sum(len(g["valid"]) for g in grouped.values())
    n_invalid = sum(len(g["invalid"]) for g in grouped.values())
    total = sum(p.stat().st_size for p in written)
    nodes, tipped = STATS["nodes"], STATS["tipped"]
    coverage = 100 * tipped / nodes if nodes else 0.0
    print(f"gallery: {len(written)} files -> {OUT}")
    print(f"fixtures: {n_valid} valid, {n_invalid} invalid")
    print(f"tooltip coverage: {tipped}/{nodes} nodes ({coverage:.0f}%)")
    print(f"total size: {total / 1024:.0f} KiB")


if __name__ == "__main__":
    main()

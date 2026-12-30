#!/usr/bin/env python3
"""Reskin the generated records documentation with the RHDS skin.

Post-processes, in place, the two committed generated surfaces:

- docs/records/reference/          (json-schema-for-humans, template=js_offline)
- docs/records/examples-gallery/   (scripts/build-example-gallery.py)

For every HTML page it:

1. drops the Bootstrap/jQuery/schema_doc <link>/<script> tags,
2. moves the page content into the RHDS masthead + sidebar layout
   (sidebar lists the 15 schema pages for the reference surface, the 7
   fixture-domain pages for the gallery),
3. links ../rhds/rhds-skin.css (relative to the page) and rewrites the
   <title> to carry the "aibom - " prefix (idempotently),
4. removes the json-schema-for-humans " on <timestamp>" footer suffix so
   regeneration stays byte-stable,
5. replaces the gallery's generated banner with the styled notice, and
6. strips the generator's onclick/onload handlers (the reference pages get a
   vanilla-JS collapse/tabs shim instead of bootstrap.js).

Hand-written files (README.md, docs/records/reference/index.html) are never
clobbered: index.html is reskinned in place by the same unwrap/rewrap pass as
every other page, so its table and prose survive regeneration. README.md is
left alone. Stale generated assets (bootstrap/jquery/overpass files copied by
the schema generator) are deleted.

Run twice; the second run must be a no-op (byte-identical tree).

Usage: uv run python scripts/rhds_skin.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RHDS_CSS_HREF = "../rhds/rhds-skin.css"
LOGO_IMG = '<img src="../rhds/rh-logo.svg" alt="Red Hat" width="34" height="34">'
TITLE_PREFIX = "aibom - "

REFERENCE_DIR = ROOT / "docs" / "records" / "reference"
GALLERY_DIR = ROOT / "docs" / "records" / "examples-gallery"
# Stale assets the schema generator copies next to the pages it writes.
STALE_REFERENCE_ASSETS = ("css", "js", "font")

REFERENCE_SCHEMAS = [
    ("envelope.schema.html", "envelope"),
    ("registry.schema.html", "registry"),
    ("contract.schema.html", "contract"),
    ("lineage-run.schema.html", "lineage-run"),
    ("lineage-decision.schema.html", "lineage-decision"),
    ("licence-run.schema.html", "licence-run"),
    ("licence-decision.schema.html", "licence-decision"),
    ("cve-run.schema.html", "cve-run"),
    ("cve-decision.schema.html", "cve-decision"),
    ("mcp-run.schema.html", "mcp-run"),
    ("mcp-decision.schema.html", "mcp-decision"),
    ("skills-run.schema.html", "skills-run"),
    ("skills-decision.schema.html", "skills-decision"),
    ("benchmark-run.schema.html", "benchmark-run"),
    ("benchmark-decision.schema.html", "benchmark-decision"),
]

GALLERY_PAGES = [
    ("core.html", "Core envelope"),
    ("lineage.html", "Lineage"),
    ("licence.html", "Licence"),
    ("cve.html", "CVE"),
    ("mcp.html", "MCP"),
    ("skills.html", "Skills"),
    ("benchmark.html", "Benchmark"),
]

# Vanilla collapse + tabs shim for the reference pages (replaces bootstrap.js).
JS_SHIM = """(function () {
  document.addEventListener('click', function (ev) {
    var t = ev.target;
    var btn = t.closest ? t.closest('.property-name-button[data-target]') : null;
    if (btn) {
      var target = document.querySelector(btn.getAttribute('data-target'));
      if (target) {
        var expanded = btn.getAttribute('aria-expanded') === 'true';
        btn.setAttribute('aria-expanded', String(!expanded));
        target.classList.toggle('show', !expanded);
      }
      return;
    }
    var tab = t.closest ? t.closest('[data-toggle="tab"]') : null;
    if (tab) {
      ev.preventDefault();
      var pane = document.querySelector(tab.getAttribute('href'));
      if (!pane) return;
      var container = pane.closest('.tab-content');
      var bar = tab.closest('.nav-tabs');
      if (container) {
        var panes = container.querySelectorAll('.tab-pane');
        panes.forEach(function (p) { p.classList.remove('active', 'show'); });
      }
      if (bar) {
        var links = bar.querySelectorAll('.nav-link');
        links.forEach(function (l) { l.classList.remove('active'); });
      }
      pane.classList.add('active', 'show');
      tab.classList.add('active');
    }
  });
  document.querySelectorAll('.property-name-button[data-target]').forEach(function (btn) {
    var target = document.querySelector(btn.getAttribute('data-target'));
    if (!target) return;
    target.classList.toggle('show', btn.getAttribute('aria-expanded') === 'true');
  });
})();"""

GALLERY_TITLE_SUFFIX = " — assessment-record fixture gallery"

ONCLICK_RE = re.compile(r'\s*onclick="[^"]*"')
BODY_ONLOAD_RE = re.compile(r'(<body[^>]*?)\s*onload="[^"]*"')
EMPTY_BREADCRUMB_RE = re.compile(r'<div class="breadcrumbs"></div>\s*')
EMPTY_CARDBODY_SPLIT = 'card-body" id=""'
SELF_NOT_CRUMB_RE = re.compile(r'<a href="#([A-Za-z0-9_.-]+_not)">not</a>')
EMPTY_ARIA_EXPANDED_RE = re.compile(r'aria-expanded=""\s*')
NOOP_BADGE_MODIFIERS = re.compile(r'\sclass="badge badge-(?:dark|warning|info|light)([^"]*)"')
GEN_COMMENT_RE = re.compile(r"<!--\s*(?:GENERATED|Regenerate)[^>]*?-->\s*\n?")
GEN_BANNER_RE = re.compile(r'<header class="gen">.*?</header>\s*\n?', re.S)
RH_NOTICE_RE = re.compile(r'<div class="rh-banner-note">.*?</div>\n?', re.S)
FOOTER_TIME_RE = re.compile(r" on \d{4}-\d{2}-\d{2} at \d{2}:\d{2}:\d{2} [+-]\d{4}(?=</p>)")
SKINNED_MAIN_RE = re.compile(r'<main class="rh-main">\n?(.*?)\n?</main>', re.S)
BODY_RE = re.compile(r"<body[^>]*>(.*)</body>", re.S | re.I)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)


def page_core(html: str) -> str:
    """Inner content of .rh-main (already skinned) or of <body> (freshly
    generated), whichever the page currently is."""
    m = SKINNED_MAIN_RE.search(html)
    if m:
        return m.group(1)
    m = BODY_RE.search(html)
    if not m:
        raise ValueError("page has no <body>")
    return m.group(1)


def normalize_core(core: str, kind: str) -> str:
    core = ONCLICK_RE.sub("", core)
    core = EMPTY_BREADCRUMB_RE.sub("", core)
    core = FOOTER_TIME_RE.sub("", core)
    if kind == "reference":
        core = _repair_not_anchors(core)
        core = _normalize_generator_attributes(core)
    if kind == "gallery":
        core = GEN_COMMENT_RE.sub("", core)
        core = GEN_BANNER_RE.sub("", core)
        core = RH_NOTICE_RE.sub("", core)
    return core.strip("\n")


def _repair_not_anchors(core: str) -> str:
    """Give each \'not\' card-body the id of the not-crumb nested inside it.

    The generator emits <div class="not-value"> with an empty card-body id and
    a breadcrumb link to that very id. Each empty card-body is immediately
    followed by the block\'s breadcrumb, whose final crumb is the _not link.
    Pair them in order: for every empty id, take the first _not crumb after it
    before the next not-value block begins.
    """
    parts = core.split(EMPTY_CARDBODY_SPLIT)
    if len(parts) == 1:
        return core
    out = [parts[0]]
    for tail in parts[1:]:
        m = SELF_NOT_CRUMB_RE.search(tail)
        if m:
            out.append(f'card-body" id="{m.group(1)}"')
            out.append(tail)
        else:
            out.append(EMPTY_CARDBODY_SPLIT)
            out.append(tail)
    return "".join(out)


def _normalize_generator_attributes(core: str) -> str:
    """Normalize harmless generator attributes: aria-expanded="" and no-op badge modifiers."""
    core = EMPTY_ARIA_EXPANDED_RE.sub('aria-expanded="false" ', core)
    core = NOOP_BADGE_MODIFIERS.sub(lambda m: f' class="badge{m.group(1)}"', core)
    return core


def normalize_title(html: str) -> str:
    m = TITLE_RE.search(html)
    title = m.group(1).strip() if m else "Schema reference"
    if title.startswith(TITLE_PREFIX):
        title = title[len(TITLE_PREFIX) :]
    if title.endswith(GALLERY_TITLE_SUFFIX):
        title = title[: -len(GALLERY_TITLE_SUFFIX)]
    return TITLE_PREFIX + title


def sidebar(kind: str, pages: list[tuple[str, str]], current: str) -> str:
    heading = "Schemas" if kind == "reference" else "Fixture domains"
    rows = [
        '<li><a class="rh-current" href="index.html">Index</a></li>'
        if current == "index.html"
        else '<li><a href="index.html">Index</a></li>'
    ]
    for fname, label in pages:
        cls = ' class="rh-current"' if fname == current else ""
        rows.append(f'<li><a{cls} href="{fname}">{label}</a></li>')
    return (
        f'<nav class="rh-sidebar">\n<h3>{heading}</h3>\n<ul>\n'
        + "\n".join(rows)
        + "\n</ul>\n</nav>"
    )


def masthead(kind: str) -> str:
    sub = "Schema reference" if kind == "reference" else "Fixture gallery"
    return (
        '<header class="rh-masthead">'
        + LOGO_IMG
        + '<span class="rh-title">AI-BOM assessment record</span>'
        + f'<span class="rh-sub">{sub}</span>'
        + '<span class="rh-spacer"></span>'
        + '<span class="rh-links"><a href="index.html">Index</a></span>'
        + "</header>"
    )


def render(*, kind: str, title: str, core: str, current: str, with_shim: bool) -> str:
    pages = REFERENCE_SCHEMAS if kind == "reference" else GALLERY_PAGES
    shim = f"<script>\n{JS_SHIM}\n</script>\n" if with_shim else ""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f'<link rel="stylesheet" href="{RHDS_CSS_HREF}">\n'
        f"{shim}</head>\n"
        '<body id="root">\n'
        f"{masthead(kind)}\n"
        '<div class="rh-layout">\n'
        f"{sidebar(kind, pages, current)}\n"
        '<main class="rh-main">\n'
        f"{core}\n"
        "</main>\n</div>\n</body>\n</html>\n"
    )


def reskin(path: Path, kind: str, current: str) -> None:
    html = path.read_text(encoding="utf-8")
    html = BODY_ONLOAD_RE.sub(r"\1", html)  # fresh generator output carries onload
    core = normalize_core(page_core(html), kind)
    title = normalize_title(html)
    with_shim = kind == "reference" and current != "index.html"
    path.write_text(
        render(kind=kind, title=title, core=core, current=current, with_shim=with_shim),
        encoding="utf-8",
    )


def main() -> int:
    # Drop stale generator assets (bootstrap/jquery/overpass) from the reference tree.
    for name in STALE_REFERENCE_ASSETS:
        target = REFERENCE_DIR / name
        if target.is_dir():
            shutil.rmtree(target)

    ref_pages = [fname for fname, _ in REFERENCE_SCHEMAS]
    for fname in sorted(REFERENCE_DIR.glob("*.html")):
        name = fname.name
        if name == "index.html" or name in ref_pages:
            reskin(fname, "reference", name)
        else:
            print(f"warning: unexpected reference page {name}; left alone", file=sys.stderr)

    gal_pages = dict(GALLERY_PAGES)
    for fname in sorted(GALLERY_DIR.glob("*.html")):
        name = fname.name
        if name == "index.html" or name in gal_pages:
            reskin(fname, "gallery", name)
        else:
            print(f"warning: unexpected gallery page {name}; left alone", file=sys.stderr)

    print(
        f"reskinned {len(list(REFERENCE_DIR.glob('*.html')))} reference pages, "
        f"{len(list(GALLERY_DIR.glob('*.html')))} gallery pages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

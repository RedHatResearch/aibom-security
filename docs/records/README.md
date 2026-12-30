# Evidence records for AI BOM assessments

> [!IMPORTANT]
> Status: draft. Names under `urn:aibom:` are unregistered, nothing is certified, and field names can change. The specification and contracts are normative; generated artifacts are build outputs.

## What this pack is

One envelope for machine-checkable assessments of AI-system components. The envelope has exactly two record kinds:

- a **run** records an execution and its observation: method, inputs, status, coverage, and a typed result.
- a **decision** applies a claim and a policy to one or more cited runs and records an outcome.

Observation and judgment are separate. A run is evidence about what was done. A decision is a judgment relative to a claim and policy. Neither establishes that a claim is true.

New here? Start with the [Quickstart](quickstart.md), which walks case 1 end to end.

## Specification

- [Core envelope](assessment-record-v1.md) — the two-kind record, typed results, registry resolution, versioning, verification, trust boundaries, and OpenSSF Model Signing as an authenticity layer.
- [Contracts](contracts/) — six assessment contracts: [lineage](contracts/lineage.md), [licence](contracts/licence.md), [CVE](contracts/cve.md), [MCP](contracts/mcp.md), [skills](contracts/skills.md), [benchmark](contracts/benchmark.md).
- [Validation is two layers](validation-layers.md) — envelope JSON Schema validation versus contract and registry semantics, with worked fixture examples.

Each contract defines its result types, decision procedure, evidence requirements, scopes, and unknown handling. The core envelope does not define domain payloads.

## Machine pack

`provenancebench/records/` holds the generated artifacts:

| Directory | Contents |
|---|---|
| `schemas/` | 15 JSON Schemas: envelope, registry, contract, and per-contract run/decision payload schemas |
| `contracts/` | 6 machine-readable contract artifacts (JSON) carrying the decision semantics |
| `policies/` | Crosswalk, per-domain policies, and rulesets |
| `registry/` | Result-type registry mapping (kind, type, version) to schemas and contracts |
| `fixtures/` | Valid/invalid fixtures, six lineage cases, and a digest-addressed artifact store |
| `sources/` | Real tool outputs collected from Grype, ScanCode, Cisco mcp-scanner, SkillSpector, lm-evaluation-harness, Cisco Model Provenance Kit, and OpenSSF Model Signing |
| [examples-gallery/](examples-gallery/) | Generated annotated HTML gallery of every fixture (valid and invalid), one page per domain |
| `reference/` | Generated schema reference (js_offline HTML) |

The Hub snapshot file sets hashed for `rep:manifest` are unfiltered per core §4.2. Local `.cache/` download bookkeeping lives under the `.work/` staging directory outside the artifact root, so it is absent from the hashed file set by root boundary, not by filtering.

## Try it

From the repository root:

```bash
uv sync --all-packages

uv run pbench-records verify
# pbench-records: verification passed (14 contract examples)

uv run pbench-records generate --check
# pbench-records: generated tree is current
```

Verification is offline; no URI is dereferenced. `verify` builds every artifact in memory and checks the fixtures, registry, and record ids against the generated tree. The fixtures live in [the fixture index](../../provenancebench/records/fixtures/index.json); a decision the reader can open and read is [valid/lineage/cases/case-1.json](../../provenancebench/records/fixtures/valid/lineage/cases/case-1.json). To see verification fail, copy that directory, change a decision outcome in the copy, and re-run with `--fixture-dir` pointing at it. What the two layers each catch is explained in [Validation is two layers](validation-layers.md).

## Mermaid on GitHub

GitHub renders Mermaid in fenced code blocks across issues, PRs, discussions, wikis, and Markdown files. As of December 2026 every type used here renders on github.com; GitHub does not publish a per-type compatibility list, so check fenced-diagram rendering on GitHub after publishing.

Consequences for the diagrams in this pack:

- Every type used here (`stateDiagram-v2`, `flowchart`, `erDiagram`, `mindmap`) renders on github.com today.
- C4 and `requirementDiagram` were not used; both render, but neither fits this material better than the chosen types (C4 is for software architecture; requirements diagrams duplicate what the spec's tables already do).
- Kept to plain ASCII, no `class`/`style` directives, no fancy Unicode, since GitHub sanitizes some constructs and the blocks may be moved into issues or the wiki.

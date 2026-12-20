# Evidence records for AI BOM assessments

> [!IMPORTANT]
> Status: draft. Names under `urn:aibom:` are unregistered, nothing is certified, and field names can change. The specification and contracts are normative; generated artifacts are build outputs.

## What this pack is

One envelope for machine-checkable assessments of AI-system components. The envelope has exactly two record kinds:

- a **run** records an execution and its observation: method, inputs, status, coverage, and a typed result.
- a **decision** applies a claim and a policy to one or more cited runs and records an outcome.

Observation and judgment are separate. A run is evidence about what was done. A decision is a judgment relative to a claim and policy. Neither establishes that a claim is true.

## Specification

- [Core envelope](assessment-record-v1.md) — the two-kind record, typed results, registry resolution, versioning, verification, trust boundaries, and OpenSSF Model Signing as an authenticity layer.
- [Contracts](contracts/) — six assessment contracts: [lineage](contracts/lineage.md), [licence](contracts/licence.md), [CVE](contracts/cve.md), [MCP](contracts/mcp.md), [skills](contracts/skills.md), [benchmark](contracts/benchmark.md).

Each contract defines its result types, decision procedure, evidence requirements, scopes, and unknown handling. The core envelope does not define domain payloads.

## Machine pack

`provenancebench/records/` holds the generated artifacts:

| Directory | Contents |
|---|---|
| `schemas/` | 15 JSON Schemas: envelope, registry, contract, and per-contract run/decision payload schemas |
| `contracts/` | 6 machine-readable contract artifacts (JSON) with complete decision semantics |
| `policies/` | Crosswalk, per-domain policies, and rulesets |
| `registry/` | Result-type registry mapping (kind, type, version) to schemas and contracts |
| `fixtures/` | Valid/invalid fixtures, four lineage cases, and a digest-addressed artifact store |
| `sources/` | Real tool outputs collected from Grype, ScanCode, Cisco mcp-scanner, SkillSpector, lm-evaluation-harness, Cisco Model Provenance Kit, and OpenSSF Model Signing |

[examples/](examples/) holds byte-identical mirrors of the machine pack's valid records and its three carriers.

## Verification

```bash
uv run pbench-records generate          # regenerate from source
uv run pbench-records verify            # validate schemas, fixtures, registry, ids
uv run pbench-records generate --check  # byte-compare against expected tree
uv run pytest -m "not network"          # full offline suite
```

Verification is offline. No URI is dereferenced. Unknown result types are readable but `unsupported`; missing evidence is `indeterminate`; neither is a negative assessment.

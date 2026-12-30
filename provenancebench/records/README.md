# ProvenanceBench Records

Machine pack for the AI-BOM assessment record. Generated from the specification in `docs/records/`.

## Layout

| Directory | Contents |
|---|---|
| `schemas/` | 15 JSON Schema 2020-12 documents: envelope, registry, contract, and per-contract run/decision payloads |
| `contracts/` | 6 machine-readable contract artifacts (JSON) with complete decision semantics |
| `policies/` | Crosswalk, per-domain policies, rulesets |
| `registry/` | Result-type registry index |
| `fixtures/` | Valid/invalid fixtures, four lineage cases, digest-addressed artifact store |
| `sources/` | Real tool outputs from Grype, ScanCode, Cisco mcp-scanner, SkillSpector, lm-eval, Cisco MPK, OMS |
| `carrier-*.json` | in-toto Statement, direct DSSE, and CycloneDX 1.6 carriers for case-1 |

## Commands

```bash
uv run pbench-records generate          # regenerate from source
uv run pbench-records verify            # validate schemas, fixtures, ids
uv run pbench-records generate --check  # byte-compare (determinism)
```

All artifacts are deterministically generated from `pbench.records.authoring`. Never edit generated files directly; change the authoring source and regenerate.

The three `carrier-*.json` files are built from the case-1 decision with `pbench.records.carriers` and are not part of the `generate` tree. Their signatures are fixed, labelled placeholders; verification reports `authenticated: False`, and a trust layer must replace them before issuer identity matters.

Verification is offline. URIs are identifiers, not fetch targets. Unknown result types hold `unsupported`; missing evidence holds `indeterminate`; neither is a negative assessment.

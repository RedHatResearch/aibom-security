# Validation is two layers

A record passes through two validation layers. Layer 1 checks the bytes against JSON Schema. Layer 2 checks the semantics against the assessment contracts and the registry. The pack's `verify` runs both: layer 1 uses the 15 schemas in [the machine pack](README.md#machine-pack); layer 2 is the decision procedures, reason vocabularies, and mode requirements defined by the [envelope specification](assessment-record-v1.md) and the [lineage contract](contracts/lineage.md).

A record can be schema-valid and still not accepted. Schema validation says the members and types are well formed. Acceptance additionally requires the record to be internally consistent, correctly bound, and derived from a run under the rules of its contract.

| Layer | What is checked | Where defined |
|---|---|---|
| 1. Envelope schema | Structure: closed member sets, types, per-contract payload shapes | The 15 JSON Schemas in `provenancebench/records/schemas/` |
| 2. Contract and registry semantics | Decision procedures, reason vocabularies, mode requirements, cross-record binding | [Envelope §8](assessment-record-v1.md) and the six contracts in [contracts/](contracts/) |

Layer 1 is quick to explain: the envelope is closed, every member has a type, and each contract's run and decision payloads have their own schema. A record with an unknown top-level member or an unknown payload member fails here (`invalid/envelope-unknown-member.json` and `invalid/cve-unknown-payload-member.json` in [the fixture index](../../provenancebench/records/fixtures/index.json)).

Layer 2 is where most of the pack's rules live. The contract for a record's result type defines how a consumer derives `satisfied`, `contradicted`, or `inconclusive` from the cited runs, and when it MUST abstain. The registry pins which `(kind, type, version)` maps to which schema and contract. A layer-2 failure is a record that parses and validates but says something its own evidence contradicts.

## Two examples

**Fails layer 2, passes layer 1.** [`invalid/lineage-score-outcome-mismatch.json`](../../provenancebench/records/fixtures/invalid/lineage-score-outcome-mismatch.json) is a descent decision whose score sits inside the abstention band while `decision.outcome` says `satisfied`. Every member is present and every type is correct, so layer 1 passes. The [lineage contract §6.5](contracts/lineage.md#65-mapping-score-to-outcome-and-gate) forbids a decisive outcome from an in-band score, so layer 2 rejects it with `score_outcome_inconsistent`.

**Conformant but inconclusive.** [`valid/lineage/cases/case-3.json`](../../provenancebench/records/fixtures/valid/lineage/cases/case-3.json) is a decision whose run recorded `cannot_analyse` with reason `probe_unavailable`. The record is schema-valid, its bindings resolve, and its outcome follows the contract: the decision is `inconclusive`. It holds, and holding is correct behavior. The pack distinguishes such a valid abstention from a rejection.

This is also where `unsupported` and `indeterminate` arise, and neither is negative. `unsupported` means the consumer does not understand a required result type, schema, contract, or extension ([envelope §8.1](assessment-record-v1.md)). `indeterminate` means required evidence or policy bytes could not be resolved. A record a consumer cannot read is not a failed record.

## Why two layers

Layer 1 is generic: one envelope schema plus per-contract payload schemas cover every record, and a consumer with no domain knowledge can run it. Layer 2 needs the contract. The same envelope carries six assessment domains, and each contract's decision procedure is its own document. A gate that merges them would force schema authors to encode semantics in JSON Schema, which JSON Schema cannot express, or force contract authors to restate structure.

The two layers also fail differently. A layer-1 failure means the producer emitted malformed bytes. A layer-2 failure usually means the producer's judgment disagrees with its own observation. The [fixture index](../../provenancebench/records/fixtures/index.json) records which layer each invalid fixture targets, in its `layer` field. The index's `layer` field is finer-grained: `parse`, `envelope`, `schema`, and `id` are layer 1; `contract` is layer 2.

## Try it

The pack verifies offline. From the repository root:

```bash
uv sync --all-packages
uv run pbench-records verify
# pbench-records: verification passed (14 contract examples)
uv run pbench-records generate --check
# pbench-records: generated tree is current
```

`verify` builds every artifact in memory and compares it against the generated tree, including every fixture. `generate --check` byte-compares the tree against a fresh build. To see `verify` fail, copy the fixtures directory, change a decision outcome in the copy, and re-run:

```bash
uv run pbench-records verify --fixture-dir /path/to/copied-fixtures
# pbench-records: generated files failed verification:
# drift: /path/to/copied-fixtures/valid/lineage/cases/case-1.json
```

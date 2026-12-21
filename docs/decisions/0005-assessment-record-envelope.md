# ADR-0005: Two-kind assessment-record envelope

Status: accepted · Date: 2026-12-20 · Supersedes: ADR-0004 (record-shape clauses only) · Amended by ADR-0006 (claim model and subject shape only) · Related: ADR-0002

## Context and Problem Statement

Issue #78 requires a machine-checkable verdict record for AI-BOM lineage claims. The first prototype (ADR-0004, commit 87ec41e) used a single envelope with seven record kinds, per-payload-type profile schemas, and a monolithic checker. An adversarial review of the prototype against prior art (in-toto, SLSA VSA, RATS, OSCAL, SARIF, CloudEvents, FHIR, SCITT measurement capsule, Every Eval Ever) found that the profile mechanism conflated naming, validation, semantics, and discovery, and that four of six profiles had no gate-enforced semantics.

## Decision Outcome

The record pack is rebuilt from a specification with a two-kind envelope:

1. **`run`** records an execution and its observation.
2. **`decision`** records a policy judgment over one or more cited runs.

Domain semantics live in **assessment contracts**, one per check domain (lineage, licence, CVE, MCP, skills, benchmark). Each contract defines result types, decision procedures, evidence requirements, scopes, and unknown handling. The envelope never carries domain fields.

Key properties:

- `payload` becomes `result` with `type` (semantic URI), `typeVersion`, optional `schema` (JSON Schema reference with digest), and `value` (typed payload).
- `result.type` is distinct from the schema `$id`; a registry maps between them.
- Contracts are JSON artifacts with exact-byte digests; Markdown prose is informative.
- Consumer processing statuses (`unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, `conflict`) are never decision outcomes.
- Unknown result types are readable but `unsupported`; missing evidence is `indeterminate`.
- OpenSSF Model Signing is an authenticity layer, never an assessment verdict.
- Verification is offline; no URI is dereferenced.
- The crosswalk is a policy artifact pinned by exact bytes, not a code table.

## Consequences

Good, because observation and judgment are structurally separated, every decision cites a real run, and a consumer can always tell what backs a verdict.

Bad, because all record IDs change, all carriers regenerate, and external consumers (k8s-aibom, CSOAI) must re-pin their fixtures.

## Replaces

ADR-0004's record-shape clauses (contract items 2–7, 10) are superseded by this ADR and the specification. ADR-0004's benchmark rounds, pre-registration, and pair-registry invariants stand unchanged.

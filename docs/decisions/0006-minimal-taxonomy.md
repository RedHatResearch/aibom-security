# ADR-0006: Minimal taxonomy — mode-keyed claims, open transformation vocabulary, kindless subjects

Status: accepted · Date: 2026-12-21 · Amends: ADR-0005 (claim model and subject shape only) · Related: ADR-0004, in-toto attestation #28

## Note on scope

This ADR amends the claim model, the vocabulary of assessed relations, and the subject shape. The two record kinds, the three decision outcomes, the consumer-status vocabulary, and the offline verification model are unchanged. The spec edit must also amend the crosswalk entry and compatibility-map semantics, the per-mode claim requirements, the duplicate-subject rule, and the supersession and conflict scope tuples, because all of them reference the claim-class label or the subject category member. Those amendments are listed in the blast radius.

## Context and Problem Statement

The v1 lineage contract requires a claim-class label — A1, A2, A3a, A3b, or A4 — in a dedicated claim parameter. The label is load-bearing in the current contract: it constrains the predicate (§2.2), keys the crosswalk rows and the compatibility map (§4.1–4.2), selects per-class claim requirements such as the quantization recipe and the transform group (§5.2), and drives entailment (§7). The label is also redundant with machinery the specification already has: the predicate URNs and the open `transformationClass` token duplicate part of what the label encodes.

Three problems motivate removing it. First, a closed relation vocabulary would require a spec revision for each new transformation technique, including pruning, distillation, and MoE upcycling. Second, the A-labels are a private vocabulary a reader must memorize; predicates and transformation classes already carry most of the semantics. Third, the subject category member re-invents a component taxonomy that in-toto shelved: in-toto attestation issue #28 discussed a subject content-type field after the OCI confusion attack (CVE-2021-41190) and closed it because the complexity outweighed the demonstrated benefit. A digest-construction use case from that thread later became the `goModuleH1` digest algorithm instead of a subject field. TAIBOM (arXiv 2510.02169) argues that CycloneDX represents AI datasets flatly and lacks dataset relationships and training-role semantics, which is further evidence that component-category fields age badly in this space.

The epistemic point underneath: the specific transformation is not a claim-level decision. What determines a record's semantics is the epistemic mode of the assessment, and the mode carries the per-class requirements the label carries today.

Removing the subject category member is not local. The envelope makes required subject roles, category labels, and representation types part of what every contract must state, the duplicate-subject rule includes the category label in its tuple, and the supersession scope includes the category labels. This ADR resolves the taxonomy question before that regeneration begins.

## Decision Outcome

1. **Replace the A1–A4 labels with a claim-side `mode` parameter.** The label parameter is removed. The claim gains a `mode` member from a closed set: `identity`, `recipe`, `correspondence`, `descent`, `composition`. The mode carries every class-conditional requirement the label carries today: `recipe` requires a pinned quantization-or-transform recipe, `correspondence` requires a transform group, `descent` requires a reference set and a transformation witness for `satisfied`. The predicate constrains the allowed modes: `identical-content:1` requires `identity`, `quantized-from:1` requires `recipe`, `descends-from:1` permits `recipe`, `correspondence`, `descent`, or `composition`. *Rationale:* the predicate alone cannot select the claim-side requirements, because `descends-from` spans four classes with different mandatory inputs; a claim-side mode keeps one vocabulary and removes the label layer.

2. **Open the transformation vocabulary; keep contradictability in the mode and entailment rules.** `result.value.relation` becomes the assessed mode, matching the claim's mode. The specific transformation (quantization, pruning, fine-tuning, merging) lives in `transformationClass`, which stays an open token, plus method registrations. Contradictability attaches to the mode together with the claim parameters and the crosswalk entailment rules, not to the predicate alone: `recipe` is contradictable when the test is exhaustive and the calibration gates hold; `descent` is decisive under the §7.2 entailment cases, including the limited contradiction cases the contract already defines; `correspondence` is abstain-only; `composition` is non-decisive in v1. A new technique inside an existing mode needs an authorized method registration, calibration coverage for its `transformationClass`, a crosswalk policy version when its declared term is new, and a transformation witness where the mode requires one. A new epistemic mode requires a versioned contract change. If the producer cannot analyse the transformation, the run is `cannot_analyse` and the decision is `inconclusive`. If the consumer lacks semantics it must understand, it returns `unsupported` and abstains. Neither is a decision outcome.

3. **Keep identity claims off the crosswalk.** The crosswalk maps declared relation triples for non-identity claims to the `quantized-from` and `descends-from` predicates. Identity claims keep the reserved `urn:aibom:identity:1` declaration and the distinct identity path, as the contract already requires. The compatibility map may name `identity`; the crosswalk entries may not.

4. **Route residual claims explicitly.** The former A4 catch-all covered composite and merge claims, membership claims, copying claims, and unspecified derivation. Composite and merge claims take mode `composition`, which is non-decisive in v1. Membership, copying, and unspecified derivation fit no v1 mode, so a producer cannot emit a conforming lineage run for them; the decision is `inconclusive` with reason `relation_unmapped` or the contract's applicable reason, on a run that records `cannot_analyse` or `out_of_scope` only where a method actually ran or refused. A known predicate with an unmapped declared term is a valid `inconclusive` decision, not a consumer `unsupported` status. Consumer `unsupported` is reserved for unknown semantics: an unknown predicate, result type, schema, contract, or critical extension. *Rationale:* the v1 A4 label silently absorbed claims the contract could not assess; the edit makes each residual path's routing explicit.

5. **Remove the category member from subjects.** Subjects carry `role`, `type` (a representation URI), `digest`, and optional `locator` and `mediaType`. Contracts gate on representation types. Domain context for a generic representation (a `rep:manifest` of what?) comes from the contract that assesses it and from the claim parameters, which already pin the candidate digests; no registry change is needed. Cross-contract grouping uses the contract id and subject digests. *Rationale:* subject binding compares role, representation type, and digest; the category label is a second, weaker typing axis, and in-toto's subjects work without one.

6. **Enrich the schemas with self-documentation.** All 15 generated schemas gain `description` fields on every object and property, authored in the authoring source and never hand-edited. Descriptions are versioned and regenerated with the schema structure, so they cannot be left behind in a separate hand-edited artifact.

### Blast radius

The change requires one coordinated specification and pack revision. The spec edit amends: the claim-parameter requirements (the mode parameter replaces the label parameter), the crosswalk entry tuple and the `relationClaims` shape (entries key on modes and retain depth, direction, blocked, and equivalence), the duplicate-subject rule (the tuple loses the category member), and the supersession and conflict scope tuples (likewise). Regeneration covers the authoring source, the 15 schemas, the 6 machine contracts, the crosswalk policy, and all fixtures, which re-seal under new content-addressed ids. Carriers rebuild from case-1, docs mirrors are re-copied, and consumer tests update. No external consumer has re-pinned the post-ADR-0005 pack yet, so this is the cheapest possible moment.

## Consequences

Good, because one vocabulary replaces the label layer: a claim carries a predicate and a mode, and runs and decisions carry the mode and `transformationClass`. The maintenance treadmill is gone: a new transformation technique inside an existing mode is a data change, not a schema change. Removing the category member brings subjects closer to in-toto's digest-bound subject model, which eases mapping in carriers.

Bad, because records get more abstract: a reader combines the mode with `transformationClass` instead of recognizing one relation word. All record ids change again, and every fixture, carrier, and mirror must be regenerated and re-sealed. External integrations must re-pin before verification, or their existing digest pins will fail verification. Membership, copying, and unspecified-derivation claims lose the A4 label that silently absorbed them; producers can no longer emit runs for them, and their decisions are explicitly `inconclusive`. That is a behavior change from both the prototype claim table and the v1 contract, and it must be documented as such so the new abstentions are not read as new negative evidence.

## Open question

Resolved 2026-12-21: composition is kept. It stays in the initial mode set as a non-decisive mode, so composite and merge claims keep a conforming representation rather than routing through the residual `inconclusive` path until a calibrated method exists. The predicate-to-mode constraint and the class-to-mode mapping are updated accordingly: `urn:aibom:lineage:predicate:descends-from:1` permits `recipe`, `correspondence`, `descent`, or `composition`, and the former A4 composite/merge class migrates to `composition`.

## Revisit when

- A standards body defines a normative transformation-relation vocabulary. The crosswalk is a policy artifact pinned by exact bytes; a normative vocabulary would become a crosswalk target, not a replacement for it.
- A calibrated method for composition exists. New contract rules would be required before composition claims could become decisive.
- A transparency-log extension is standardized for assessment records. Freshness and replay protection are desirable but out of scope here; a standard mechanism would upgrade the lifecycle and trust rules without changing the envelope.

## Related

- [ADR-0005](0005-assessment-record-envelope.md) — the two-kind envelope this ADR amends.
- in-toto attestation [issue #28](https://github.com/in-toto/attestation/issues/28) — the subject content-type discussion this ADR follows.
- TAIBOM ([arXiv 2510.02169](https://arxiv.org/abs/2510.02169)) — AI-BOM provenance framing.

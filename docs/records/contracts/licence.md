# Licence Assessment Contract

> Envelope specification: [Assessment Record v1](../assessment-record-v1.md). This document is the normative licence assessment contract for that envelope; the envelope owns generic record structure, resolution, trust, and lifecycle mechanics.

**Status:** Draft for review. All `urn:aibom:` identifiers, `application/vnd.aibom.*` media types, schema URIs, policy URIs, and example digests in this document are proposed, unregistered, and illustrative. This contract is not legal advice and does not encode a jurisdiction's licence law.

## 1. Scope and conformance

### 1.1 Purpose

This contract governs licence evidence extraction and scanning (`run`) and policy judgments over that evidence (`decision`) using the AI-BOM assessment-record envelope. It covers declared licence metadata, licence files, SPDX documents, BOM licence fields, and scanner output for a base/candidate pair of model artifacts.

A `run` records what was read, where it was read, which method and implementation read it, and how much of the selected source population was examined. A `decision` applies a claim and a digest-pinned policy to one or more runs. A run does not contain a policy outcome. A decision does not replace the observations in its cited runs.

A single licence string for one component is BOM metadata and does not, by itself, require a decision record.

### 1.2 Non-goals

This contract does not define:

- a legal conclusion of infringement, licence validity, enforceability, or "laundering";
- a general SPDX licence-compatibility matrix, licence-list version, exception semantics, or choice-of-licence resolution;
- a weight-level lineage algorithm;
- a vulnerability, benchmark, MCP, or skills assessment; or
- a requirement to fetch any URI at verification time.

The policy supplies the licence sets and compatibility relation. The contract supplies deterministic evaluation and evidence rules only.

### 1.3 Conventions

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in BCP 14 [RFC2119] [RFC8119] when, and only when, they appear in all capitals.

`Digest`, `RecordId`, `Version`, `DateTime`, `Coverage`, `ResourceRef`, `RecordRef`, `EvidenceRef`, and the envelope members have the meanings defined by the assessment-record core. In particular:

- `Digest` is `{"alg":"sha256","value":"<64 lowercase hex>"}`;
- `RecordId` is `sha256:<64 lowercase hex>`;
- coverage counts are JSON unsigned integers, not strings;
- record ids are computed over the RFC 8785 canonical record with only top-level `id` removed;
- every locator is a URI string: `Subject.locator`, `ResourceRef.uri`, `EvidenceRef.uri`, `LicenceSource.uri`, and `ToolIdentity.uri` are URIs, and the structured/object locator forms permitted by the legacy profile are superseded and MUST NOT be emitted; a non-URI locator is `invalid`; and
- verification is offline.

### 1.4 Conformance

A conformant producer MUST emit records that satisfy the envelope, this contract, and the applicable result schemas. A conformant consumer MUST implement this contract before accepting its outcomes. A consumer that does not implement this contract MUST return `unsupported` and abstain; it MUST NOT treat the record as a negative assessment.

A decision's `decision.outcome` is authoritative only after the core binding, trust, semantics, evidence, and lifecycle checks succeed. `unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` are consumer processing statuses and MUST NOT be written as decision outcomes.

## 2. Identifiers, result types, and artifacts

### 2.1 Contract identity

The contract identifier is:

```text
urn:aibom:contract:licence:1
```

The initial exact version is `"1.0"`. `contract.digest` covers the complete contract bytes. `contract.mediaType` identifies those bytes, for example `text/markdown` for this document.

A decision MUST carry this `contract` reference. A run MAY carry it. If a run omits it, a consumer MUST accept the contract-less observation only when the trust policy permits contract-less observations and a trusted contract set establishes the exact result type, version, schema, and this same contract identity and semantics; otherwise the consumer MUST return `unsupported` or `indeterminate` and abstain. If a run carries the reference, a decision relying on that run MUST use the same contract `id`, `version`, and `digest`; otherwise the decision is `unsupported` for that evidence.

### 2.2 Result types and schema identifiers

The result type URI is not the schema `$id`.

| Record kind | Result type URI | Initial `typeVersion` | Payload meaning |
|---|---|---|---|| `run` | `urn:aibom:result:licence-run:1` | `"1.0"` | Licence observations, source locations, tool/method readback, subject/input readback, and coverage |
| `decision` | `urn:aibom:result:licence-decision:1` | `"1.0"` | Derived licence facts, violation count, violated rules, and derivation-evidence status |

The run schema `$id` is:

```text
https://example.org/schemas/aibom/licence-evidence/v1
```

The decision schema `$id` is:

```text
https://example.org/schemas/aibom/licence-decision/v1
```

Each is a JSON Schema draft 2020-12 document validating only `result.value`. `result.schema.digest` is over the exact schema bytes. A result type registered for `run` MUST NOT appear on a `decision`, and vice versa. Exact versions are pinned; a consumer MUST NOT substitute a newer or older type, schema, or contract.

For version 1.0 the permitted schema digest for each result type is the digest of the exact schema document whose `$id` and version are given above; no other schema digest is permitted. `result.schema` is OPTIONAL only when a trusted registry entry or trusted contract set supplies that identical schema digest; schema-less operation is not permitted for a must-understand assessment. A run without `contract` follows the trust/registry rule in Section 2.1; the decision's contract does not unilaterally supply the missing run semantics. Both result payloads are closed (`additionalProperties: false` on every object), every outcome-determining member is required as shown in Sections 4.1 and 5.1, and no payload extension point is defined for version 1.0. Vendor extensions use only the envelope `extensions` member under Section 7.2. The decision reason vocabulary in Section 5.9 is open; the violation-rule vocabulary and all enum-valued members are closed. This contract requires deterministic recomputation of every decision outcome by a consumer.

### 2.3 Claim predicate identifiers

| Predicate URI | Local name | Meaning |
|---|---|---|
| `urn:aibom:claim:licence-permits-derivative:1` | `licence_permits_derivative` | The candidate's observed licence facts are permitted for the claimed derivative use of the base under the policy |
| `urn:aibom:claim:licence-consistent:1` | `licence_consistent` | The observed base and candidate licence facts are consistent for the stated directional comparison under the policy |

`licence_consistent` is not a symmetric legal-compatibility judgment and does not, by itself, assert derivation.

## 3. Subjects, roles, and binding

### 3.1 Required subjects

Every licence run and decision MUST contain exactly two subject entries:

| Role | Kind | Representation | Meaning |
|---|---|---|---|
| `base` | `model` | `rep:manifest` | The artifact whose licence is the base side of the comparison |
| `candidate` | `model` | `rep:manifest` | The artifact whose licence is the candidate side |

Each subject MUST carry a digest. A locator alone does not bind bytes. The base and candidate MUST NOT be the same `role`/`kind`/`type`/`digest` entry duplicated.

The representation token `rep:manifest` has exactly one construction: the digest is the SHA-256 of the RFC 8785 canonical JSON of the sorted `{path, sha256}` entries for the model files, using the same entry shape and sort rule as the lineage contract. Here `path` is the repository-relative file path string and `sha256` is the lowercase hexadecimal digest of the exact file bytes. This is the same construction as the lineage contract's tested and candidate `rep:manifest`; licence and lineage references to `rep:manifest` are comparable only because the construction is identical, and only the same token may be compared. A different token, such as `rep:oms-root` or a deployment digest, is a different representation type and MUST NOT be compared with `rep:manifest`. A consumer holding another representation MUST use a separately verified binding record or a contract-defined binding rule. A `rep:manifest` digest does not, by itself, prove how the weights were produced.

For the lineage-decision derivation route in Section 5.4, the role and direction mapping is fixed:

- licence `candidate` = the lineage decision's `tested` subject `rep:manifest` digest;
- licence `base` = the lineage decision's `candidate` input `rep:manifest` digest; and
- the lineage decision's assessed relation (`result.value.relation`) MUST equal `claim.parameters.derivation.relation`.

The lineage `tested` subject is the artifact whose descent is under test, so it corresponds to the licence candidate; the lineage `candidate` input is the claimed parent, so it corresponds to the licence base. A lineage decision with more than one candidate input satisfies this route only when exactly one candidate manifest is the licence base and every other candidate is bound by a separately verified derivation attestation. Reversed or role-ambiguous mappings MUST NOT be accepted.

For `licence_permits_derivative`, and for `licence_consistent` when derivation is required, the base and candidate subject digests MUST be distinct. Identical digests establish byte identity, not a derivative transformation, and produce `inconclusive` with `derivation_not_distinct`.

### 3.2 Run inputs

A licence run MUST carry `run.inputs` containing one `base` and one `candidate` `ResourceRef`. Their `type` and `digest` MUST equal the corresponding subject entries. These references identify the artifacts read or compared; they are not a derivation claim.

Additional inputs MAY identify metadata snapshots, licence files, SPDX documents, BOMs, or scanner reports. Every additional input MUST have a role and a digest. Source artifacts used as licence evidence MUST also appear in top-level `evidence` as required by Section 4.5.

### 3.3 Binding to the deployed artifact

Before accepting a decisive decision, a consumer MUST bind the candidate subject digest to the artifact under evaluation and MUST bind the base subject digest to the artifact named as the base. Binding only by repository name, tag, model card, `base_model` string, architecture, or locator is insufficient.

When the consumer holds the artifact bytes for a required subject, it MUST recompute the `rep:manifest` digest under Section 3.1 and compare it to the subject digest; a mismatch is `invalid`. When it does not hold the bytes, it MUST require a separately verified binding record for that subject or return `unbound`. The core's general recommendation to recompute is a MUST for this contract's required subject roles.

An unbound decision is not negative evidence about the artifact in front of the consumer. The consumer returns `unbound` and abstains.

## 4. Run contract

### 4.1 Run result shape

A licence run MUST use result type `urn:aibom:result:licence-run:1`. Its `result.value` has the following logical shape. The result schema is closed: unknown members are `invalid`. `run.status` is one of `completed`, `cannot_analyse`, or `out_of_scope` as defined in Section 4.4, and the payload rules below apply to the exact status carried by the envelope.

```text
LicenceEvidenceValue = {
  "tool":         ToolIdentity,          // REQUIRED
  "subjects":     [Subject, ...],        // REQUIRED, exact readback of record.subjects
  "inputs":       [ResourceRef, ...],    // REQUIRED, exact readback of run.inputs
  "observations": [LicenceObservation, ...], // REQUIRED, see status rule below
  "attemptedSources": [AttemptedLicenceSource, ...], // CONDITIONAL, see below
  "coverage":     Coverage,              // REQUIRED, exact readback of run.coverage
  "notes":        string                 // OPTIONAL
}

AttemptedLicenceSource = {
  "kind":        "hub-metadata" | "licence-file" | "spdx-document" |
                  "bom" | "scan-report", // REQUIRED
  "uri":         URI,                    // REQUIRED, locator or URN
  "location":    string,                 // REQUIRED, selected path, pointer, range, or field
  "reason":      Token,                  // REQUIRED, why no verified observation exists
  "mediaType":   string,                 // OPTIONAL; omit when unknown
  "observedAt":  DateTime,               // OPTIONAL
  "unverifiedDigest": Digest             // OPTIONAL; bytes were seen but NOT verified
}

ToolIdentity = {
  "id":       URI,                       // REQUIRED
  "name":     string,                    // OPTIONAL, human-readable
  "version":  string,                    // REQUIRED, nonempty
  "digest":   Digest,                    // REQUIRED
  "uri":      URI,                       // OPTIONAL, locator
  "mediaType": string                    // OPTIONAL
}

LicenceObservation = {
  "subjectRole":  "base" | "candidate", // REQUIRED
  "status":       "observed" | "not_found" | "unparsed" | "unreadable", // REQUIRED
  "expression":   string | null,         // REQUIRED
  "basis":        "declared" | "concluded" | "normalized", // REQUIRED when observed
  "rawExpression": string,               // OPTIONAL; REQUIRED when normalized
  "source":       LicenceSource,         // REQUIRED
  "coverage":     Coverage               // OPTIONAL, scanner-internal detail
}

LicenceSource = {
  "kind":        "hub-metadata" | "licence-file" | "spdx-document" |
                  "bom" | "scan-report", // REQUIRED
  "uri":         URI,                    // REQUIRED, locator or URN
  "digest":      Digest,                 // REQUIRED, exact source bytes
  "mediaType":   string,                 // REQUIRED
  "location":    string,                 // REQUIRED, path, JSON Pointer, line range, or field name
  "evidenceRole": Token,                 // REQUIRED, matching top-level evidence role
  "observedAt":  DateTime                // OPTIONAL
}
```

`observations` cardinality depends on `run.status`:

- a `completed` run MUST contain at least one observation;
- a `cannot_analyse` or `out_of_scope` run MAY contain an empty `observations` array; and
- a run with an empty `observations` array MUST be `cannot_analyse` or `out_of_scope`, MUST carry at least one reason, and MUST NOT be cited as support for a decisive decision.

`attemptedSources` records selected sources that produced no verified observation. It is REQUIRED, possibly empty, on every `cannot_analyse` or `out_of_scope` run, MUST contain one entry for every selected source that was attempted without producing a verified observation, and MAY be present on a `completed` run. A `cannot_analyse` run with an empty `attemptedSources` MUST carry a reason explaining why no source was attempted. Each entry identifies the selected location and the failure reason. An attempted-source record is not evidence and MUST NOT be treated as an observation: it MUST NOT appear in `observations`, MUST NOT appear as an `EvidenceRef`, and MUST NOT satisfy Section 4.5 or any decisive-evidence requirement. Its optional `unverifiedDigest` records a digest computed over bytes that were received but not authenticated or not verified against the selected source; it is an assertion only and is excluded from evidence and scope. A source that was read, digest-verified, and parsed is an observation, not an attempted source.

`tool` identifies the implementation that produced the observations. `run.method` identifies the method semantics. Both are REQUIRED even when they name the same artifact. If `tool.id == run.method.id`, then `tool.version` and `tool.digest` MUST equal `run.method.version` and `run.method.digest`.

`subjects` MUST equal the top-level `subjects` array in role, kind, type, and digest. `inputs` MUST equal `run.inputs`. `coverage` MUST equal `run.coverage`. These readbacks make the typed observation self-contained; a mismatch is `invalid`. They do not substitute for the envelope members.

### 4.2 Observation semantics

- `observed` means the source was read and yielded the expression in `expression`. `expression` MUST be non-null.
- `not_found` means the selected source was read successfully but contained no licence statement for that side. `expression` MUST be null.
- `unparsed` means licence-related content was present but could not be represented as one expression accepted by this contract. `expression` MUST be null, and `rawExpression` SHOULD preserve the source text.
- `unreadable` means the source could not be read or parsed. `expression` MUST be null.

`basis` distinguishes the evidence:

- `declared`: the expression is copied from metadata or a BOM field;
- `concluded`: the expression is a scanner's conclusion for the artifact or file set;
- `normalized`: the expression was normalized from source text, and `rawExpression` preserves the original.

A declared expression MUST NOT be represented as a concluded licence, and a scanner conclusion MUST NOT be represented as the publisher's declaration. A consumer MUST NOT silently convert one basis into another.

Expressions are carried as source strings. Policy matching is exact, case-sensitive string matching over the effective expression. The contract does not resolve `OR` choices, simplify `AND`, interpret exceptions, or map a `LicenseRef-*` to a licence. A compound expression is classified only if the policy explicitly lists that complete expression.

### 4.3 Method and tool authorization

`run.method.id`, `version`, and `digest` MUST be authorized by the consumer's trust policy or by a trusted contract. `result.value.tool` MUST be authorized in the same way. A method version is publisher-defined; a consumer MUST NOT infer ordering across vendors.

A method or tool digest is an assertion unless the consumer possesses and verifies the implementation bytes, reproduces the implementation manifest, or trusts an attestation about it. A signature on the run does not prove that the named code executed.

### 4.4 Run status and coverage

`run.coverage` is REQUIRED by this contract even though the envelope makes it optional. Its `unit` MUST be `"sources"`.

- `total` is the number of source locations selected for inspection for the base and candidate sides, or `null` if that population is unknown.
- `examined` is the number of selected source locations successfully read, digest-verified, and parsed.
- `examined <= total` when `total` is non-null.
- Per-observation `coverage` MAY use another unit, such as `files`, to describe scanner internals. It MUST NOT replace source coverage in the outcome procedure.

`run.status` has the following meaning:

- `completed`: the method finished and produced the typed result. It MAY contain `not_found`, `unparsed`, or `unreadable` observations and MAY have partial coverage.
- `cannot_analyse`: the method could not produce a usable observation, for example because every selected source was unavailable, a required tool was unavailable, or an input digest did not match. It MUST carry at least one reason. When every selected source was unavailable, `observations` MUST be empty and `attemptedSources` MUST account for every selected source that was attempted.
- `out_of_scope`: the subject or source is outside this contract, for example a non-model subject or an unsupported representation. It MUST carry at least one reason.

A run with some usable observations and some failed selected sources SHOULD be `completed` with partial coverage rather than `cannot_analyse`. A run with no usable observation SHOULD be `cannot_analyse`.

A conformant failed run therefore has `run.status = "cannot_analyse"`, at least one run reason, `observations: []`, an `attemptedSources` entry per attempted source (or an empty array with a reason when nothing was attempted), `coverage.total` equal to the selected population and `examined: 0`, and no `EvidenceRef` for an unverified source. It MUST NOT fabricate an `observed` observation, a verified source digest, or an evidence entry. For example, if both selected metadata endpoints are unavailable, the run has two `attemptedSources` entries with `reason: "source_unavailable"`, `observations: []`, and `coverage: {"examined": 0, "total": 2, "unit": "sources"}`.

### 4.5 Run evidence

A run MUST carry top-level `evidence` containing an `EvidenceRef` for every `LicenceSource` used by an observation. The evidence `uri`, `digest`, and `mediaType` MUST equal the source values, and the evidence `role` MUST equal `source.evidenceRole`. The evidence digest MUST verify against the exact source bytes.

For scanner-produced conclusions, the run MUST also include the scanner report as evidence with role `tool-output`, and the report digest MUST be bound to the observations. For normalized expressions, the original text or document MUST be evidence.

Evidence establishes byte integrity only. It does not establish that the evidence is complete, truthful, independent, or legally relevant.

## 5. Decision contract

### 5.1 Decision result shape

A licence decision MUST use result type `urn:aibom:result:licence-decision:1`. Its `result.value` has the following logical shape. The result schema is closed: unknown members are `invalid`.

```text
LicenceDecisionValue = {
  "score":            Score | null,       // REQUIRED; null when no score is computable
  "violations":       [Violation, ...],  // REQUIRED, empty unless score >= 1
  "effectiveLicences": EffectiveLicences, // CONDITIONAL, see Section 5.6
  "derivation":       DerivationStatus,  // REQUIRED
  "notes":            string             // OPTIONAL
}

Score = {
  "value": uint,                         // non-negative integer, 0..2^53-1
  "unit":  "violations"
}

Violation = {
  "rule":      "candidate_denied" | "candidate_not_allowed" |
                "pair_not_compatible" | "restrictive_to_permissive",
  "base":      string,
  "candidate": string
}

EffectiveLicences = {
  "base":      string,
  "candidate": string
}

DerivationStatus = {
  "status": "not_required" | "established" | "not_established",
  "basis":  "lineage-decision" | "derivation-attestation" | "none",
  "evidence": [Digest, ...]              // digests of the EvidenceRef entries relied on
}
```

The score is a derived policy result, not an observation copied from a run. `decision.outcome` remains authoritative. `effectiveLicences`, when present, is derived readback and MUST equal the aggregation of the cited runs. `violations` MUST list exactly the rules counted by the score. A mismatch between `result.value`, the cited runs, and `decision.outcome` is `invalid`.

### 5.2 Claim parameters

`claim.parameters` MUST contain the complete effective parameters. Hidden defaults are not permitted.

```text
LicenceClaimParameters = {
  "baseRole":           "base",          // REQUIRED, fixed
  "candidateRole":      "candidate",    // REQUIRED, fixed
  "derivation": {
    "required": boolean,                 // REQUIRED
    "relation": string                   // REQUIRED when required=true
  },
  "acceptedBases":      ["declared" | "concluded" | "normalized", ...],
  "acceptedSourceKinds": ["hub-metadata" | "licence-file" | "spdx-document" |
                           "bom" | "scan-report", ...]
}
```

For `licence_permits_derivative`, `derivation.required` MUST be `true`. For `licence_consistent`, it MAY be `false`; when it is `true`, the derivation rules apply unchanged. `acceptedBases` and `acceptedSourceKinds` MUST be nonempty. An observation whose basis or source kind is not accepted cannot support a decisive outcome.

`claim.asserter`, when present, identifies whose claim is under test. `claim.source`, when present, identifies evidence of that claim. If `claim.asserter` is present, `claim.source` MUST be present. The decision issuer's signature alone does not authenticate `claim.asserter`; the source's own signature or trust path is required.

### 5.3 Policy parameters

`policy.parameters` MUST contain all of the following members, including empty arrays where a rule is not used:

```text
LicencePolicyParameters = {
  "permissive":      [string, ...],
  "restrictive":     [string, ...],
  "allowed":         [string, ...],
  "denied":          [string, ...],
  "compatiblePairs": [{"base": string, "candidate": string}, ...]
}
```

All entries are exact licence expressions. The arrays MUST NOT contain duplicates. `permissive` and `restrictive` MUST be disjoint. `allowed` and `denied` MUST be disjoint.

- `permissive` and `restrictive` are policy classifications, not statements of law.
- `allowed`, when nonempty, is an exhaustive allowlist for the **candidate** expression. An empty `allowed` means no allowlist rule.
- `denied` is a denylist for the **candidate** expression. An empty `denied` means no denylist rule.
- `compatiblePairs`, when nonempty, is an exhaustive ordered-pair relation for the two expressions. An empty array means no pair rule for `licence_permits_derivative`; the additional `licence_consistent` rule in Section 5.8 still applies.

A policy with overlapping or duplicate sets is invalid. A consumer MUST NOT accept a policy merely because its digest is internally consistent; its trust policy MUST authorize the policy identity, digest, or parameter bounds.

### 5.4 Evidence of derivation and the laundering boundary

A licence comparison does not establish that a candidate was derived from a base. A model card, `base_model` field, repository name, matching configuration, or similar name is claim evidence only. Weight digests establish artifact identity only.

Before a decisive `licence_permits_derivative` outcome, and before any presentation of a result as licence laundering or derivative relicensing, the decision MUST establish a relation between the exact base and candidate subject digests using at least one of the following:

1. **Lineage decision.** An `evidence` entry with role `lineage-decision`, `mediaType` equal to the assessment-record media type, and a valid `recordId`. The referenced decision MUST be current, authenticated, authorized, and accepted under a trusted lineage contract with outcome `satisfied`. Its bindings MUST match under the role mapping and representation construction in Section 3.1: its `tested` manifest MUST equal the licence candidate, its `candidate` input manifest MUST equal the licence base, and its assessed relation (`result.value.relation`) MUST equal `claim.parameters.derivation.relation`. A reference that does not resolve to an accepted lineage decision under a trusted lineage contract MUST NOT establish derivation.
2. **Derivation attestation.** An `evidence` entry with role `derivation-attestation` whose exact bytes are signed by an asserter authorized by the consumer's trust policy. The attestation MUST name both subject digests, their representation type, and the claimed relation. A publisher's unsigned model card does not satisfy this route. A candidate-publisher attestation is accountability evidence, not independent weight-level corroboration; the trust policy MUST decide whether it is sufficient.

The decision MUST set `result.value.derivation.status` to `established` only when one of these routes succeeds, and MUST identify the basis and evidence digests. Otherwise the outcome MUST be `inconclusive`, with `derivation_unproven` or `derivation_mismatch` as applicable, and `derivation.status` MUST be `not_established`.

For `licence_consistent` with `derivation.required=false`, `derivation.status` MUST be `not_required` and `basis` MUST be `none`. Such a decision MUST NOT be presented as evidence of derivative use.

The violation rule `restrictive_to_permissive` describes a policy violation. It is not, by itself, proof of intent, legal laundering, or infringement. A relying party that uses a separate "laundering" label MUST require the lineage-decision route and MUST NOT use that label for a metadata-only or publisher-attestation-only relation.

### 5.5 Decision evidence and observations

`observations` MUST contain at least one `RecordRef`, and every referenced record MUST be a licence `run`. For a decisive outcome, the decision issuer and every cited run issuer MUST be identical, matching the lineage contract's licence-preservation rule that a decisive licence decision cites a completed, issuer-matched run. A decision whose issuer differs from any cited run issuer is not decisive: the producer MUST NOT emit `satisfied` or `contradicted`, and a consumer MUST return `indeterminate` and abstain. An `inconclusive` decision MAY cite runs from other issuers; each issuer MUST still be authenticated and authorized under the trust policy.

Every cited run MUST:

- use the same contract and the same base/candidate subject role, kind, type, and digest pair;
- carry `run.inputs` matching those subjects;
- be resolvable, digest-valid, and authenticated as required by the trust policy;
- validate against its exact resolved result schema and the run payload rules of this contract, including readback, observation cardinality, and attempted-source rules; a schema-invalid or contract-invalid cited run is `invalid`; and
- have its subject bindings recomputed from the artifact bytes whenever the consumer holds those bytes, as required by Section 3.3.

For a decisive outcome, every cited run MUST be `completed`, satisfy the coverage rule in Section 5.6, and contribute observations accepted by the claim parameters. A decision MUST NOT cite a failed run while silently relying only on a successful one.

Top-level `evidence` MUST include the claim source when `claim.source` is present, the derivation evidence when required, and any additional evidence needed to authenticate those artifacts. Evidence references MUST resolve and verify. A withdrawn run MUST NOT support a decisive outcome.

### 5.6 Aggregation and coverage

The decision aggregates observations across all cited runs for each side independently.

`effectiveLicences` MUST be present exactly when both sides have one agreed, accepted observed expression after steps 1-4 of Section 5.7, regardless of whether a later derivation, policy-evaluability, or violation step succeeds; it MUST be absent otherwise. When present, `effectiveLicences.base` and `.candidate` MUST equal those two expressions, including on an `inconclusive` decision caused by a later step. When absent, the member MUST NOT be replaced by null or by a single-side value. Its contents MUST validate against the aggregation in every case.

For a decisive outcome:

1. Every cited run MUST have `run.coverage.unit == "sources"`, non-null `total`, `total > 0`, and `examined == total`.
2. Every observation for both sides MUST have `status == "observed"` and an accepted `basis` and `source.kind`.
3. For each side, all observed expressions across all cited runs MUST be identical. A `not_found`, `unparsed`, or `unreadable` observation, or two different observed expressions for one side, makes the outcome `inconclusive` with `licence_unobserved`, `licence_expression_unparsed`, `licence_source_disagreement`, or `coverage_incomplete` as applicable. The consumer MUST NOT select a preferred source.
4. The two effective expressions MUST satisfy the derivation requirement when applicable.

If one run is cited and the decision carries `decision.coverage`, it MUST equal that run's coverage. If several runs are cited, `decision.coverage` MAY be the component-wise sum of `examined` and `total` over the cited runs, with unit `sources`; if any total is null, decision coverage MUST be omitted. A mismatch is `invalid`.

### 5.7 Decision procedure

A producer MUST apply the following procedure in order. A consumer MUST be able to recompute the same result from the cited runs and policy parameters.

1. **Claim and policy shape.** If the predicate is not one of the two supported predicates, or required claim/policy parameters are absent or invalid, the claim is not assessable under this contract. A producer MUST NOT emit a decisive outcome. A consumer treats a malformed policy or unsupported parameter as `invalid` or `unsupported`, not as `contradicted`.
2. **Run usability.** If any cited run is not `completed`, the outcome MUST be `inconclusive`, the score MUST be null, and reasons MUST include `run_not_completed`. If a run is `out_of_scope`, reasons MUST include `out_of_scope`.
3. **Observation usability.** If coverage is incomplete, a required source kind or basis is not accepted, or a side has no usable observation, the outcome MUST be `inconclusive`, the score MUST be null, and reasons MUST include the applicable code from Section 5.9.
4. **Source agreement.** If observations for one side disagree, the outcome MUST be `inconclusive`, the score MUST be null, and reasons MUST include `licence_source_disagreement`.
5. **Derivation.** If derivation is required and not established under Section 5.4, the outcome MUST be `inconclusive`, the score MUST be null, and reasons MUST include `derivation_unproven`, `derivation_mismatch`, or `derivation_not_distinct`.
6. **Policy evaluability.** Apply the evaluability rules in Section 5.8. If the policy is underdetermined for the effective expressions, the outcome MUST be `inconclusive`, the score MUST be null, and reasons MUST include `policy_parameters_missing`, `compatibility_policy_missing`, or `licence_class_unclassified`.
7. **Violation count.** Evaluate the rules in the fixed order below and place one entry in `violations` for each failed rule:
   1. `candidate_denied`: `candidate` is in `denied`;
   2. `candidate_not_allowed`: `allowed` is nonempty and `candidate` is not in `allowed`;
   3. `pair_not_compatible`: `compatiblePairs` is nonempty and the ordered pair `(base, candidate)` is not listed;
   4. `restrictive_to_permissive`: both `permissive` and `restrictive` are nonempty, `base` is in `restrictive`, and `candidate` is in `permissive`.
8. **Fact consistency.** If `permissive` and `restrictive` are both present, `base` is in `restrictive`, `candidate` is in `permissive`, and `score.value` is `0`, the record is `invalid` with reason `licence_facts_inconsistent`. This is the old invariant restored: under those policy sets the `restrictive_to_permissive` rule MUST have failed, so a zero count contradicts the facts and policy. This is a consumer processing status, not a decision outcome; a producer MUST NOT emit such a record.
9. **Outcome.** If no rule failed, `score.value` is `0` and `decision.outcome` MUST be `satisfied`. If one or more rules failed, `score.value` is the number of failed rules and `decision.outcome` MUST be `contradicted`. A score of `0` with `contradicted`, a positive score with `satisfied`, or a non-null score with `inconclusive` is `invalid`.

The score is a count of failed policy rules, not a count of files, licences, or legal violations. A policy that makes several rules fail can produce a score greater than one.

### 5.8 Predicate-specific evaluability

For both predicates, a rule whose controlling array is empty is inoperative. A nonempty `denied` with a candidate outside the set, a nonempty `allowed` with a candidate inside the set, or a nonempty `compatiblePairs` with the pair listed does not by itself make the policy underdetermined.

For `licence_permits_derivative`, at least one of the following MUST be operative, otherwise the outcome is `inconclusive` with `policy_parameters_missing`:

- `allowed` is nonempty;
- `denied` is nonempty;
- `compatiblePairs` is nonempty; or
- both `permissive` and `restrictive` are nonempty.

For `licence_consistent`, at least one of the following MUST be operative, otherwise the outcome is `inconclusive` with `policy_parameters_missing`; an empty policy is not a valid no-op:

- `allowed` is nonempty;
- `denied` is nonempty;
- `compatiblePairs` is nonempty; or
- both `permissive` and `restrictive` are nonempty.

For `licence_consistent`:

- If the effective expressions differ and `compatiblePairs` is empty, the outcome MUST be `inconclusive` with `compatibility_policy_missing`. Equality of two different permissive or restrictive labels is not a compatibility proof.
- If the expressions are equal, the pair rule is not required, but the operative-rule requirement above still applies; the candidate allow/deny rules and the restrictive-to-permissive rule still apply.
- If `compatiblePairs` is nonempty, rule 7.3 applies.

When both `permissive` and `restrictive` are nonempty and the base and candidate expressions differ, both expressions MUST belong to their union. If either does not, the restrictive-to-permissive rule cannot be evaluated and the outcome MUST be `inconclusive` with `licence_class_unclassified`. When the expressions are equal, that rule is necessarily false because the sets are disjoint; classification is not required to evaluate it.

A `licence_permits_derivative` contradiction based only on `restrictive_to_permissive` is impossible for equal expressions under a valid policy. An explicit `denied`, `allowed`, or `compatiblePairs` rule can still produce a contradiction for equal expressions. Such a contradiction is a policy denial only: it is never evidence of relicensing and MUST NOT be presented as such. The distinct-digest requirement in Section 3.1 and the derivation-evidence requirements in Section 5.4 remain mandatory for every decisive `licence_permits_derivative` outcome, including an equal-expression policy denial; a decision that satisfies them is still only a policy result, not proof of a derivative transformation. The lineage contract's blanket `licence_not_derivative` hold is superseded only to this extent and under this rule.

### 5.9 Score, null, and reason codes

`score.value` is a non-negative JSON integer in the range `0..2^53-1`, with unit exactly `"violations"`. It MUST NOT be negative, fractional, or a string.

A null score means that no exact violation count is justified. It does not mean zero and does not mean `contradicted`. Every `inconclusive` decision MUST have a null score and at least one reason. Every `satisfied` or `contradicted` decision MUST have a non-null score and complete decisive evidence.

The following reason codes are defined. The vocabulary is open: an unknown reason is carried as written and ignored for outcome logic. A reason never changes an outcome.

| Reason | Typical use |
|---|---|
| `candidate_denied` | Contradicted: candidate expression is denied |
| `candidate_not_allowed` | Contradicted: candidate is outside a nonempty allowlist |
| `pair_not_compatible` | Contradicted: ordered pair is outside `compatiblePairs` |
| `restrictive_to_permissive` | Contradicted: restrictive base, permissive candidate |
| `licence_facts_inconsistent` | Invalid: restrictive base and permissive candidate with score 0 |
| `licence_not_derivative` | Invalid (legacy blanket hold): equal-expression `licence_permits_derivative` contradiction; superseded as a blanket rule by Section 5.8 |
| `run_not_completed` | Inconclusive: at least one cited run is not `completed` |
| `out_of_scope` | Inconclusive: the assessment is outside this contract's domain |
| `coverage_incomplete` | Inconclusive: selected sources were not all examined |
| `no_licence_sources` | Inconclusive: no source was selected |
| `licence_unobserved` | Inconclusive: a required side has no observed expression |
| `licence_expression_unparsed` | Inconclusive: licence text could not be represented as an accepted expression |
| `licence_source_disagreement` | Inconclusive: sources disagree for one side |
| `licence_basis_not_accepted` | Inconclusive: observation basis is outside `acceptedBases` |
| `licence_source_kind_not_accepted` | Inconclusive: source kind is outside `acceptedSourceKinds` |
| `derivation_unproven` | Inconclusive: required relation evidence is absent or insufficient |
| `derivation_mismatch` | Inconclusive: relation evidence names another relation or subject |
| `derivation_not_distinct` | Inconclusive: base and candidate digests are identical |
| `policy_parameters_missing` | Inconclusive: no operative policy rule |
| `compatibility_policy_missing` | Inconclusive: `licence_consistent` needs an ordered-pair relation |
| `licence_class_unclassified` | Inconclusive: an expression is outside the policy classes needed to evaluate a rule |

For `contradicted`, `decision.reasons` MUST contain the violated rule codes and no outcome-changing additional code. For `satisfied`, `decision.reasons` MAY be omitted. For `inconclusive`, `decision.reasons` MUST contain at least one applicable reason.

`licence_facts_inconsistent` and `licence_not_derivative` are consumer-side invalidity reasons, not decision outcomes or producer reason codes. `licence_facts_inconsistent` is mandatory under step 8 of Section 5.7. `licence_not_derivative` is retained only as the legacy name for the equal-expression invariant; under this contract the operative rule is Section 5.8's policy-denial-only statement, not a blanket hold.

## 6. Scope, lifecycle, and conflict

### 6.1 Supersession scope

Scope members are contract-defined projections of named record members. A projection MAY select named members from `result.value`, `decision.result.value`, `claim.parameters`, `policy.parameters`, `run`, `subjects`, `evidence`, or another record member, and gives them a canonical scope encoding. Only the following are excluded from every scope: the wholesale `result.value` object (as opposed to named members projected from it), `decision.outcome`, the record id, and timestamps and lifecycle state (`issuedAt`, `lifecycle.state`, `expiresAt`, `supersedes`). For example, the decision scope below projects `derivation.status` from `result.value` and `relation` from `claim.parameters.derivation`; it does not embed `result.value` wholesale. A scope is not invalid merely because a projected value also appears in a result payload.

A licence decision's supersession scope consists of:

- `issuer`;
- contract `id`, `version`, and `digest`;
- result type and exact `typeVersion`;
- claim predicate and complete claim parameters, including `derivation.required` and `derivation.relation`;
- policy `id`, `version`, and `digest`;
- the ordered base and candidate subject role, kind, representation type, and digest; and
- `result.value.derivation.status` and `result.value.derivation.basis`.

A licence run's supersession scope consists of:

- `issuer`;
- result type and exact `typeVersion`;
- contract `id`, `version`, and `digest` when the reference is present;
- subject role, kind, representation type, and digest;
- `run.method.id`, `version`, and `digest`, and `result.value.tool.id`, `version`, and `digest`;
- input role, representation type, and digest; and
- evidence role and digest for the selected sources.

The scope MUST NOT include the record id, `issuedAt`, `result.value`, `decision.outcome`, or lifecycle state, except for the named projections above. Thus a corrected decision can supersede an earlier decision citing a different run, while a different claim, policy, subject, method, or source starts a different series.

### 6.2 Conflict scope

A licence run has no conflict scope: runs do not assert outcomes and therefore cannot conflict. A run has only the supersession scope in Section 6.1.

The conflict scope of a licence decision consists of:

- `issuer`;
- contract `id`, `version`, and `digest`;
- result type and exact `typeVersion`;
- claim predicate and complete claim parameters;
- policy `id`, `version`, and `digest`;
- the ordered base and candidate subject role, kind, representation type, and digest;
- method and tool identity;
- input role, representation type, and digest;
- the effective source-evidence digests for each side; and
- `result.value.derivation.status` and `result.value.derivation.basis`.

The conflict scope excludes the run record id, `issuedAt`, `decision.outcome`, and lifecycle state. It includes `issuer`, so a third party cannot create a conflict in another issuer's series. A trust policy MAY designate an authoritative issuer for a scope.

Two current, authenticated decisions with the same conflict scope and opposite decisive outcomes conflict. A consumer MUST return `conflict` and abstain for each; it MUST NOT choose the newest, highest-scoring, or locally preferred record. An `inconclusive` decision asserts no opposite and does not conflict. Different source-evidence digests are different scopes, not a licence to silently select the more favorable evidence.

### 6.3 Lifecycle

`lifecycle.state` is `active` or `withdrawn`; `expiresAt` and `supersedes` follow the core rules. A record is current only when it is active, unexpired, and un-superseded, and its issuance time is acceptable under the consumer's clock-skew policy.

- Supersession is permanent and does not revive an older record when the superseding record expires or is withdrawn.
- A withdrawal is a retraction, not a negative assessment. A withdrawn run MUST NOT support a decisive outcome.
- A superseded or expired run MAY remain admissible as historical evidence only if the contract and trust policy allow it. A decision offered as a current verdict MUST be current.
- A lifecycle link counts only from a valid record of the same issuer, kind, and supersession scope. A link whose target has a different issuer, kind, or supersession scope is ignored for currentness and MUST NOT supersede, withdraw, or revive the target. The same rule applies to a withdrawal, which is itself a superseding record.
- A withdrawn record used as evidence MUST NOT support a decisive outcome unless this contract and the trust policy explicitly permit historical use, and never when the withdrawal retracts the relied-upon assertion. This applies to run and non-run evidence, including a withdrawn `lineage-decision` or `derivation-attestation`. The stricter run rule above always applies.
- A consumer sees only the supplied record set. A trust policy requiring source freshness MUST obtain a complete, fresh set during provisioning; verification itself performs no network fetch.

## 7. Unknown handling and versioning

### 7.1 Unknown semantics

A must-understand consumer MUST apply the following rules:

| Condition | Consumer behavior |
|---|---|
| Unknown result type | `unsupported`, reason `unknown_result_type`; abstain |
| Unknown exact result-type version | `unsupported`, reason `unknown_result_type_version`; abstain |
| Result type registered for the other kind | `unsupported`, reason `result_type_kind_mismatch`; abstain |
| Unknown or unaccepted contract, schema, method, or tool | `unsupported` or `untrusted`; abstain |
| Missing run or required evidence | `indeterminate`; abstain |
| Invalid id, schema, readback, score/outcome consistency, or closed-payload member | `invalid`; do not accept the outcome |
| Unknown critical extension | `unsupported`; abstain |
| Unknown noncritical extension | Preserve and ignore for assessment logic |
| Unknown open reason token | Carry as written and ignore for outcome logic; strict consumer policy MAY reject it without reinterpreting the outcome |
| Unknown licence expression | Valid data, not an unknown result type; evaluate only the exact policy rules, or return `inconclusive` with `licence_class_unclassified` when classification is required |

None of these conditions may be converted into `satisfied`, `contradicted`, or a newly minted `inconclusive` decision. `inconclusive` is an outcome asserted by a valid decision under this contract; `unsupported` and the other processing statuses are consumer-local.

### 7.2 Closed payloads and extensions

The run and decision result schemas are closed for version 1.0, and all outcome-determining members are required. `claim.parameters` and `policy.parameters` are also closed by this contract; unknown members are `invalid` because a consumer must understand every outcome-determining input. Section 2.2 declares the allowed schema digests, the prohibition on schema-less operation, payload openness, and the reason-vocabulary closure; Section 6 declares both scope keys.

Vendor-specific or experimental additions MUST use envelope `extensions` or a new contract version. An extension MUST NOT change the core outcome semantics, the score domain, or the derivation requirements.

### 7.3 Version axes

Envelope, result type, result schema, contract, and policy versions evolve independently. The final major component of each URI MUST match its exact version's major.

- A backward-compatible new optional field, new optional evidence role, or new reason code MAY be a minor version. New reason codes do not change outcome logic.
- A new required field, a changed score meaning, a changed rule order, a changed subject role, a new mandatory derivation requirement, or a changed predicate meaning requires a new major result type and contract.
- A result type's record kind MUST NOT change within a major version.
- A schema or contract MUST NOT be mutated under an existing exact version.
- Policy versions are publisher-defined and always pinned by digest. A policy change that can affect an outcome requires a new policy version and digest.
- A consumer that does not support an exact version returns `unsupported`; it MUST NOT silently substitute another version.

## 8. What this gate cannot prove

Even an accepted `satisfied` decision is limited to the encoded policy and evidence. The gate cannot prove:

1. **Legal compliance or infringement.** It does not decide whether a licence is valid, enforceable, compatible under a jurisdiction's law, or whether model weights are a derivative work.
2. **Actual training derivation or intent.** A lineage decision or attestation is evidence under a trust policy, not proof of what code or data a publisher used. A restrictive-to-permissive pattern does not prove intent to launder a licence.
3. **Complete licence discovery.** Coverage counts selected sources. It does not show that all files, datasets, code, prompts, adapters, or third-party components were found or correctly licensed.
4. **Correctness of declarations or scanners.** Hub metadata can be wrong; scanners can miss or misclassify text. The record reports their outputs and provenance.
5. **SPDX semantics not evaluated.** `OR` choices, `AND` conditions, exceptions, `LicenseRef-*` mappings, licence-list versions, and notice/source-offer/share-alike/patent/attribution obligations are outside the deterministic rules unless the policy explicitly names the complete expression and the consumer supplies separate legal review.
6. **Absence of obligations.** A zero score means no encoded policy rule failed. It is not legal clearance, a licence opinion, or a warranty.
7. **Execution or independence.** A signature authenticates a signer and record bytes. It does not prove that the method ran, that the observation is true, or that the issuer is independent of the subject or candidate publisher.

A consumer MUST preserve the difference between `contradicted` (the comparison ran and policy rules failed) and `inconclusive` (the comparison could not support a judgment). Missing evidence, an unavailable source, an unknown result type, and an unbound subject are not negative evidence.

## 9. Candidate demonstration tools (non-normative)

No demonstration tool is selected by this contract. Possible examples for a later demonstration include:

- a Hugging Face Hub model-card/metadata reader for `declared` expressions;
- ScanCode Toolkit for file-level licence conclusions and scan reports;
- OSS Review Toolkit for repository scanning and declared/concluded licence data;
- SPDX tools or a licence-expression parser for expression parsing/normalization; and
- CycloneDX or SPDX BOM readers for BOM-carried licence fields.

These are examples only, not endorsements or normative dependencies. The selected tool MUST still satisfy the method/tool identity, evidence digest, coverage, and trust requirements above.

## 10. Complete examples

The following examples show the envelope shape. The top-level record `id` values are computed test vectors: each is the SHA-256 digest of the RFC 8785 canonical record with only the top-level `id` member removed, encoded as `sha256:<hex>`. The decision's `observations` reference repeats the run's computed id. All other digests, URIs, timestamps, and the contract digest are illustrative placeholders and have not been computed from real artifacts. They are not test vectors for those artifacts.

### 10.1 Licence evidence run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:ef7161f7ff63ddb0933eb55d0f8afa6b2a7be72b0222d2746c4543e0b42f9ccf",
  "kind": "run",
  "issuer": "https://example.org/verifier",
  "issuedAt": "2026-12-20T09:00:00Z",
  "lifecycle": {
    "state": "active"
  },
  "subjects": [
    {
      "role": "base",
      "kind": "model",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "3f6b9c2d8e1a4f7b0c5d9e2f6a8b1c4d7e0f3a6b9c2d5e8f1a4b7c0d3e6f9a2b"
      },
      "locator": "https://example.org/models/example/base-model@6f1c2a9d"
    },
    {
      "role": "candidate",
      "kind": "model",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "8d2e5f8a1b4c7d0e3f6a9b2c5d8e1f4a7b0c3d6e9f2a5b8c1d4e7f0a3b6c9d2e"
      },
      "locator": "https://example.org/models/example/candidate-model@b47e0c31"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:licence:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "8888888888888888888888888888888888888888888888888888888888888888"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:licence-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "https://example.org/schemas/aibom/licence-evidence/v1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "9999999999999999999999999999999999999999999999999999999999999999"
      }
    },
    "value": {
      "tool": {
        "id": "urn:example:tool:hub-licence-reader",
        "name": "hub-licence-reader",
        "version": "1.0",
        "digest": {
          "alg": "sha256",
          "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }
      },
      "subjects": [
        {
          "role": "base",
          "kind": "model",
          "type": "rep:manifest",
          "digest": {
            "alg": "sha256",
            "value": "3f6b9c2d8e1a4f7b0c5d9e2f6a8b1c4d7e0f3a6b9c2d5e8f1a4b7c0d3e6f9a2b"
          },
          "locator": "https://example.org/models/example/base-model@6f1c2a9d"
        },
        {
          "role": "candidate",
          "kind": "model",
          "type": "rep:manifest",
          "digest": {
            "alg": "sha256",
            "value": "8d2e5f8a1b4c7d0e3f6a9b2c5d8e1f4a7b0c3d6e9f2a5b8c1d4e7f0a3b6c9d2e"
          },
          "locator": "https://example.org/models/example/candidate-model@b47e0c31"
        }
      ],
      "inputs": [
        {
          "role": "base",
          "type": "rep:manifest",
          "uri": "https://example.org/models/example/base-model@6f1c2a9d",
          "digest": {
            "alg": "sha256",
            "value": "3f6b9c2d8e1a4f7b0c5d9e2f6a8b1c4d7e0f3a6b9c2d5e8f1a4b7c0d3e6f9a2b"
          }
        },
        {
          "role": "candidate",
          "type": "rep:manifest",
          "uri": "https://example.org/models/example/candidate-model@b47e0c31",
          "digest": {
            "alg": "sha256",
            "value": "8d2e5f8a1b4c7d0e3f6a9b2c5d8e1f4a7b0c3d6e9f2a5b8c1d4e7f0a3b6c9d2e"
          }
        }
      ],
      "observations": [
        {
          "subjectRole": "base",
          "status": "observed",
          "expression": "CC-BY-NC-4.0",
          "basis": "declared",
          "rawExpression": "CC-BY-NC-4.0",
          "source": {
            "kind": "hub-metadata",
            "uri": "https://example.org/api/models/example/base-model/revision/6f1c2a9d",
            "digest": {
              "alg": "sha256",
              "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            },
            "mediaType": "application/json",
            "location": "JSON Pointer /cardData/license",
            "evidenceRole": "base-licence-source",
            "observedAt": "2026-12-20T08:59:00Z"
          }
        },
        {
          "subjectRole": "candidate",
          "status": "observed",
          "expression": "Apache-2.0",
          "basis": "declared",
          "rawExpression": "Apache-2.0",
          "source": {
            "kind": "hub-metadata",
            "uri": "https://example.org/api/models/example/candidate-model/revision/b47e0c31",
            "digest": {
              "alg": "sha256",
              "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
            },
            "mediaType": "application/json",
            "location": "JSON Pointer /cardData/license",
            "evidenceRole": "candidate-licence-source",
            "observedAt": "2026-12-20T08:59:05Z"
          }
        }
      ],
      "coverage": {
        "examined": 2,
        "total": 2,
        "unit": "sources"
      }
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:example:tool:hub-licence-reader",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      }
    },
    "inputs": [
      {
        "role": "base",
        "type": "rep:manifest",
        "uri": "https://example.org/models/example/base-model@6f1c2a9d",
        "digest": {
          "alg": "sha256",
          "value": "3f6b9c2d8e1a4f7b0c5d9e2f6a8b1c4d7e0f3a6b9c2d5e8f1a4b7c0d3e6f9a2b"
        }
      },
      {
        "role": "candidate",
        "type": "rep:manifest",
        "uri": "https://example.org/models/example/candidate-model@b47e0c31",
        "digest": {
          "alg": "sha256",
          "value": "8d2e5f8a1b4c7d0e3f6a9b2c5d8e1f4a7b0c3d6e9f2a5b8c1d4e7f0a3b6c9d2e"
        }
      }
    ],
    "startedAt": "2026-12-20T08:59:00Z",
    "endedAt": "2026-12-20T08:59:10Z",
    "coverage": {
      "examined": 2,
      "total": 2,
      "unit": "sources"
    }
  },
  "evidence": [
    {
      "role": "base-licence-source",
      "uri": "https://example.org/api/models/example/base-model/revision/6f1c2a9d",
      "digest": {
        "alg": "sha256",
        "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
      },
      "mediaType": "application/json"
    },
    {
      "role": "candidate-licence-source",
      "uri": "https://example.org/api/models/example/candidate-model/revision/b47e0c31",
      "digest": {
        "alg": "sha256",
        "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
      },
      "mediaType": "application/json"
    }
  ]
}
```

### 10.2 Licence decision

This decision cites the run above and a separately verified lineage decision. The outcome is a policy contradiction, not a legal conclusion of laundering.

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:33f3657b290246eabb7b5c594821157a6bf06a73876e6e921dda48c456c7f8a5",
  "kind": "decision",
  "issuer": "https://example.org/verifier",
  "issuedAt": "2026-12-20T10:00:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2027-12-20T10:00:00Z"
  },
  "subjects": [
    {
      "role": "base",
      "kind": "model",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "3f6b9c2d8e1a4f7b0c5d9e2f6a8b1c4d7e0f3a6b9c2d5e8f1a4b7c0d3e6f9a2b"
      },
      "locator": "https://example.org/models/example/base-model@6f1c2a9d"
    },
    {
      "role": "candidate",
      "kind": "model",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "8d2e5f8a1b4c7d0e3f6a9b2c5d8e1f4a7b0c3d6e9f2a5b8c1d4e7f0a3b6c9d2e"
      },
      "locator": "https://example.org/models/example/candidate-model@b47e0c31"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:licence:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "8888888888888888888888888888888888888888888888888888888888888888"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:licence-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "https://example.org/schemas/aibom/licence-decision/v1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "7777777777777777777777777777777777777777777777777777777777777777"
      }
    },
    "value": {
      "score": {
        "value": 1,
        "unit": "violations"
      },
      "violations": [
        {
          "rule": "restrictive_to_permissive",
          "base": "CC-BY-NC-4.0",
          "candidate": "Apache-2.0"
        }
      ],
      "effectiveLicences": {
        "base": "CC-BY-NC-4.0",
        "candidate": "Apache-2.0"
      },
      "derivation": {
        "status": "established",
        "basis": "lineage-decision",
        "evidence": [
          {
            "alg": "sha256",
            "value": "3333333333333333333333333333333333333333333333333333333333333333"
          }
        ]
      }
    }
  },
  "claim": {
    "id": "licence-claim-1",
    "predicate": "urn:aibom:claim:licence-permits-derivative:1",
    "asserter": "https://example.org/publisher",
    "parameters": {
      "baseRole": "base",
      "candidateRole": "candidate",
      "derivation": {
        "required": true,
        "relation": "fine_tuned_from"
      },
      "acceptedBases": [
        "declared",
        "normalized"
      ],
      "acceptedSourceKinds": [
        "hub-metadata",
        "licence-file",
        "spdx-document",
        "bom"
      ]
    },
    "source": {
      "role": "claim-source",
      "uri": "https://example.org/models/example/candidate-model/raw/b47e0c31/README.md",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      },
      "mediaType": "text/markdown"
    }
  },
  "observations": [
    {
      "id": "sha256:ef7161f7ff63ddb0933eb55d0f8afa6b2a7be72b0222d2746c4543e0b42f9ccf",
      "uri": "urn:aibom:record:sha256:ef7161f7ff63ddb0933eb55d0f8afa6b2a7be72b0222d2746c4543e0b42f9ccf",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:example:policy:licence-gate:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    },
    "parameters": {
      "permissive": [
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause"
      ],
      "restrictive": [
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-SA-4.0",
        "GPL-3.0-only",
        "AGPL-3.0-only"
      ],
      "allowed": [
        "Apache-2.0",
        "MIT"
      ],
      "denied": [
        "GPL-3.0-only",
        "AGPL-3.0-only"
      ],
      "compatiblePairs": []
    }
  },
  "decision": {
    "outcome": "contradicted",
    "reasons": [
      "restrictive_to_permissive"
    ],
    "coverage": {
      "examined": 2,
      "total": 2,
      "unit": "sources"
    }
  },
  "evidence": [
    {
      "role": "claim-source",
      "uri": "https://example.org/models/example/candidate-model/raw/b47e0c31/README.md",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      },
      "mediaType": "text/markdown"
    },
    {
      "role": "lineage-decision",
      "uri": "urn:aibom:record:sha256:3333333333333333333333333333333333333333333333333333333333333333",
      "digest": {
        "alg": "sha256",
        "value": "3333333333333333333333333333333333333333333333333333333333333333"
      },
      "mediaType": "application/vnd.aibom.assessment-record+json",
      "recordId": "sha256:3333333333333333333333333333333333333333333333333333333333333333"
    }
  ]
}
```

## References

- [RFC2119] Bradner, S., "Key words for use in RFCs to Indicate Requirement Levels", BCP 14, RFC 2119.
- [RFC8119] Leiba, B., "Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words", BCP 14, RFC 8119.
- AI-BOM Assessment Record core draft, `docs/records/assessment-record-v1.md` (draft, unregistered identifiers).

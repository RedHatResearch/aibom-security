# Lineage assessment contract

**Envelope specification:** [AI-BOM Assessment Record v1](../assessment-record-v1.md)

This document is the normative lineage assessment contract for that envelope; the envelope owns generic record structure, resolution, trust, and lifecycle mechanics.

## 1. Scope and contract object

This is the **lineage assessment contract** (lineage contract) for decisions whose `result.type` is `urn:aibom:result:lineage-decision:1` and for the runs they cite. It is a contract, not a result schema: the result schema defines JSON shapes; this document defines what must be true before a lineage outcome means anything, how a consumer derives `satisfied`, `contradicted`, or `inconclusive`, and when a consumer MUST abstain.

The contract is intentionally asymmetric:

- a run states a measurement attempt: selected inputs, tool identity, a statistic, calibration, and coverage;
- a decision states a scoped claim, a policy-pinned evaluation of one run in v1 (more only after a registered aggregation profile), and the one authoritative outcome in `decision.outcome`;
- a consumer never treats a locator, a signature, a claim source, or a decision's copied score as a substitute for the measured run.

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** in this document are to be interpreted as described in BCP 14 [RFC 2119] [RFC 8174] when, and only when, they appear in all capitals.

### 1.1 Binding

| Role | URI / version |
|---|---|
| Decision result type | `urn:aibom:result:lineage-decision:1`, `typeVersion = "1.0"` |
| Run result type | `urn:aibom:result:lineage-run:1`, `typeVersion = "1.0"` |
| Run result schema | `urn:aibom:schema:lineage-run:1`, schema version `1.0` |
| Decision result schema | `urn:aibom:schema:lineage-decision:1`, schema version `1.0` |
| Assessment contract | `urn:aibom:contract:lineage:1`, `version = "1.0"` |
| Canonical contract artifact | `application/json` artifact identified by `urn:aibom:contract:lineage:1`, version `1.0` |
| Crosswalk policy id | `urn:aibom:policy:crosswalk` |
| Crosswalk policy artifact | `https://example.org/aibom/policies/crosswalk-2026-12-15.1.json` |
| Calibration domain media type | `application/vnd.aibom.calibration-domain+json` |
| Transformation witness media type | `application/vnd.aibom.transformation-witness+json` |

A conforming lineage decision MUST have `kind = "decision"`, `result.type = "urn:aibom:result:lineage-decision:1"`, and `contract.id = "urn:aibom:contract:lineage:1"`, with `result.typeVersion` and `contract.version` both `"1.0"` in this revision. A conforming lineage run MUST have `kind = "run"`, `result.type = "urn:aibom:result:lineage-run:1"`, and `result.typeVersion = "1.0"`.

The schema URIs above, with exact schema version `1.0`, are the only schemas this contract authorizes. Their digests are the digests of the schema artifacts published at those URIs; the illustrative examples below carry placeholder schema digests, and the generated machine pack replaces them with the actual artifact digests. A record MUST either carry `result.schema` with the matching URI, version, and digest, or omit it and let the trusted contract supply the same schema. A different schema digest is `unsupported`. Schema-less operation is not permitted for lineage runs or decisions: a consumer that cannot resolve the required schema MUST return `unsupported`, not validate against a locally invented shape. The authorized schemas MUST express the closed shapes in this document, including the failure shape in §5.4, the `CalibrationRef` shape in §6.2, and the mandatory `relation`/`transformationClass` on every payload; a schema that omits those constraints is not an authorized schema even if it shares the URI.

The canonical contract artifact for `urn:aibom:contract:lineage:1` version `1.0` is the `application/json` artifact identified by that contract id and version. This Markdown document is an informative rendering of the same contract; `contract.digest` in a record MUST be the digest of the canonical JSON artifact bytes, not of this Markdown. The JSON artifact and this document MUST be generated from one source and MUST agree; a disagreement makes the pack invalid. Records in the machine pack use `contract.mediaType = "application/json"`.

`contract` is REQUIRED on every decision; there is no result-type exemption. A lineage run MAY omit `contract`. A contract-less run is usable only when the envelope's trust/acceptance rule allows it: the trust policy permits contract-less observations, the selected registry or trusted contract set establishes the run's result type and schema, and the decision contract accepts the run's result type, version, and schema. When a run carries `contract`, the envelope's normal resolution and compatibility checks apply.

### 1.2 Resolution and openness

This contract declares the following under the envelope's contract requirements:

- **Run and decision versions.** Both result types use exact version `1.0` as above.
- **Schemas.** `result.schema` is OPTIONAL in a record only because the trusted contract supplies the default; the contract-supplied schema is REQUIRED for validation. The allowed schema set is exactly the two URI/version/digest tuples in §1.1. There is no schema-less mode.
- **Payload openness.** The lineage run and decision payloads are **closed**. Unknown members in `result.value`, `calibration`, `statistic`, `score`, the claim parameters defined here, scope projections, and the domain/witness objects are `invalid`. The only extension points are: (a) the envelope `extensions` member, where an unknown non-critical extension is preserved and ignored and an unknown critical extension is `unsupported`; and (b) an explicitly declared extension member in a future result schema. An unknown payload member is never ignored on the theory that it might be an extension.
- **Reason vocabulary.** Reason tokens are **open** lowercase snake-case. Unknown reasons are carried as written and ignored for outcome logic. The seed vocabulary is in §8.6.
- **Deterministic recomputability.** The decision procedure in §6.5 is deterministically recomputable by a consumer from the claim, the one cited run, the resolved policy, and the evidence. A conforming consumer MUST recompute `expected_outcome`; a stored `decision.outcome` different from it is `invalid`, never a difference of opinion.
- **Method acceptance.** A method is accepted only when the trust policy authorizes its exact `method.id`, `method.version`, and `method.digest`, or authorizes a method-registration artifact that pins all three and the normalization/recipe/group profiles required by §3.1 and §6.2. An unrecognized method is `untrusted`; an unknown method semantic is `unsupported`. The contract does not maintain a global method allowlist.
- **Failure runs.** `cannot_analyse` and `out_of_scope` runs use the failure shape in §5.4. They MUST NOT invent digests for artifacts that were not obtained. A failed attempt may omit `run.inputs` and coverage; its `result.value` carries the attempted subject/role, reason, and any available locator, without claiming that bytes were verified.

The result schema URIs and schema digests belong in `result.schema`; the contract URI and digest belong in `contract`. The crosswalk is a **policy input**, not part of `contract`. The envelope's `result`, `contract`, `observations`, `policy`, and `decision` members are defined by the envelope specification and are not redefined here except where lineage needs an additional constraint.

### 1.3 Domain data boundary

Lineage-specific semantics MUST live in:

- `claim` and its `parameters`;
- run `result.value` and decision `result.value`;
- run `inputs`, `run.method`, and `run.coverage`;
- decision `policy.parameters`;
- lifecycle, evidence, and scope data carried by the generic envelope.

The envelope MUST NOT grow lineage-specific top-level members. In particular, `relation`, `statistic`, `calibration`, `acceptAt`, `rejectAt`, `declared_depth`, and `crosswalk` MUST NOT become core envelope properties. A future assessment domain that needs different native fields MUST use its own result type and contract.

## 2. Terminology and claim model

A **claim** is the assertion under test, not a detector's label. A **declared relation term** is the assertion's source vocabulary and spelling. The **assessed relation** is the mode token the verifier assessed, carried in `result.value.relation`. A **mode** is the epistemic class of the claim — the kind of test the weights can adjudicate; it is carried in `claim.parameters.mode`, never in `claim.id`.

A claim is evaluated at pinned artifacts. `claim.asserter`, when present, identifies the party that made the assertion; it is not the verifier and is not authenticated by the verifier's signature. `claim.source` identifies the document or metadata from which the declaration was read; a digest binds those bytes but does not make the assertion true.

When present, `claim.source` is an `EvidenceRef` as defined by the envelope specification: `uri`, `digest`, and `mediaType` are REQUIRED, `role` is OPTIONAL, and `recordId` is REQUIRED if and only if `mediaType` is the assessment-record media type (`application/vnd.aibom.assessment-record+json`). For an assessment-record source, `recordId` is the canonical record id committed to by `digest`; for any other media type, `recordId` MUST be absent.

`claim.predicate` is an absolute URI naming the proposition under test. `claim.id`, when present, is a local identifier only; it MUST NOT carry the mode. The profile-owned claim mode lives in `claim.parameters.mode`, and the source's predicate wording lives in `claim.parameters.predicateLabel` and/or `declared_relation.term`. Modes are classes of this contract, not core claim ids or predicates.

Three predicate URIs are defined:

| Predicate URI | Meaning |
|---|---|
| `urn:aibom:lineage:predicate:identical-content:1` | The tested artifact has the same canonical tensor content as the named candidate (`identity` mode). |
| `urn:aibom:lineage:predicate:descends-from:1` | The tested artifact has the declared relation to the named candidate (`recipe`, `correspondence`, `descent`, or `composition` mode). |
| `urn:aibom:lineage:predicate:quantized-from:1` | The tested artifact is the declared quantization of the named candidate (`recipe` mode). |

`claim.parameters.predicateLabel` is an OPTIONAL verbatim source label, retained for display only. It has no decision semantics. `declared_relation.term` remains the normative source term used by the crosswalk.

### 2.1 Claim modes

The claim mode is `claim.parameters.mode`, one of `identity`, `recipe`, `correspondence`, `descent`, or `composition`. The term "claim mode" below means that parameter value, not `claim.id`.

| Mode | Normative meaning | Decisive evidence requirement |
|---|---|---|
| `identity` | The tested and candidate artifacts contain the same canonical tensor content after dtype/layout normalization. | Identity comparison under the identity profile in §3.1. No null or LR calibration is used. |
| `recipe` | The tested artifact is the result of applying a declared quantization-or-transform recipe `R` to candidate `X`. | Decode and re-quantize comparison against the declared recipe's quantization-noise null; the recipe must be in the calibration domain. |
| `correspondence` | The tested artifact and candidate share an initialization under the declared orthogonal, permutation, or unitary transform group (homology). | A symmetric weight-correspondence test. The mode is abstain-only in v1: a passed test never yields `satisfied` and a failed test is never `contradicted`, because the true transform may lie outside the tested group. |
| `descent` | The tested artifact descends from the candidate by training (fine-tune, continued pretraining, or adapter), at least one hop, directed. | A calibrated directed test over a declared reference set plus relation/direction entailment and the required transformation witness. |
| `composition` | The tested artifact is a composite of, or merged from, the named candidate and other artifacts. | Never a pass from this contract in v1. `composition` is non-decisive; it is a routing mode, not a weak positive claim. |

Membership, copying, and unspecified-derivation claims fit no v1 mode: a producer cannot emit a conforming lineage run for them, and the decision is `inconclusive` under the residual routing in §2.4.

The word "exhaustive" is claim-specific. A negative result can contradict a claim only when the claim's tested domain is exhaustive for the relation being asserted. It is not exhaustive merely because a score is low.

### 2.2 Declared claim parameters

Every lineage decision MUST carry `claim.parameters.mode`, `claim.parameters.declared_relation`, `claim.parameters.declared_depth`, `claim.parameters.declared_origin`, `claim.parameters.declared_completeness`, and the mode-specific parameters required below. `claim.predicate` MUST be one of the predicate URIs in §2.

- `mode` MUST be compatible with `claim.predicate`: `identical-content:1` requires `mode = "identity"`; `quantized-from:1` requires `mode = "recipe"`; `descends-from:1` permits `recipe`, `correspondence`, `descent`, or `composition`. A `mode` that violates this mapping is `invalid` (`claim_parameter_mismatch`).
- `declared_relation.scheme` MUST be a versioned relation scheme. The initial vocabulary is `spdx@3.0.1`, `spdx@3.1-dev`, `c2pa@2.5`, `hf-card@1`, `urn:aibom:transform:1`, or the reserved `urn:aibom:identity:1`. `urn:aibom:identity:1` is permitted only for `mode = "identity"`; every other mode MUST NOT use it.
- `declared_relation.term` MUST be preserved verbatim, including case. A term MUST NOT be lowercased, normalized, or replaced by the assessed relation.
- `declared_relation.qualifier` is an OPTIONAL scheme-local refinement, such as HF `base_model_relation`. It is a string when present; a missing qualifier is not the same as the empty string.
- `declared_relation` is a closed object with exactly `scheme`, `term`, and optional `qualifier`; unknown members are `invalid`. `declared_depth` is `direct`, `any`, or `unknown`. `direct` asserts the named artifact is the proximate parent; `any` asserts descent by at least one hop; `unknown` means the declaration does not settle depth.
- `declared_origin` is `explicit` or `inferred`. `explicit` means the asserter states the relation; `inferred` means the asserter or a reader derived it.
- `declared_completeness` is `complete`, `incomplete`, or `unknown`. It describes the declaration's parent/hop set, not the verifier's coverage.
- `candidate` is REQUIRED and is the `{type, digest}` of the claimed candidate manifest, with `type` REQUIRED and equal to `rep:manifest`. For a decisive decision it MUST equal the candidate `rep:manifest` input of the cited run.
- `candidateTensor` is REQUIRED for a decisive decision and is the `{type, digest}` of the candidate tensor subset, with `type` REQUIRED and equal to `urn:aibom:rep:tensor-subset`. It MUST equal the cited run's candidate `urn:aibom:rep:tensor-subset` input.
- `referenceSet` is REQUIRED for `recipe`/`descent` and is a `{type, digest}` equal to the cited run's `reference_set` input, with `type` REQUIRED and equal to `urn:aibom:rep:catalogue-rows`.
- `quantizationRecipe` is REQUIRED for `recipe`. It is a `ResourceRef`-shaped `{role, type, uri, digest, mediaType}` with `role = "quantization_recipe"` and `type = "urn:aibom:rep:quantization-recipe"`. It MUST also appear in the cited run's `run.inputs` with the same role, type, URI, digest, and media type. The `recipe` method MUST use exactly this recipe; a recipe digest not covered by the calibration domain makes the calibration `out_of_domain`.
- `transformGroup` is REQUIRED for `correspondence`. It has the same shape with `role = "transform_group"` and `type = "urn:aibom:rep:transform-group"`, and MUST also appear in `run.inputs`. The `correspondence` method MUST test exactly this group; a group digest not covered by the calibration domain makes the calibration `out_of_domain`.
- `evaluationContexts` is an OPTIONAL array of `{role, type, uri, digest, mediaType}` references for attack/utility/evaluation domains claimed by the decision, with `role = "evaluation_context"`. Each entry MUST also appear in `run.inputs` with the same fields. The array is sorted by `(type, digest.alg, digest.value, uri)` and MUST NOT contain duplicates.

A reader MUST NOT infer a missing revision, depth, or parent set from a hub's display behavior. If the declaration does not say it, the corresponding parameter MUST be `unknown`, `inferred`, or `incomplete` as appropriate.

### 2.3 Assessed relation

The decision payload is closed: its allowed members are exactly `relation`, `transformationClass`, `score`, and `calibration`. The run payload is closed: its allowed members are exactly `relation`, `transformationClass`, `statistic`, `calibration`, and `failure` (the last only on a failure run).

`result.value.relation` is the assessed mode, one of `identity`, `recipe`, `correspondence`, `descent`, or `composition`, matching `^[a-z][a-z0-9_]*$`. It MUST equal `claim.parameters.mode`. The assessed relation is a conclusion term, not a copy of the declared term. A run and the decision that cites it MUST carry the same `relation` and the same `transformationClass`; both members are REQUIRED on both records.

`transformationClass` identifies the class the calibration covers. This revision uses an open token; the seed values are `identity`, `quantization`, `homology`, `training_descent`, and `composite`. A satisfied `recipe`/`descent` decision MUST name a transformation class in its calibration domain. `identity` is exempt from that requirement under §3.1. A `descent` `satisfied` decision MUST additionally resolve a transformation-witness evidence reference (§8.4).

`result.value.relation` and `result.value.transformationClass` are REQUIRED on every lineage run and every lineage decision, including `cannot_analyse` and `out_of_scope` runs and `inconclusive` decisions. A decision's `relation` MUST equal the cited run's `relation`, and its `transformationClass` MUST equal the run's `transformationClass`; omission or disagreement is `invalid`, not an opportunity to infer the missing value.

### 2.4 Residual routing

Membership claims, copying claims, and unspecified-derivation claims fit no v1 mode: no mode in §2.1 names what they assert, so a producer cannot emit a conforming completed run assessing them. The decision is `inconclusive`, with reason `relation_unmapped` when the declared term resolves to no crosswalk row, or the contract's applicable reason otherwise, and it cites a run that records `cannot_analyse` or `out_of_scope` only where a method actually ran or refused. Composite and merge claims are not residual: they take mode `composition` (§2.1) and are non-decisive in v1.

A known predicate with an unmapped declared term is a valid `inconclusive` decision, not a consumer `unsupported` status. Consumer `unsupported` is reserved for unknown semantics: an unknown predicate, result type, schema, contract, or critical extension.

## 3. Identity path

### 3.1 Decision: use a distinct identity path, not an identity crosswalk row

The prototype's statement that "identity is an identity check with no crosswalk row" is **retained as the design decision**, but its current implementation is deliberately rejected. The current table has no identity row, so no declared relation can resolve to identity; at the same time the gate's generic claim checks admit identity, and `identity` appears in the relation map. That combination makes identity impossible to satisfy for any declared term and leaves the identity claim without a defined test. It MUST NOT be carried into the new specification.

A crosswalk maps a *declared relation term* onto a claim. Identity is not a relation-direction mapping: it is equality of canonical tensor content, and the declared relation term need not be a lineage term at all (for example `artifact digest` or `checksum`). Adding a synthetic crosswalk row would either force every identity claim through a fake relation term or make one arbitrary term the blessed identity term. Neither is correct.

Accordingly:

1. `identity` mode MUST use a distinct identity assessment path within this contract.
2. The crosswalk policy MUST NOT contain `identity` rows.
3. `identity` decisions MUST NOT be evaluated by crosswalk equivalence or direction rules.
4. `identity` mode MUST use the reserved declared relation scheme `urn:aibom:identity:1`, term `canonical_tensor_equality`, with qualifier absent, `declared_depth = "any"`, `declared_origin = "explicit"`, and `declared_completeness = "complete"`. `claim.predicate` MUST be `urn:aibom:lineage:predicate:identical-content:1`; the source's checksum predicate, if any, is retained only as `claim.parameters.predicateLabel`.
5. An `identity` run's `result.value.relation` MUST be `identity`, `result.value.transformationClass` MUST be `identity`, and the statistic unit MUST be `canonical_tensor_match` with value `1` for a match and `0` for a mismatch. `null` means the comparison could not be performed.
6. The identity path's `calibration` object MUST be present on a completed run, but its `status` MAY be `missing` (with all references and `digest` null), because equality is not calibrated against a null. This is the only mode for which a decisive outcome does not require `calibration.status = "valid"`. When a null/fit is supplied it is informational only and MUST NOT turn the equality into an LR decision. `identity` is exempt from the calibration-domain requirement in §8.3 and from the accept/reject band requirements in §6.4/§6.5.
7. Identity scoring MUST compare the normalized canonical tensor representation named by the tested and candidate `urn:aibom:rep:tensor-subset` digests. This contract does not invent a second normalization: the exact normalization, tensor ordering, dtype/layout conversion, and byte encoding MUST be supplied by the method-registration profile named by `run.method.id`, version, and digest, and that profile MUST be authorized by the trust policy. A method without such a profile is `unsupported`; an unresolved required profile artifact is `indeterminate`. A digest-only shortcut is permitted only when the registered method verifies that the two artifacts have the same canonical tensor representation, not merely the same packaging bytes.
8. `identity` has exactly one outcome algorithm: if the run is `completed`, bound, and has `statistic.value = "1"`, the outcome is `satisfied`; if `statistic.value = "0"`, the outcome is `contradicted`; if the statistic is `null`, the outcome is `inconclusive` with `no_usable_score` or `probe_unavailable`. No other statistic value is valid for `identity`. `acceptAt`, `rejectAt`, and `policy.parameters.unit` MUST be absent for an `identity` decision, and `policy.parameters.procedure` MUST be `urn:aibom:procedure:exact-identity:1`. The stored outcome MUST equal this result, or the decision is `invalid`; an accepted `identity` decision maps to `pass`/`fail`/`hold` by `gate_read` exactly like any other accepted decision. The outcome is not an ancestry assertion: it is a scoped statement about canonical tensor content.

A decision that names `claim.parameters.mode = "identity"` but uses any predicate, scheme, or term other than the reserved identity declaration is `invalid`. `identity` claims are never sent to the relation crosswalk. A non-`identity` claim that uses `urn:aibom:identity:1` is `invalid`.

## 4. Crosswalk policy

### 4.1 Artifact identity and private-use status

The declared-term crosswalk is a versioned, content-addressed policy artifact. It is our private-use reading of each scheme's terms. It is not ratified by SPDX, C2PA, Hugging Face, or any other scheme owner, and a consumer MUST NOT represent it as an official mapping.

A decision's `policy` MUST pin:

```text
policy.id      = "urn:aibom:policy:crosswalk"
policy.uri     = "https://example.org/aibom/policies/crosswalk-2026-12-15.1.json"
policy.version = "2026-12-15.1"
policy.digest  = <SHA-256 of the exact policy artifact bytes>
policy.mediaType = "application/json"
policy.parameters = { procedure, acceptAt?, rejectAt?, unit?, ... }
```

The policy artifact MUST contain exactly `id`, `uri`, `version`, `entries`, and `relationClaims`. `entries` is sorted by the byte-wise key `(scheme, term, qualifier)` where an absent qualifier sorts as the empty string, and each entry is exactly:

```text
[scheme, term, qualifier|null, mode, depth, direction, blocked|null, equivalence]
```

`direction` is `directed` or `symmetric`; `relationClaims` is the sorted list of `[mode, [predicate, ...]]` with each inner list sorted byte-wise. Strings are sorted by unsigned UTF-8 byte order. The `null` qualifier sorts before every string. A producer MUST NOT use locale collation or a JSON library's default object ordering for this array.

The `relationClaims` array is the mode-to-permitted-predicates map, not a set of crosswalk rows. The crosswalk artifact contains exactly this `relationClaims` value; any other inner list or ordering makes the artifact `invalid`. Its exact value is:

```json
[["composition",["urn:aibom:lineage:predicate:descends-from:1"]],["correspondence",["urn:aibom:lineage:predicate:descends-from:1"]],["descent",["urn:aibom:lineage:predicate:descends-from:1"]],["identity",["urn:aibom:lineage:predicate:identical-content:1"]],["recipe",["urn:aibom:lineage:predicate:descends-from:1","urn:aibom:lineage:predicate:quantized-from:1"]]]
```

`identity` appears here because the map describes mode/predicate compatibility, while the `entries` array MUST NOT contain an `identity` row. `identity` remains outside crosswalk resolution.

Because `policy.uri` is present, the core rule applies: `policy.digest` is the SHA-256 of the **exact artifact bytes** retrieved for that URI. This contract additionally requires those bytes to be the RFC 8785 canonical JSON serialization of the complete policy artifact, including `id`, `uri`, `version`, `entries`, and `relationClaims`; non-canonical bytes are `invalid` even if their digest matches. Thus the exact-byte digest and the JCS digest are the same value for a conformant artifact. The digest MUST NOT cover only the rows.

The initial policy version is `2026-12-15.1`. Its artifact is the JCS canonical form of the object described above, with the 12 rows in §4.2 and the exact `relationClaims` array above. Its URI is `https://example.org/aibom/policies/crosswalk-2026-12-15.1.json`; verification is offline, so the artifact MUST be supplied from the consumer's local artifact store. The complete artifact and its computed digest are published as a test vector in §12.3.

This digest is **not** the legacy digest `1b6bb4…d0d60` produced by `provenancebench/records/check.py#CROSSWALK_ROWS`. The legacy digest covers a different object (ten-element rows with `directed`/`symmetric` booleans and a `note`, and snake_case `relation_claims`) and is **legacy-only**. It MUST NOT be used for a lineage v1 record. A migrated record MUST be re-pinned to the artifact digest above; a producer MUST NOT relabel the legacy value.

A trust policy MUST authorize the exact `(policy.id, policy.version, policy.digest)` tuple, or a policy artifact whose parameters are within explicitly authorized bounds. A self-consistent unknown mapping is not thereby accepted; an unauthorized policy is `untrusted`, and a URI/version/digest mismatch is `invalid`.

### 4.2 Initial rows

These rows are normative for the seed policy. "No row" is a meaningful result, not an invitation to guess.

| Scheme | Term | Qualifier | Mode | Depth | Direction | Blocked | Equivalence |
|---|---|---|---|---|---|---|---|
| `c2pa@2.5` | `componentOf` | — | composition | direct | directed | `composite_unassessable` | unmatched |
| `c2pa@2.5` | `parentOf` | — | descent | direct | directed | — | wider |
| `hf-card@1` | `base_model` | — | descent | unknown | directed | — | inexact |
| `hf-card@1` | `base_model` | `adapter` | descent | direct | directed | — | wider |
| `hf-card@1` | `base_model` | `finetune` | descent | direct | directed | — | wider |
| `hf-card@1` | `base_model` | `merge` | composition | unknown | directed | `composite_unassessable` | unmatched |
| `hf-card@1` | `base_model` | `quantized` | recipe | direct | directed | — | equivalent |
| `spdx@3.0.1` | `ancestorOf` | — | descent | any | directed | `direction_unverifiable` | unmatched |
| `spdx@3.0.1` | `descendantOf` | — | descent | any | directed | — | equivalent |
| `spdx@3.1-dev` | `finetunedOn` | — | descent | direct | directed | — | wider |
| `urn:aibom:transform:1` | `continued_pretraining` | — | descent | any | directed | — | equivalent |
| `urn:aibom:transform:1` | `homology` | — | correspondence | unknown | symmetric | — | equivalent |

The former `copiedTo`, `derivedFrom`, `hasVariant`, and `memberOf` rows are removed: the claims they routed to the old catch-all class split into `composition` (composite/merge) and residual claims that fit no v1 mode (membership, copying, unspecified derivation). Their declared terms now resolve to no row and yield `relation_unmapped` under §4.3.

These rows include deliberate corrections: `derivedFrom` is not an SPDX 3.0.1 relationship type; `finetunedOn` belongs to the 3.1-dev vocabulary; `ancestorOf` is inverse-oriented for the tested-derived-artifact convention; a direct term is `wider`, not `equivalent`, to an any-depth `descent` claim; and family/component/merge declarations are not pair-decidable lineage.

### 4.3 Resolution and semantics

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Presented : claim carries declared relation
    Presented : (scheme, term, qualifier)
    Presented --> Unmapped : no row for scheme/term
    Presented --> Ambiguous : qualifier mismatch or absent
    Presented --> Mapped : exact row exists
    Mapped : mode, depth, direction, blocked, equivalence
    Mapped --> Blocked : row has blocked code
    Mapped --> Equivalent : equivalence = equivalent
    Mapped --> NonEquivalent : wider, narrower, inexact, unmatched, disjoint
    Blocked --> Inconclusive : abstain, reason = blocked code
    NonEquivalent --> RelationInconsistent : mode or depth mismatch
    RelationInconsistent --> InvalidDecision : claim_parameter_mismatch
    Unmapped --> Inconclusive : relation_unmapped
    Ambiguous --> Inconclusive : relation_ambiguous
    Equivalent --> Assessable : run can proceed
    Assessable --> [*] : per-mode requirements, then run and decision
```

Crosswalk resolution states: mapped, unmapped, ambiguous, and blocked, plus the equivalence outcomes and where each terminal state leads. Every non-mapped or non-equivalent path ends in an abstaining outcome, never a negative one.

Resolution is exact over `(scheme, term, qualifier)`. If qualifier is absent, an unqualified row is selected; if qualifier is present, only an exact qualifier row is selected. The complete edge-case table is:

| Presented `(scheme, term, qualifier)` | Result |
|---|---|
| exact row exists | that row |
| no row for the scheme/term at all | `relation_unmapped` |
| scheme/term exists only with qualifiers, qualifier absent | `relation_ambiguous` |
| scheme/term exists, qualifier present but no exact qualifier row (including an unqualified-only term) | `relation_ambiguous` |
| qualifier-only term presented without its qualifier | `relation_ambiguous` |

A qualifier is never a wildcard and an unknown qualifier is never silently dropped.

The row's `blocked` value is evaluated before `equivalence`. Then:

- `equivalent` means the declared term and assessed claim match in both directions for the declared depth/direction;
- `narrower` means the declared term is narrower than the assessed claim;
- `wider` means the declared term is wider than the assessed claim;
- `inexact` means related but not safely substitutable;
- `unmatched` means no defined relationship is established;
- `disjoint` means the term is known to denote a different relation.

The direction semantics are:

- `descent` requires `directed`, and the direction is tested artifact → candidate (descendant → ancestor). The inverse direction MUST NOT be inferred from a symmetric score.
- `correspondence` requires `symmetric`. A symmetric test is not directed ancestry and MUST NOT be used as a `descent` result.
- `composition` is a non-decisive mode in v1. No `composition` row can yield `satisfied`; the row's blocked code, or `composite_unassessable` for the shipped merge/component rows, applies.

For `recipe`, the claim MUST satisfy `relation = "recipe"`, `declared_depth = "direct"`, and `transformationClass = "quantization"`; for `correspondence` it MUST satisfy `relation = "correspondence"`, a `symmetric` row, and `transformationClass = "homology"`. The recipe/group parameter is part of the claim identity even though the crosswalk row does not name it: two different `recipe` recipes or `correspondence` groups are different claims. An assessed `result.value.relation` that is incompatible with `claim.parameters.mode`, a row `mode` that differs from `claim.parameters.mode`, or a `declared_depth` that differs from the row depth is `relation_inconsistent`. The declared depth MUST equal the row depth; a caller cannot "upgrade" an any-depth term to direct or downgrade a direct term to any. This is the contract's direction/depth honesty rule, and it is intentionally stricter than the current gate, which checks the row depth but does not independently validate the declared direction field.

## 5. Inputs, subjects, and binding

### 5.1 Tested subjects

A lineage decision MUST have at least one `subjects[]` entry with `role = "tested"` and `type = "rep:manifest"`. Its `claim.parameters.candidate` MUST name the candidate manifest, and the cited run MUST carry that manifest as a `candidate` input.

A decisive (`satisfied` or `contradicted`) lineage decision MUST additionally carry:

- a tested `urn:aibom:rep:tensor-subset` subject; and
- a `claim.parameters.candidateTensor` naming the candidate tensor subset, with the cited run carrying that subset as a `candidate` input.

A decision MUST NOT carry more than one tested manifest and one tested tensor-subject in this revision. A locator MAY identify where the bytes were read, but it does not bind them.

The `rep:manifest` construction is the single normative construction in the envelope's representation registry (§4.2 of the envelope): the SHA-256 of the RFC 8785 canonical JSON of the path-sorted `{path, sha256}` entries for the complete file set. Lineage does not define a private manifest variant. The `urn:aibom:rep:tensor-subset` digest identifies the exact normalized tensor population the method read; its normalization and byte encoding are supplied by the method-registration profile. A different tensor subset does not create a different scope, but it must be carried so a consumer can check the evidence actually used.

An `rep:oms-root` value is a different digest construction and MUST NOT be compared to `rep:manifest`. Where an OMS root is supplied, it is matched only against an `rep:oms-root` subject; a manifest binding is required independently.

### 5.2 Candidate, reference-set, null, and fit inputs

`run.inputs` MUST use these roles. There is no decision-level input readback; the decision's claim parameters bind to these inputs under §5.3. `ResourceRef.uri`, like a subject `locator`, is a URI string. Object-valued locators from earlier record-pack drafts are superseded and are `invalid`; structured repository/revision data belongs in a digest-bound artifact or extension, not in `uri` or `locator`.

| Role | Required type | Meaning |
|---|---|---|
| `candidate` | `rep:manifest` and, for decisive outcomes, `urn:aibom:rep:tensor-subset` | The claimed parent artifact named by `claim.parameters.candidate` / `candidateTensor`. |
| `reference_set` | `urn:aibom:rep:catalogue-rows` | The declared pool against which the candidate was ranked. Exactly one is required for `recipe`/`descent`; `correspondence` may omit it only when the authorized method-registration profile explicitly states that the null is not pool-relative. |
| `null` | `urn:aibom:rep:null-distribution` | The calibration null artifact, when calibration is valid. |
| `fit` | `urn:aibom:rep:calibration-fit` | The fitted calibration artifact, when calibration is valid. |
| `calibration_domain` | `urn:aibom:rep:calibration-domain` | The transformation/recipe/group/attack/utility domain the calibration covers. |
| `quantization_recipe` | `urn:aibom:rep:quantization-recipe` | REQUIRED for `recipe`; the declared recipe `R`. Must match `claim.parameters.quantizationRecipe`. |
| `transform_group` | `urn:aibom:rep:transform-group` | REQUIRED for `correspondence`; the declared transform group. Must match `claim.parameters.transformGroup`. |
| `evaluation_context` | contract-authorized type | An attack/utility/evaluation domain relied on by the decision. Must match `claim.parameters.evaluationContexts`. |

The `null`, `fit`, and `calibration_domain` inputs use the role-mapped `ResourceRef` construction defined in §6.2. The calibration reference vocabulary is exactly `null`, `fit`, and `calibration_domain`; the legacy evidence roles `calibration_null` and `calibration_fit` are superseded and MUST NOT be used.

A candidate is an input, never a tested subject. A consumer MUST NOT infer that a candidate is the true parent merely because it is present in the input list. Reference-set membership is part of the measurement and MUST be fixed before the score is produced; a result means "in this declared set", not "among all models".

**Reference-set/gallery ownership and separation.** This contract owns the reference-set invariant and does not delegate it to an unnamed deployment profile. The `reference_set` input is the gallery. For a decisive calibrated outcome the consumer MUST resolve the `reference_set`, `null`, and `fit` artifacts, verify their digests, and require their digests to be pairwise distinct. A `reference_set` that equals the null or fit artifact makes a circular claim and is `invalid` (`calibration_population_overlap`). The subject manifest is not a calibration population merely because it lists files; distinctness is evaluated on the role-bearing input artifacts.

If the method uses a background population, that background MUST be represented either as an additional distinct `evaluation_context` artifact, or as a value derived from the named null or reference-set artifacts by a derivation registered in the method profile. A derived background is not independently carried; the method profile MUST make the derivation recomputable from the named artifacts. An unregistered or non-recomputable background derivation is `unsupported`. This replaces the legacy `backgroundDistribution` field: lineage v1 does not carry an independent background member.

For a declaration naming multiple candidates, v1 requires one decision per candidate pair. A multi-candidate or candidate-set decision is outside v1 and is `invalid` (`aggregation_unregistered`); a single-pair score over one member of a merge/composite declaration is not a decision about the composite claim. A `composition` composite/merge declaration is recorded as `inconclusive`/`composite_unassessable` for the pair under test, not as a synthetic multi-candidate decision.

### 5.3 Run binding and issuer match

**V1 cardinality.** A lineage decision MUST cite exactly one run in `observations[]`, MUST carry exactly one candidate pair (one candidate `rep:manifest` and, for a decisive decision, one candidate `urn:aibom:rep:tensor-subset`), and MUST carry at most one tested manifest and one tested tensor subject. A multi-run or candidate-set decision is outside v1 and is `invalid` with `aggregation_unregistered`; no multi-run decision can be decisive in v1. There is no aggregation profile, no "best" run, and no partial selection.

A lineage decision whose claim has not yet been run, or whose outcome is `inconclusive` for a claim/policy reason, still cites exactly one run: the attempt is the evidence for the hold. A decision MUST NOT be used as a free-standing producer assertion with no run.

A lineage decision's `observations[]` MUST contain the id of the one run whose statistic it evaluates. For a decision to be decisive:

- the cited run MUST resolve to a schema-valid, sealed `kind = "run"` record whose result type and version are `urn:aibom:result:lineage-run:1` / `1.0`;
- the decision and the cited run MUST have the same `issuer`;
- the cited run MUST have `run.status = "completed"`;
- the cited run MUST carry the decision's tested `rep:manifest` and tested `urn:aibom:rep:tensor-subset` role/type/digest pairs, exactly;
- the cited run MUST carry the candidate `rep:manifest` and candidate `urn:aibom:rep:tensor-subset` role/type/digest pairs named by `claim.parameters.candidate` and `candidateTensor`;
- the cited run MUST carry the `reference_set`, `quantization_recipe`, `transform_group`, and `evaluation_context` inputs required by the claim, with role/type/digest equality to the claim parameters;
- the decision's `result.value.relation` and `result.value.transformationClass` MUST equal the run's values unconditionally, as required by §2.3;
- the decision's score and calibration MUST equal the run's statistic and calibration as defined in §6.3.

A decision has no `run` member and no decision-level `inputs` member. `run.method`, candidate inputs, reference-set inputs, and coverage are read from the cited run and compared to the claim parameters and subjects as above. There is no decision-level method or input readback; any such member in an old draft is superseded and MUST NOT be used.

`issuer` names the asserting verifier. A carrier signature proves control of a key; a trust root decides whether that key speaks for `issuer`. A matching decision/run issuer does not prove the claim, and a signature does not prove ancestry.

### 5.4 Failure-run shape

A lineage run with `run.status = "cannot_analyse"` or `out_of_scope` MUST carry at least one reason and a `result.value` with the common required `relation` and `transformationClass` plus the following members. A failure payload MUST NOT carry `calibration` or a non-null statistic:

```text
FailureValue = {
  "failure": {
    "status": "cannot_analyse" | "out_of_scope",
    "attemptedRole": Token,
    "attemptedType": string,
    "locator": URI | absent,
    "reason": Token
  },
  "statistic": {"value": null, "unit": Token}
}
```

`failure.status` MUST equal `run.status`. `attemptedRole` and `attemptedType` describe the artifact the method tried to read; `locator` is a URI locator only. The `failure` object is closed: its members are exactly `status`, `attemptedRole`, `attemptedType`, optional `locator`, and `reason`. `failure` never carries a digest, not even for the tested subject; the subject binding, when known, is carried in `subjects`, not in `failure`. The failure object MUST NOT contain a digest, because the attempted bytes were not obtained and a digest MUST NOT be invented. `run.inputs` and `run.coverage` MAY be omitted. A `cannot_analyse` or `out_of_scope` run MUST NOT carry a non-null statistic or a `calibration` member. A completed run MUST NOT carry `failure` and MUST carry the `statistic` and `calibration` members defined in §6. A run with `run.status = "out_of_scope"` and no score uses `statistic.unit` equal to the unit the method would have used.

### 5.5 Deployed-digest binding

A consumer that applies a decision to a deployed artifact MUST supply the deployed artifact's digest and verify it equals the decision's tested `rep:manifest` digest. A locator, repository name, tag, or model card match is insufficient. If no deployed digest is supplied, or it is not one of the decision's tested manifest digests, the consumer MUST return `unbound` for a decisive decision. This applies even when the stored `decision.outcome` is `satisfied` or `contradicted`.
The binding above says what the consumer MUST verify, not who produced the bytes: the contract fixes the construction of `rep:manifest` (core §4.2), not who runs it. A consumer that does not hold the deployed artifact's bytes MAY establish the deployed `rep:manifest` digest as an attested assertion instead of recomputing it. It verifies an OpenSSF Model Signing bundle signature under core §9.5, checks that the signed root digest equals the root digest the workload declares (`rep:oms-root` compared only with `rep:oms-root`, never with `rep:manifest`), and recomputes the `rep:manifest` entries from the predicate's per-file digest list under the core §4.2 construction. This requires `serialization.method = "files"` with SHA-256 per-file digests, and the recomputed entries MUST cover the same file set the assessor's manifest covers. The consumer SHOULD also recompute the root digest from the same entries and compare it with the root the bundle states, since OMS verifiers are not required to do so; a mismatch is `unbound`. The trust policy then decides whether that signer may assert which files are deployed. OMS filters its own signature file and, by default, `.git`, `.gitignore`, `.gitattributes`, `.github`, and `ignore_paths`, so a recomputed manifest matches the assessor's manifest only when the signer's file set and the assessor's file set are the same files; a mismatch is `unbound`, never a binding to the wrong artifact.

A consumer that holds no bytes and accepts no attestation cannot supply a deployed digest at all. Such a consumer can only carry a decisive lineage record as `unbound`, citing the decision's tested `rep:manifest` digest as the digest the decision is bound to. The decision remains usable as evidence about that artifact; it is not usable as a statement about the consumer's deployment.

## 6. Measurement, calibration, and decision band

### 6.1 Statistic and units

The run's `result.value.statistic` is `{value, unit}`, where `value` is a JSON decimal string matching `^-?(0|[1-9][0-9]*)(\.[0-9]+)?$` or `null`. The decimal-string form is REQUIRED for new records so that binary floating-point serialization cannot change a threshold comparison. A value of `null` means "no usable comparison"; it is not zero and is not a negative result.

The decision's derived `result.value.score` is REQUIRED on every lineage decision and uses the same shape. `unit` is part of the measurement. The initial units are:

- `log10_lr` — base-10 logarithm of a calibrated likelihood ratio; thresholds are in the same unit;
- `canonical_tensor_match` — `identity` only, values `1` or `0`;
- `violations` — reserved for the licence contract, not a lineage unit.

A unit is not decorative. A consumer MUST NOT compare scores in different units, convert units by assumption, or compare an LR to a raw similarity. `method.id`, `method.version`, and `method.digest` identify the code/method that produced the statistic; `run.method.digest` MUST cover the executable/scoring configuration, including the normalization and any recipe needed to interpret the statistic.

### 6.2 Calibration

`calibration` is a REQUIRED result-value object on every completed lineage run and on every lineage decision. It has:

- `status`: `valid`, `missing`, or `out_of_domain`;
- `nullDistribution`: a `CalibrationRef` or `null`;
- `fit`: a `CalibrationRef` or `null`;
- `domain`: a `CalibrationRef` or `null`;
- `digest`: the content digest of the calibration object, excluding `digest` itself, or `null` when no calibration digest exists.

`CalibrationRef` is a contract profile of the envelope `EvidenceRef`: the object `{role, uri, digest, mediaType}` with no `type` member. `role` is REQUIRED and is one of `null`, `fit`, or `calibration_domain`; `uri`, `digest`, and `mediaType` are REQUIRED. No other members are allowed. A calibration reference is not a bare `{type, digest}` and is not a `RecordRef`. The role fixes the artifact's representation type in `run.inputs`: `null` → `urn:aibom:rep:null-distribution`, `fit` → `urn:aibom:rep:calibration-fit`, `calibration_domain` → `urn:aibom:rep:calibration-domain`. One role vocabulary is used in `calibration`, `run.inputs`, and top-level `evidence`: a calibration reference and its evidence entry are identical `EvidenceRef` values, and its run input is the `ResourceRef` whose `role`, `uri`, `digest`, and `mediaType` equal the calibration reference and whose `type` is the role-mapped value.

When `status` is `valid`, all three references and `digest` MUST be present and non-null, and the three references MUST be distinct. Two references with the same digest make the calibration circular and are `invalid` (`calibration_population_overlap`). `nullDistribution.role` MUST be `null`, `fit.role` MUST be `fit`, and `domain.role` MUST be `calibration_domain`. The three references MUST also appear in `run.inputs` as `ResourceRef` values whose `role`, `uri`, `digest`, and `mediaType` equal the calibration reference and whose `type` is the role-mapped value; and each MUST resolve to retrievable bytes matching its digest. Top-level evidence for these artifacts is the identical `EvidenceRef`. For `recipe`/`correspondence`/`descent`, `satisfied` or `contradicted` requires `status = "valid"`.

For `status = "missing"`, `nullDistribution`, `fit`, and `domain` MUST be `null`, and `digest` MAY be `null`; a completed run MUST still carry this explicit object. For `status = "out_of_domain"`, `nullDistribution`, `fit`, and `domain` MUST be present (they identify the calibration that exists) and `digest` MUST be non-null. When `digest` is non-null it is computed by the same rule. `calibration.digest` is the SHA-256 of the RFC 8785 canonical JSON of exactly this object:

```text
{"status":"<status>","nullDistribution":<CalibrationRef|null>,"fit":<CalibrationRef|null>,"domain":<CalibrationRef|null>}
```

The object contains all four members in every case; a missing reference is JSON `null`, not omitted. `digest` itself is excluded. Canonicalization uses the complete `CalibrationRef` objects including `role`, `uri`, `digest`, and `mediaType`, and no `type` member. For the example in §12, the canonical bytes and digest are:

```text
{"domain":{"digest":{"alg":"sha256","value":"135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c"},"mediaType":"application/vnd.aibom.calibration-domain+json","role":"calibration_domain","uri":"https://example.org/evidence/domain-9.json"},"fit":{"digest":{"alg":"sha256","value":"6666666666666666666666666666666666666666666666666666666666666666"},"mediaType":"application/json","role":"fit","uri":"https://example.org/evidence/fit-6.json"},"nullDistribution":{"digest":{"alg":"sha256","value":"5555555555555555555555555555555555555555555555555555555555555555"},"mediaType":"application/json","role":"null","uri":"https://example.org/evidence/null-5.json"},"status":"valid"}
SHA-256 = ef4360bf9db01ffeb869046267b674d3610e9df619487ea568dbe11b2dfdf21d
```

`missing` means no calibration exists for the run. `out_of_domain` means the calibration exists but does not cover the tested transformation, candidate, architecture, recipe, transform group, or threat/utility domain. Both force `inconclusive`; neither is a negative result. A calibration from one domain MUST NOT be reused in another, and threshold/feature/pool changes require a new calibration or an explicitly new contract version.

The calibration-domain artifact is the JCS canonical JSON of a closed object:

```text
CalibrationDomain = {
  "domainType": "urn:aibom:calibration-domain:1",
  "transformationClasses": [Token, ...],
  "candidates": [{type, digest}, ...],
  "quantizationRecipes": [Digest, ...],
  "transformGroups": [Digest, ...],
  "evaluations": [{type, digest}, ...]
}
```

All five arrays are REQUIRED, may be empty, are sorted byte-wise by their canonical JSON encoding, and contain no duplicates. A domain artifact covers a run/decision only when: `transformationClass` is in `transformationClasses`; the exact candidate `{type, digest}` pair is in `candidates`; for `recipe`, the `quantizationRecipe` digest is in `quantizationRecipes`; for `correspondence`, the `transformGroup` digest is in `transformGroups`; and every claimed `evaluationContexts` `{type, digest}` pair is in `evaluations`. A failure of any applicable test makes the calibration `out_of_domain`.

### 6.3 Run/decision equality

The decision's `result.value.score` and `result.value.calibration` are **derived readback**, not independent observations, and are REQUIRED on every lineage decision, including `inconclusive`. For a decision citing a failure run, `score` is `{value: null, unit: <run statistic unit>}` and `calibration` is the run's calibration readback; because a failure run carries no calibration, that readback is the closed object `{"status":"missing","nullDistribution":null,"fit":null,"domain":null,"digest":null}`. The cited run is authoritative. There is no decision-level readback of `run.method` or of candidate inputs; the decision carries only the claim parameters, which bind to the cited run's inputs under §5.3.

For the one-run decision:

- `decision.result.value.score.value` MUST equal the run `statistic.value`, including both being `null`;
- `score.unit` MUST equal `statistic.unit`;
- `decision.result.value.calibration` MUST equal the run `calibration` object exactly, including `status`, all three `CalibrationRef` values, and `digest`. The one exception is a decision citing a failure run: because the run has no `calibration` member, the decision carries the explicit missing-calibration readback defined above.

A mismatch makes the decision `invalid`. If the run cannot be resolved, the consumer result is `indeterminate` even if the copied score looks decisive. The copy MUST NOT rescue, replace, or override the run.

A v1 decision MUST cite exactly one run. A multi-run decision is outside v1 and is `invalid` with `aggregation_unregistered`; it MUST NOT average, vote, or select the best score implicitly. No multi-run decision can be decisive in v1, and the v1 readback has exactly one `runId`.

### 6.4 Band and outcome semantics

For `recipe`/`correspondence`/`descent`, `policy.parameters.procedure` MUST be `urn:aibom:procedure:calibrated-threshold:1`, and `policy.parameters.acceptAt` and `policy.parameters.rejectAt` are REQUIRED whenever the decision has a non-null score or a decisive outcome. `policy.parameters.unit` is REQUIRED for `recipe`/`correspondence`/`descent` and MUST equal the score unit. For `score.value = null`, the unit is still the method/claim unit. `acceptAt` MUST be strictly greater than `rejectAt`. For `identity`, `procedure` MUST be `urn:aibom:procedure:exact-identity:1` and `acceptAt`, `rejectAt`, and `unit` MUST be absent.

The endpoints are inclusive:

```text
score >= acceptAt                         -> accept region
score <= rejectAt                         -> reject region
rejectAt < score < acceptAt               -> abstention band
```

The score is part of the measurement; the band is part of policy. The same score can satisfy one policy and be inconclusive under another. A consumer MUST NOT treat the band as a calibration.

### 6.5 Mapping score to outcome and gate

Three functions are distinct:

1. `expected_outcome = F(claim, policy, run, resolved evidence)` is the outcome the contract requires, computed by the ordered procedure below.
2. `stored_outcome_valid` is true iff `decision.outcome == expected_outcome`. A false result is `invalid` (`score_outcome_inconsistent`); a consumer MUST NOT silently repair the stored value.
3. `gate_read` applies only after the record has been accepted (all binding, trust, schema, evidence, lifecycle, and recomputation checks pass): `accepted + satisfied → pass`, `accepted + contradicted → fail`, `accepted + inconclusive → hold`. Any non-accepted processing status also holds.

For a valid, fully bound decision, `F` is computed in this order:

0. **Identity branch.** Apply §3.1 and stop. Do not consult crosswalk, calibration-domain, or threshold-band rules.
1. **Run usability.** If the run is `cannot_analyse`, the outcome is `inconclusive` and the decision reasons include `probe_unavailable` or the run's first reason. If the run is `out_of_scope`, the outcome is `inconclusive` and the decision reasons include `out_of_scope`. A run with a missing/invalid result shape is a processing failure, not an `inconclusive` assertion.
2. **Null score.** If `statistic.value = null`, the outcome is `inconclusive`, with `no_usable_score` or `probe_unavailable`.
3. **Calibration.** If `calibration.status = "missing"`, the outcome is `inconclusive` with `calibration_missing`. If `calibration.status = "out_of_domain"`, the outcome is `inconclusive` with `calibration_out_of_domain`. An unresolved required calibration artifact is a consumer `indeterminate` condition before `F` is evaluated, not a new outcome.
4. **Coverage.** For a decisive outcome, `run.coverage` MUST be present, `unit` MUST equal the method profile's tensor-population unit, `total` MUST be non-null and greater than zero, and `examined` MUST equal `total`. Otherwise the outcome is `inconclusive` with `coverage_insufficient`, or `coverage_unknown` when `total` is null. Missing coverage or a unit mismatch uses `coverage_insufficient`; zero total uses `coverage_insufficient`.
5. **Region candidate.** Score `>= acceptAt` gives candidate `satisfied`; score `<= rejectAt` gives candidate `contradicted`; otherwise the outcome is `inconclusive` with `score_in_abstention_band`.
6. **Entailment and completeness.** Apply §7 to the candidate. A candidate `satisfied` that fails positive entailment or completeness becomes `inconclusive` with the applicable reason (`directness_unverifiable`, `relation_ambiguous`, `relation_unmapped`, `relation_inconsistent`, `entailment_block`, `omitted_hop`, etc.). A candidate `contradicted` that is not exhaustive becomes `inconclusive` with the applicable reason. `correspondence` is abstain-only: a candidate result in either region is `inconclusive` with `entailment_block`.
7. **Stored outcome.** If `decision.outcome` is not equal to the result of steps 0-6, the record is `invalid`. In particular, `inconclusive` is not a wildcard that can be stored in place of a required decisive outcome.

The first table is exhaustive for the gates that precede the score region. If the stored outcome differs from `expected`, the record is `invalid`; if it matches, the decision is accepted and the gate holds. A run whose own shape or result is invalid is a consumer `invalid`/`unsupported`/`indeterminate` condition before this table, not an `inconclusive` assertion.

| Gate condition | expected | consumer result when stored = expected |
|---|---|---|
| run status `cannot_analyse` or `out_of_scope` | `inconclusive` | accepted; gate `hold`; `out_of_scope` reason for the latter |
| run `completed`, statistic `null` | `inconclusive` | accepted; gate `hold` |
| calibration status not `valid` (`recipe`/`correspondence`/`descent`) | `inconclusive` | accepted; gate `hold` |
| coverage missing, null, zero-total, or incomplete | `inconclusive` | accepted; gate `hold` |
| otherwise | evaluate the region table below | — |

The region table is exhaustive for a completed, bound run with a valid calibration and full coverage; earlier rows take precedence. `stored` is `decision.outcome`, `expected` is `F`, and `consumer result` distinguishes a processing failure from a valid hold.

| Region | Entailment/completeness | stored | expected | consumer result |
|---|---|---|---|---|
| accept | positive entailment and completeness hold | `satisfied` | `satisfied` | accepted; gate `pass` |
| accept | positive entailment and completeness hold | `contradicted` or `inconclusive` | `satisfied` | `invalid` |
| accept | positive entailment fails or completeness blocks | `inconclusive` | `inconclusive` | accepted; gate `hold` |
| accept | positive entailment fails or completeness blocks | `satisfied` or `contradicted` | `inconclusive` | `invalid` |
| reject | negative exhaustive | `contradicted` | `contradicted` | accepted; gate `fail` |
| reject | negative exhaustive | `satisfied` or `inconclusive` | `contradicted` | `invalid` |
| reject | negative not exhaustive | `inconclusive` | `inconclusive` | accepted; gate `hold` |
| reject | negative not exhaustive | `satisfied` or `contradicted` | `inconclusive` | `invalid` |
| abstention band | any | `inconclusive` | `inconclusive` | accepted; gate `hold` |
| abstention band | any | `satisfied` or `contradicted` | `inconclusive` | `invalid` |

`inconclusive`, `cannot_analyse`, `out_of_scope`, missing evidence, expiry, withdrawal, supersession, conflict, unsupported type, and unbound deployment all hold. A run that was not executed (`cannot_analyse`) is not the same as a run that executed and landed in the band. Both hold, but their reasons and readback coverage distinguish them.

`decision.reasons` never changes the outcome. A reason explains a status or an inconclusive result. Unknown reason codes MUST be carried as written; a strict consumer MAY reject an unknown reason under its own policy, but that rejection is separate from the lineage verdict.

## 7. Entailment: what a score may mean

A calibrated score tests a relation. It does not automatically entail the declared relation, depth, direction, or completeness.

### 7.1 Positive entailment

`satisfied` is permitted only when:

- the claim's mode admits a decisive positive in v1: `recipe` and `descent` do; `identity` follows §3.1; `correspondence` is abstain-only and `composition` is non-decisive, so neither can yield `satisfied`;
- for `recipe`/`descent`, the crosswalk row resolves, is not blocked, and has equivalence `equivalent` or `narrower`;
- the assessed relation is compatible with the claim and row;
- the row's direction matches the claim's direction requirement;
- the declared depth equals the row depth;
- the claim can carry the declared depth and direction:
  - `recipe` carries direct recipe-based descent;
  - `descent` carries any-depth directed descent, and does not establish direct/proximate parentage;
  - `identity` follows §3.1;
- calibration (for `recipe`/`descent`), tensor, run-binding, evidence, and deployed-digest requirements pass; `identity` has already taken its own branch;
- for `descent`, at least one `transformation_witness` evidence reference resolves and supports the claimed transformation class. A pairwise similarity score alone is not a transformation witness.

A `wider` row with a positive result yields `inconclusive`/`directness_unverifiable`: the evidence supports the broader assessed claim but not the narrower declared relation. An `inexact` row yields `relation_ambiguous`; `unmatched` or `disjoint` yields `relation_unmapped`; a blocked row yields its blocked code first.

### 7.2 Negative entailment

`contradicted` is permitted only when the claim is exhaustive for the relation actually tested:

- `identity`: exhaustive over the declared canonical tensor representation; a mismatch contradicts identity.
- `recipe`: exhaustive over the declared quantization recipe; a residual in the reject region contradicts that recipe.
- `correspondence`: abstain-only. A failed homology test is never a contradiction, and a passed one never yields `satisfied`; the outcome is `inconclusive` either way.
- `descent`:
  - an any-depth declaration on an `equivalent` row is contradicted by a reject-region score;
  - a `wider` row's negative is decisive for the narrower declared term (the direct-term case), because the assessed any-depth claim fails: a direct declaration on a `wider` row is `contradicted` when the any-depth claim fails;
  - a `narrower` row with a negative yields `relation_ambiguous`;
  - a direct or unknown-depth declaration on a non-`wider`, non-exhaustive row is not contradicted by an any-depth test; it yields `directness_unverifiable` or `relation_inconsistent` as applicable;
  - a missing true candidate means "not this candidate in this set", not "independent" or "no ancestor".
- `composition`: never contradicted by a weight score; it is non-decisive in v1 and not assessable to a decisive outcome by this contract.

An `inexact` row yields `relation_ambiguous`; an `unmatched` or `disjoint` row yields `relation_unmapped`. A missing required reference set yields `calibration_missing` or `evidence_unresolved` as applicable. None of these is a contradiction.

### 7.3 Completeness

`declared_completeness` scopes what `satisfied` means:

- `complete`: the declaration names every parent/hop it asserts; a satisfied `descent` decision must be supported for that declared set.
- `incomplete`: known parents/hops are omitted. A positive pair result MUST NOT be reported as `satisfied` for the whole declaration; the decision is at most `inconclusive` with `relation_inconsistent` or an `omitted_hop` reason, even if the tested pair is supported.
- `unknown`: the issuer does not say. A pair-level positive MAY satisfy only the pair-scoped claim; it MUST NOT be presented as a complete chain.

A clean multi-hop/composite result means "no omitted hop found in this reference set", not "no omitted hop exists".

## 8. Evidence resolution

### 8.1 Required evidence

A lineage decision MUST resolve:

- the one run named in `observations[]`;
- the crosswalk policy artifact;
- the method identified by `run.method`;
- for valid calibration: null, fit, and domain artifacts;
- every evidence reference the decision relies on;
- for decisive outcomes: tested and candidate tensor evidence.

A reference MUST be digest-pinned. Evidence `uri` is a retrieval hint; the digest is the identity. Resolution of `urn:aibom:rep:*` inputs is against local artifact bytes; the URN identifies the representation, not a dereferenceable location. A consumer MUST verify that retrieved bytes match the digest. A missing or unresolvable required evidence item makes the consumer result `indeterminate`. A digest mismatch, malformed reference, or schema-invalid evidence item makes it `invalid`. A withdrawn evidence item cannot support a current decisive outcome; the current read returns `stale` for the withdrawn item under the lifecycle rules. None of these conditions is `contradicted`, and none is converted into a newly minted `inconclusive` decision.

### 8.2 Run evidence

A cited run is authoritative only if:

- the record id recomputes from its canonical body;
- the result type is the lineage-run type and is supported;
- the run is `completed` for a decisive read;
- the run issuer matches the decision issuer;
- the run carries the decision's tested manifest and tensor-subset digests and the claim-bound candidate, reference-set, recipe, group, and evaluation-context inputs; and
- the run method satisfies the claim/profile rules in §1.2, §3.1, and §6.1. The decision has no method readback.

A run with `run.status = "cannot_analyse"` yields `decision.outcome = "inconclusive"`; its coverage readback is the run's coverage when present, otherwise `null`, and its reasons are carried as written. A run with `run.status = "out_of_scope"` yields `decision.outcome = "inconclusive"` with reason `out_of_scope`. `out_of_scope` is a run status and consumer processing concept; it is never a fourth decision outcome. A run that is not `active`, is superseded, or is withdrawn cannot support a current decisive decision. A withdrawn run is retracted evidence and MUST NOT support any current decisive outcome.

### 8.3 Calibration evidence

`calibration.digest` covers the calibration body, not the bytes of the null/fit artifacts. Those artifacts have their own digests. A consumer MUST verify both levels. A valid calibration whose null/fit/domain cannot be resolved is consumer `indeterminate`; a calibration digest that does not recompute, or a reference that does not match its run input, is `invalid`. `calibration_unresolvable` is a consumer processing reason attached to `indeterminate`; it is not a valid producer decision reason and MUST NOT be converted into an `inconclusive` assertion. The only calibration states that drive the outcome function are `missing` → `calibration_missing` and `out_of_domain` → `calibration_out_of_domain`.

The calibration domain MUST cover the transformation class, the candidate/model family, the quantization recipe (for `recipe`), the transform group (for `correspondence`), and every attack/utility evaluation the decision claims to rely on. The exact containment test is the `CalibrationDomain` test in §6.2. A calibration outside that domain is `out_of_domain`; the decision is `inconclusive`.

### 8.4 Transformation witness

For `descent` `satisfied`, at least one evidence reference with role `transformation_witness` MUST resolve. The weight score is not its own witness.

The witness artifact MUST be the JCS canonical JSON of a closed object with media type `application/vnd.aibom.transformation-witness+json`. Its exact bytes are the canonical bytes, exactly as for the crosswalk policy; non-canonical witness bytes are `invalid`:

```text
TransformationWitness = {
  "witnessType": "urn:aibom:transformation-witness:1",
  "mode": "descent",
  "relation": Token,
  "transformationClass": Token,
  "tested": {type, digest},
  "candidate": {type, digest},
  "testedTensor": {type, digest},
  "candidateTensor": {type, digest},
  "method": {id, version, digest},
  "quantizationRecipe": Digest | absent,
  "transformGroup": Digest | absent,
  "statement": string | absent
}
```

`tested` and `candidate` MUST be the `rep:manifest` pairs; `testedTensor` and `candidateTensor` MUST be the `urn:aibom:rep:tensor-subset` pairs; `method` MUST equal the run method. `quantizationRecipe` and `transformGroup` MUST be absent for `descent` (they are used only by witnesses for `recipe`/`correspondence` if a future profile requires them). `tested`, `candidate`, `testedTensor`, `candidateTensor`, and `method` are REQUIRED; `statement` is the only other optional member. `statement` is an optional human note and is not an outcome input.

A witness **supports** the claim if and only if all of the following hold: the artifact digest matches the evidence reference; it parses as the closed object above; `mode = "descent"`; `relation` equals the decision and run relation; `transformationClass` equals the decision and run class; `tested`, `candidate`, `testedTensor`, and `candidateTensor` equal the decision's tested and candidate bindings; and `method` equals the cited run's method id, version, and digest. Any failure means the witness does not support the claim; a decisive outcome is then not permitted. An unresolved witness is consumer `indeterminate`; a malformed or mismatched witness is `invalid`; a well-formed witness that simply does not match is `inconclusive` with `entailment_block`.

A witness need not be a public document. A private evidence reference MAY carry a digest and a retrieval URI; a consumer that cannot resolve it MUST hold. A withdrawn witness cannot support a current decisive outcome; a current read returns `stale`. A witness does not make a symmetric score directed.

### 8.5 Coverage

Coverage is `{examined, total, unit}` with non-negative integers and `total = null` only when the population is genuinely unknown. The run is authoritative. A decision MAY copy coverage in `decision.coverage`, but the copy is not independent evidence and, for a one-run decision, MUST equal the run coverage.

A consumer-local readback of a lineage decision MUST contain `runId` (the resolved run id, or `null`) and `coverage` (the run's coverage object, or `null`), plus `outcome` (the stored outcome) and `processingStatus`. These are **consumer output fields**, not members of the decision record. If the run cannot be resolved, `runId` and `coverage` MUST both be `null`; the consumer MUST NOT fall back to `decision.coverage`. If the run has no coverage member, `decision.coverage` MUST be absent and the readback `coverage` is `null`. The readback is not part of the signed record and has no effect on `decision.outcome`.

For a decisive outcome, `run.coverage` MUST be present, its `unit` MUST equal the tensor-population unit declared by the authorized method profile, `total` MUST be non-null and greater than zero, and `examined` MUST equal `total`. `0/0`, a null total, an unknown unit, or `examined < total` cannot be decisive and yields `inconclusive` with `coverage_insufficient` or `coverage_unknown`. `total = 0` means no tensor population was examined and is not a negative result. A consumer MUST NOT treat `0/224` as a negative result; it is an unexecuted or incomplete observation.

### 8.6 Reason codes

Reason tokens are open lowercase snake-case strings. The seed vocabulary includes:

`aggregation_unregistered`, `calibration_missing`, `calibration_out_of_domain`, `calibration_population_overlap`, `calibration_unresolvable`, `candidate_unavailable`, `claim_parameter_mismatch`, `composite_unassessable`, `coverage_insufficient`, `coverage_unknown`, `directness_unverifiable`, `direction_unverifiable`, `entailment_block`, `evidence_unresolved`, `no_usable_score`, `not_assessable`, `omitted_hop`, `out_of_scope`, `policy_digest_mismatch`, `policy_version_mismatch`, `probe_unavailable`, `relation_ambiguous`, `relation_inconsistent`, `relation_unmapped`, `run_binding_mismatch`, `run_unresolved`, `score_in_abstention_band`, `score_outcome_inconsistent`, `tensor_unavailable`, `unbound`, `unsupported`.

`composite_unassessable` is the row-level hold reason carried by crosswalk rows whose mode is `composition` (§4.2): a well-formed claim the verifier cannot assess from weights in v1. It is distinct from `composite_not_decisive`, a verifier validity check applied to the record itself: a `composition` decision that stores a decisive outcome is `invalid` because no calibrated decisive method exists for the mode in v1 (§2.1).

Reasons never convert an `inconclusive` outcome into `contradicted`. They are for consumers to explain a hold, and for strict consumers to filter.

## 9. Scope, lifecycle, and conflict

### 9.1 Scope key

Scope keys are **projections**. A scope MAY include contract-defined projections of `result.value` members, such as the assessed relation, transformation class, and calibration digest, and MAY include `run.status` as a projection. It MUST NOT include the whole `result.value` object, `decision.outcome`, the record id, `issuedAt`, `expiresAt`, or lifecycle state. Projection values are compared as their exact JSON values; no semantic normalization is applied.

**Run supersession scope** is the tuple of:

- issuer;
- result type URI and exact version;
- contract id, version, and digest when the run carries a contract;
- sorted subject `(role, type, digest)` tuples over every `subjects` entry;
- method id, version, and digest;
- sorted input `(role, type, digest)` tuples.

**Decision supersession scope** is the tuple of:

- issuer;
- contract id, version, digest, and `mediaType`;
- claim predicate and the complete canonical `claim.parameters` object;
- policy id, version, digest, `uri`, `mediaType`, and the complete canonical `policy.parameters` object;
- sorted tested subject `(role, type, digest)` tuples;
- sorted candidate, reference-set, recipe, group, and evaluation-context bindings from the claim parameters, including the complete `quantizationRecipe`/`transformGroup` reference objects when present;
- assessed relation and transformation class.

**Conflict scope** is the decision supersession scope plus the method id, version, and digest, calibration digest, and the sorted candidate/reference-set/recipe/group/evaluation-context input digests of the cited run. Conflict scope deliberately includes the run's measurement inputs but excludes the run id, so independent reruns over the same method and evidence can conflict.

The complete effective `policy.parameters` object is in scope because an external policy digest need not commit to record-level thresholds. A decision with a different `acceptAt`, `rejectAt`, procedure, or unit is a different series and cannot supersede or conflict with this one. The tensor-subset digest is deliberately excluded from the scope key: changing the subset does not create a new claim scope, though it may change coverage and whether the decision is decisive. `issuedAt` and `expiresAt` are not part of any scope.

For the example decision in §12.2, the canonical scope projection is:

```json
{"assessed":{"relation":"descent","transformationClass":"training_descent"},"bindings":{"candidate":[{"digest":{"alg":"sha256","value":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"type":"rep:manifest"}],"referenceSet":[{"digest":{"alg":"sha256","value":"4444444444444444444444444444444444444444444444444444444444444444"},"type":"urn:aibom:rep:catalogue-rows"}]},"claim":{"parameters":{"candidate":{"digest":{"alg":"sha256","value":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"type":"rep:manifest"},"candidateTensor":{"digest":{"alg":"sha256","value":"1111111111111111111111111111111111111111111111111111111111111111"},"type":"urn:aibom:rep:tensor-subset"},"declared_completeness":"complete","declared_depth":"any","declared_origin":"explicit","declared_relation":{"scheme":"spdx@3.0.1","term":"descendantOf"},"evaluationContexts":[],"mode":"descent","predicateLabel":"descendantOf","referenceSet":{"digest":{"alg":"sha256","value":"4444444444444444444444444444444444444444444444444444444444444444"},"type":"urn:aibom:rep:catalogue-rows"}},"predicate":"urn:aibom:lineage:predicate:descends-from:1"},"contract":{"digest":{"alg":"sha256","value":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},"id":"urn:aibom:contract:lineage:1","mediaType":"application/json","version":"1.0"},"issuer":"urn:example:verifier","policy":{"digest":{"alg":"sha256","value":"49d1e7aa281e967a3571296b8148aea395148408e9fb4a491f52fbe99ce60044"},"id":"urn:aibom:policy:crosswalk","mediaType":"application/json","parameters":{"acceptAt":"2","procedure":"urn:aibom:procedure:calibrated-threshold:1","rejectAt":"-2","unit":"log10_lr"},"uri":"https://example.org/aibom/policies/crosswalk-2026-12-15.1.json","version":"2026-12-15.1"},"tested":[{"digest":{"alg":"sha256","value":"7c1e5a0f4b9d2e8a6f3c1b0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f"},"role":"tested","type":"rep:manifest"},{"digest":{"alg":"sha256","value":"a3f1c9e7b5d3a1f0e8c6b4d2a0f9e7c5b3d1a9f8e6c4b2d0a8f7e5c3b1d9a7f6"},"role":"tested","type":"urn:aibom:rep:tensor-subset"}]}
```

### 9.2 Currentness

A record is current when all core currentness conditions hold: its `issuedAt` is within permitted clock skew, its lifecycle state is `active`, it is not expired, no valid same-issuer/same-kind/same-scope supersession exists in the supplied record set, and the trust policy's freshness requirements are met. This section is additive to the envelope's lifecycle rules, not a replacement for them.

`lifecycle.supersedes` on a new sealed, schema-valid record replaces the named records only when the superseding record is authenticated, has the same `issuer`, the same `kind`, and the same supersession scope (run scope for a run, decision scope for a decision) as the target, and satisfies the core `issuedAt`/clock-skew rules. A link that fails any of these conditions is ignored and does not supersede. Supersession is permanent: a later expiry or withdrawal of the superseding record does not revive the superseded record. A withdrawn record retracts itself and the ids it validly supersedes; a withdrawn run MUST NOT support a current decisive outcome.

A consumer MUST NOT treat a superseded record as a current verdict. A superseded record MAY still be cited as historical evidence; a withdrawn record MUST NOT support a current decision. `expires` is evaluated on the record being read and does not change the status of other records.

The snapshot a consumer is given is authoritative by default. A policy that requires a source freshness check MUST say so; a consumer MUST NOT claim to have checked a remote source when it only read a snapshot.

### 9.3 Conflict

Two current, authenticated, schema-valid decisions with the same issuer and the same conflict scope, one `satisfied` and one `contradicted`, conflict. A consumer MUST return `conflict` with reason `decision_conflict` for both until one is superseded or withdrawn. An `inconclusive` decision asserts no opposite, so it neither creates nor resolves a conflict. Decisions from different issuers do not conflict at the protocol level; a consumer's trust policy decides which issuer it accepts.

## 10. Unsupported and invalid behavior

A consumer MUST distinguish a decision it can evaluate from one it cannot:

- unknown or unsupported result type, result type major version, schema, assessment contract, claim predicate, or critical extension → `unsupported`, which maps to **hold**, not `contradicted`;
- an unknown non-critical extension MAY be ignored only if the contract permits it; a must-understand extension that is unknown MUST make the record unsupported;
- a result that is schema-valid but internally inconsistent (score/statistic mismatch, calibration digest mismatch, wrong run type, relation/claim mismatch, claim-parameter mismatch) → `invalid`;
- a required artifact that cannot be resolved → `indeterminate`; an artifact whose digest does not match → `invalid`;
- a valid claim and policy whose evidence supports neither decisive outcome → `inconclusive`; unsupported claim/policy semantics are `unsupported` or `invalid`, never a newly minted `inconclusive` decision. A known predicate whose declared term is unmapped is a valid `inconclusive` decision under §2.4, not a consumer `unsupported` status;
- only a validly bound, calibrated, exhaustive negative may produce `contradicted`.

A consumer MUST NOT turn an unsupported or unresolved record into a negative result, and MUST NOT silently drop a field it does not understand when that field is part of the claim, policy, or evidence semantics.

## 11. Licence assessment: sibling contract or defer?

Licence assessment belongs as a **sibling contract**, not inside lineage, but it SHOULD be deferred from the first normative #78 profile unless the implementation is brought up to the same run/evidence standard. The decisive reasons are:

1. It has a different claim, score unit, and truth condition. Lineage is a weight-level relation test with calibrated score and abstention band; licence is a cross-artifact metadata/rule check whose score is a violation count. Putting licence semantics in the lineage contract would blur "what the weights show" with "what the licence texts permit".
2. It is not a weight-level lineage claim. The claim table explicitly lists license compliance as refused from weights. A licence record can be useful, but it must not inherit lineage's calibrated-score language.
3. The existing prototype already contains the core of a usable sibling: `licence_permits_derivative` and `licence_consistent` predicates, base/candidate licence facts with source, violation-count score, and policy-declared permissive/restrictive sets. The gate also has useful consistency checks (`score_outcome_inconsistent`, `licence_not_derivative`, `licence_facts_inconsistent`).
4. The current licence profile is not yet a complete assessment contract. Its run is optional in practice, its `tool` is a `{name, version}` object rather than the envelope's digest-pinned method, and its `observation.run` is not required for a decision. Those gaps would be copied into the new spec if it were promoted unchanged.

The sibling contract's lineage-derivation route maps roles as follows: licence `candidate` = the lineage decision's tested `rep:manifest`; licence `base` = the candidate `rep:manifest` input of the one cited lineage run; and the lineage `result.value.relation` MUST equal the licence claim's `claim.parameters.derivation.relation`. Both sides use the single core `rep:manifest` construction, so the representation types and digests are directly comparable. The mapping is directional and MUST NOT be reversed. A v1 lineage decision has exactly one candidate manifest. Any future multi-candidate lineage profile MUST require exactly one candidate manifest to equal the licence base and every other candidate to be covered by a separately verified derivation attestation. This is the authoritative cross-contract mapping; a licence reference to a lineage decision MUST use the cited run's candidate input, not a nonexistent lineage `base` subject or decision-level input.

The sibling contract, when written, SHOULD preserve these semantics:

- subjects: exactly two model subjects, roles `base` and `candidate`, digest-bound; a locator-only side makes the decision `indeterminate`/`unbound`;
- claim predicates: `licence_permits_derivative` or `licence_consistent`; the claim and licence expressions are source assertions, not conclusions of law;
- result value: `licences.base` and `licences.candidate`, each `{expression, source}`, with source in `hub-metadata`, `licence-file`, `scancode`, `bom` or a registered extension; the source identifies where the expression was read, not its legal validity;
- run: a real comparison execution with digest-pinned method and inputs, and the licence facts it read; a decisive decision MUST cite a completed run and MUST authenticate and authorize both issuers under the trust policy. Issuer equality is not required by the sibling contract; a consumer MAY require it locally;
- score: integer `violations` in `result.value.score`; `0` ⇒ `satisfied`, `>= 1` ⇒ `contradicted`, `null` ⇒ `inconclusive` with `licence_unobserved`; the outcome MUST match the count;
- policy: `rule` and optional `allowed`, `permissive`, and `restrictive` sets. The sets are policy inputs, not hard-coded knowledge in the consumer. If both sets are present, candidate in `permissive`, base in `restrictive`, and score `0`, the decision is `invalid`/`licence_facts_inconsistent`;
- for `licence_permits_derivative`, identical base and candidate expressions are not evidence of relicensing. A `contradicted` outcome with equal expressions is a policy denial only, never a finding that the licence changed; the distinct-digest and derivation-evidence requirements remain mandatory. The legacy blanket `licence_not_derivative` hold is superseded by the sibling contract's operative-rule procedure;
- no calibration or abstention band is required. The licence decision is a rule/fact check, not an LR test. Do not add an accept/reject band merely for symmetry;
- evidence: the licence texts or scan reports that support each expression, with digest and media type. A missing or withdrawn source is `indeterminate`, not a legal conclusion;
- deployment binding and lifecycle: same as lineage; a licence decision about a model not bound to the deployed bytes is not a decision about the deployed model.

A single component's licence string remains BOM metadata. It needs no assessment record. The sibling contract is for the cross-artifact comparison only.

## 12. Complete examples

The examples use the envelope shape `result` (not `payload`), `{alg, value}` digests, `lifecycle`, `contract`, `observations`, and `decision`. They are compact but valid JSON. The run id, decision id, calibration digest, policy digest, and domain/witness digests were computed with RFC 8785 and SHA-256; the observations reference and every cross-record binding resolve to the shown values. Repeated-byte artifact digests are placeholders for example artifacts, not claims about real models or evidence bytes. The `contract.digest` and `result.schema.digest` values are placeholders for the generated machine-pack artifacts and are replaced when the pack is regenerated.

The decision is a `satisfied` `descent` case with score `3.1` in `log10_lr`, band `[-2, 2]`, full coverage, valid calibration, and the policy digest `49d1e7aa281e967a3571296b8148aea395148408e9fb4a491f52fbe99ce60044`. The decision carries the required `contract`; the run omits it as the envelope permits. `claim.id` is only a local identifier; the mode is in `claim.parameters.mode`, and `predicateLabel` retains the source wording.

### 12.1 Run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "kind": "run",
  "issuer": "urn:example:verifier",
  "issuedAt": "2026-12-05T09:30:00Z",
  "lifecycle": {
    "state": "active"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "7c1e5a0f4b9d2e8a6f3c1b0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f"
      },
      "locator": "https://example.org/x@r7"
    },
    {
      "role": "tested",
      "type": "urn:aibom:rep:tensor-subset",
      "digest": {
        "alg": "sha256",
        "value": "a3f1c9e7b5d3a1f0e8c6b4d2a0f9e7c5b3d1a9f8e6c4b2d0a8f7e5c3b1d9a7f6"
      }
    }
  ],
  "result": {
    "type": "urn:aibom:result:lineage-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:lineage-run:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      }
    },
    "value": {
      "relation": "descent",
      "transformationClass": "training_descent",
      "statistic": {
        "value": "3.1",
        "unit": "log10_lr"
      },
      "calibration": {
        "status": "valid",
        "nullDistribution": {
          "role": "null",
          "uri": "https://example.org/evidence/null-5.json",
          "digest": {
            "alg": "sha256",
            "value": "5555555555555555555555555555555555555555555555555555555555555555"
          },
          "mediaType": "application/json"
        },
        "fit": {
          "role": "fit",
          "uri": "https://example.org/evidence/fit-6.json",
          "digest": {
            "alg": "sha256",
            "value": "6666666666666666666666666666666666666666666666666666666666666666"
          },
          "mediaType": "application/json"
        },
        "domain": {
          "role": "calibration_domain",
          "uri": "https://example.org/evidence/domain-9.json",
          "digest": {
            "alg": "sha256",
            "value": "135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c"
          },
          "mediaType": "application/vnd.aibom.calibration-domain+json"
        },
        "digest": {
          "alg": "sha256",
          "value": "ef4360bf9db01ffeb869046267b674d3610e9df619487ea568dbe11b2dfdf21d"
        }
      }
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:aibom:method:compare",
      "version": "2.0",
      "digest": {
        "alg": "sha256",
        "value": "7777777777777777777777777777777777777777777777777777777777777777"
      }
    },
    "inputs": [
      {
        "role": "candidate",
        "type": "rep:manifest",
        "uri": "https://example.org/a/r3",
        "digest": {
          "alg": "sha256",
          "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }
      },
      {
        "role": "candidate",
        "type": "urn:aibom:rep:tensor-subset",
        "digest": {
          "alg": "sha256",
          "value": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      {
        "role": "reference_set",
        "type": "urn:aibom:rep:catalogue-rows",
        "uri": "https://example.org/catalogues/r9",
        "digest": {
          "alg": "sha256",
          "value": "4444444444444444444444444444444444444444444444444444444444444444"
        }
      },
      {
        "role": "null",
        "type": "urn:aibom:rep:null-distribution",
        "uri": "https://example.org/evidence/null-5.json",
        "digest": {
          "alg": "sha256",
          "value": "5555555555555555555555555555555555555555555555555555555555555555"
        },
        "mediaType": "application/json"
      },
      {
        "role": "fit",
        "type": "urn:aibom:rep:calibration-fit",
        "uri": "https://example.org/evidence/fit-6.json",
        "digest": {
          "alg": "sha256",
          "value": "6666666666666666666666666666666666666666666666666666666666666666"
        },
        "mediaType": "application/json"
      },
      {
        "role": "calibration_domain",
        "type": "urn:aibom:rep:calibration-domain",
        "uri": "https://example.org/evidence/domain-9.json",
        "digest": {
          "alg": "sha256",
          "value": "135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c"
        },
        "mediaType": "application/vnd.aibom.calibration-domain+json"
      }
    ],
    "coverage": {
      "examined": 224,
      "total": 224,
      "unit": "tensors"
    }
  },
  "id": "sha256:bd77953c7d7d8d18073ec86f35692da016e7edc096dfc87e52fe93e1e6a483bc"
}
```

### 12.2 Decision

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "kind": "decision",
  "issuer": "urn:example:verifier",
  "issuedAt": "2026-12-05T10:00:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2027-12-05T10:00:00Z"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "7c1e5a0f4b9d2e8a6f3c1b0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f"
      },
      "locator": "https://example.org/x@r7"
    },
    {
      "role": "tested",
      "type": "urn:aibom:rep:tensor-subset",
      "digest": {
        "alg": "sha256",
        "value": "a3f1c9e7b5d3a1f0e8c6b4d2a0f9e7c5b3d1a9f8e6c4b2d0a8f7e5c3b1d9a7f6"
      }
    }
  ],
  "result": {
    "type": "urn:aibom:result:lineage-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:lineage-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
      }
    },
    "value": {
      "relation": "descent",
      "transformationClass": "training_descent",
      "score": {
        "value": "3.1",
        "unit": "log10_lr"
      },
      "calibration": {
        "status": "valid",
        "nullDistribution": {
          "role": "null",
          "uri": "https://example.org/evidence/null-5.json",
          "digest": {
            "alg": "sha256",
            "value": "5555555555555555555555555555555555555555555555555555555555555555"
          },
          "mediaType": "application/json"
        },
        "fit": {
          "role": "fit",
          "uri": "https://example.org/evidence/fit-6.json",
          "digest": {
            "alg": "sha256",
            "value": "6666666666666666666666666666666666666666666666666666666666666666"
          },
          "mediaType": "application/json"
        },
        "domain": {
          "role": "calibration_domain",
          "uri": "https://example.org/evidence/domain-9.json",
          "digest": {
            "alg": "sha256",
            "value": "135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c"
          },
          "mediaType": "application/vnd.aibom.calibration-domain+json"
        },
        "digest": {
          "alg": "sha256",
          "value": "ef4360bf9db01ffeb869046267b674d3610e9df619487ea568dbe11b2dfdf21d"
        }
      }
    }
  },
  "contract": {
    "id": "urn:aibom:contract:lineage:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    },
    "mediaType": "application/json"
  },
  "claim": {
    "id": "claim-2026-12-05-descent",
    "predicate": "urn:aibom:lineage:predicate:descends-from:1",
    "asserter": "urn:example:publisher",
    "source": {
      "uri": "https://example.org/x/r7/README.md",
      "digest": {
        "alg": "sha256",
        "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
      },
      "mediaType": "text/markdown"
    },
    "parameters": {
      "mode": "descent",
      "predicateLabel": "descendantOf",
      "declared_relation": {
        "scheme": "spdx@3.0.1",
        "term": "descendantOf"
      },
      "declared_depth": "any",
      "declared_origin": "explicit",
      "declared_completeness": "complete",
      "candidate": {
        "type": "rep:manifest",
        "digest": {
          "alg": "sha256",
          "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        }
      },
      "candidateTensor": {
        "type": "urn:aibom:rep:tensor-subset",
        "digest": {
          "alg": "sha256",
          "value": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      },
      "referenceSet": {
        "type": "urn:aibom:rep:catalogue-rows",
        "digest": {
          "alg": "sha256",
          "value": "4444444444444444444444444444444444444444444444444444444444444444"
        }
      },
      "evaluationContexts": []
    }
  },
  "observations": [
    {
      "id": "sha256:bd77953c7d7d8d18073ec86f35692da016e7edc096dfc87e52fe93e1e6a483bc",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:aibom:policy:crosswalk",
    "uri": "https://example.org/aibom/policies/crosswalk-2026-12-15.1.json",
    "version": "2026-12-15.1",
    "digest": {
      "alg": "sha256",
      "value": "49d1e7aa281e967a3571296b8148aea395148408e9fb4a491f52fbe99ce60044"
    },
    "mediaType": "application/json",
    "parameters": {
      "procedure": "urn:aibom:procedure:calibrated-threshold:1",
      "acceptAt": "2",
      "rejectAt": "-2",
      "unit": "log10_lr"
    }
  },
  "decision": {
    "outcome": "satisfied",
    "coverage": {
      "examined": 224,
      "total": 224,
      "unit": "tensors"
    }
  },
  "evidence": [
    {
      "role": "null",
      "uri": "https://example.org/evidence/null-5.json",
      "digest": {
        "alg": "sha256",
        "value": "5555555555555555555555555555555555555555555555555555555555555555"
      },
      "mediaType": "application/json"
    },
    {
      "role": "fit",
      "uri": "https://example.org/evidence/fit-6.json",
      "digest": {
        "alg": "sha256",
        "value": "6666666666666666666666666666666666666666666666666666666666666666"
      },
      "mediaType": "application/json"
    },
    {
      "role": "calibration_domain",
      "uri": "https://example.org/evidence/domain-9.json",
      "digest": {
        "alg": "sha256",
        "value": "135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c"
      },
      "mediaType": "application/vnd.aibom.calibration-domain+json"
    },
    {
      "role": "transformation_witness",
      "uri": "https://example.org/evidence/witness-1.json",
      "digest": {
        "alg": "sha256",
        "value": "44693b596c7cd362bd479885f8d33e8bb552ca63c1da469b32b5ef98e29bde5e"
      },
      "mediaType": "application/vnd.aibom.transformation-witness+json"
    }
  ],
  "id": "sha256:ccd11774148ca24f05d2ac9d09eae9c09cb2e6fff4c2d9dddfbb9a1a3e6ab227"
}
```

### 12.3 Referenced artifacts and vectors

The crosswalk policy artifact is the following JSON object. Its RFC 8785 canonical bytes are the artifact bytes, and their SHA-256 digest is `49d1e7aa281e967a3571296b8148aea395148408e9fb4a491f52fbe99ce60044`:

```text
{
  "id": "urn:aibom:policy:crosswalk",
  "uri": "https://example.org/aibom/policies/crosswalk-2026-12-15.1.json",
  "version": "2026-12-15.1",
  "entries": [
    [
      "c2pa@2.5",
      "componentOf",
      null,
      "composition",
      "direct",
      "directed",
      "composite_unassessable",
      "unmatched"
    ],
    [
      "c2pa@2.5",
      "parentOf",
      null,
      "descent",
      "direct",
      "directed",
      null,
      "wider"
    ],
    [
      "hf-card@1",
      "base_model",
      null,
      "descent",
      "unknown",
      "directed",
      null,
      "inexact"
    ],
    [
      "hf-card@1",
      "base_model",
      "adapter",
      "descent",
      "direct",
      "directed",
      null,
      "wider"
    ],
    [
      "hf-card@1",
      "base_model",
      "finetune",
      "descent",
      "direct",
      "directed",
      null,
      "wider"
    ],
    [
      "hf-card@1",
      "base_model",
      "merge",
      "composition",
      "unknown",
      "directed",
      "composite_unassessable",
      "unmatched"
    ],
    [
      "hf-card@1",
      "base_model",
      "quantized",
      "recipe",
      "direct",
      "directed",
      null,
      "equivalent"
    ],
    [
      "spdx@3.0.1",
      "ancestorOf",
      null,
      "descent",
      "any",
      "directed",
      "direction_unverifiable",
      "unmatched"
    ],
    [
      "spdx@3.0.1",
      "descendantOf",
      null,
      "descent",
      "any",
      "directed",
      null,
      "equivalent"
    ],
    [
      "spdx@3.1-dev",
      "finetunedOn",
      null,
      "descent",
      "direct",
      "directed",
      null,
      "wider"
    ],
    [
      "urn:aibom:transform:1",
      "continued_pretraining",
      null,
      "descent",
      "any",
      "directed",
      null,
      "equivalent"
    ],
    [
      "urn:aibom:transform:1",
      "homology",
      null,
      "correspondence",
      "unknown",
      "symmetric",
      null,
      "equivalent"
    ]
  ],
  "relationClaims": [
    [
      "composition",
      [
        "urn:aibom:lineage:predicate:descends-from:1"
      ]
    ],
    [
      "correspondence",
      [
        "urn:aibom:lineage:predicate:descends-from:1"
      ]
    ],
    [
      "descent",
      [
        "urn:aibom:lineage:predicate:descends-from:1"
      ]
    ],
    [
      "identity",
      [
        "urn:aibom:lineage:predicate:identical-content:1"
      ]
    ],
    [
      "recipe",
      [
        "urn:aibom:lineage:predicate:descends-from:1",
        "urn:aibom:lineage:predicate:quantized-from:1"
      ]
    ]
  ]
}
```

The calibration-domain artifact used by the run and decision is:

```json
{
  "domainType": "urn:aibom:calibration-domain:1",
  "transformationClasses": [
    "training_descent"
  ],
  "candidates": [
    {
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      }
    }
  ],
  "quantizationRecipes": [],
  "transformGroups": [],
  "evaluations": []
}
```

Its JCS canonical bytes have digest `135fe7711e9f6ce085a359c6b29623276f2ce53949ff00bab5e25f418ceafc5c`. The transformation witness artifact is:

```json
{
  "witnessType": "urn:aibom:transformation-witness:1",
  "mode": "descent",
  "relation": "descent",
  "transformationClass": "training_descent",
  "tested": {
    "type": "rep:manifest",
    "digest": {
      "alg": "sha256",
      "value": "7c1e5a0f4b9d2e8a6f3c1b0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f"
    }
  },
  "candidate": {
    "type": "rep:manifest",
    "digest": {
      "alg": "sha256",
      "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    }
  },
  "testedTensor": {
    "type": "urn:aibom:rep:tensor-subset",
    "digest": {
      "alg": "sha256",
      "value": "a3f1c9e7b5d3a1f0e8c6b4d2a0f9e7c5b3d1a9f8e6c4b2d0a8f7e5c3b1d9a7f6"
    }
  },
  "candidateTensor": {
    "type": "urn:aibom:rep:tensor-subset",
    "digest": {
      "alg": "sha256",
      "value": "1111111111111111111111111111111111111111111111111111111111111111"
    }
  },
  "method": {
    "id": "urn:aibom:method:compare",
    "version": "2.0",
    "digest": {
      "alg": "sha256",
      "value": "7777777777777777777777777777777777777777777777777777777777777777"
    }
  }
}
```

Its JCS canonical bytes have digest `44693b596c7cd362bd479885f8d33e8bb552ca63c1da469b32b5ef98e29bde5e`. The calibration digest is `ef4360bf9db01ffeb869046267b674d3610e9df619487ea568dbe11b2dfdf21d`, the run id is `sha256:bd77953c7d7d8d18073ec86f35692da016e7edc096dfc87e52fe93e1e6a483bc`, and the decision id is `sha256:ccd11774148ca24f05d2ac9d09eae9c09cb2e6fff4c2d9dddfbb9a1a3e6ab227`. The decision's scope projection, canonicalized with RFC 8785, is:

```json
{"assessed":{"relation":"descent","transformationClass":"training_descent"},"bindings":{"candidate":[{"digest":{"alg":"sha256","value":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"type":"rep:manifest"}],"referenceSet":[{"digest":{"alg":"sha256","value":"4444444444444444444444444444444444444444444444444444444444444444"},"type":"urn:aibom:rep:catalogue-rows"}]},"claim":{"parameters":{"candidate":{"digest":{"alg":"sha256","value":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"type":"rep:manifest"},"candidateTensor":{"digest":{"alg":"sha256","value":"1111111111111111111111111111111111111111111111111111111111111111"},"type":"urn:aibom:rep:tensor-subset"},"declared_completeness":"complete","declared_depth":"any","declared_origin":"explicit","declared_relation":{"scheme":"spdx@3.0.1","term":"descendantOf"},"evaluationContexts":[],"mode":"descent","predicateLabel":"descendantOf","referenceSet":{"digest":{"alg":"sha256","value":"4444444444444444444444444444444444444444444444444444444444444444"},"type":"urn:aibom:rep:catalogue-rows"}},"predicate":"urn:aibom:lineage:predicate:descends-from:1"},"contract":{"digest":{"alg":"sha256","value":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},"id":"urn:aibom:contract:lineage:1","mediaType":"application/json","version":"1.0"},"issuer":"urn:example:verifier","policy":{"digest":{"alg":"sha256","value":"49d1e7aa281e967a3571296b8148aea395148408e9fb4a491f52fbe99ce60044"},"id":"urn:aibom:policy:crosswalk","mediaType":"application/json","parameters":{"acceptAt":"2","procedure":"urn:aibom:procedure:calibrated-threshold:1","rejectAt":"-2","unit":"log10_lr"},"uri":"https://example.org/aibom/policies/crosswalk-2026-12-15.1.json","version":"2026-12-15.1"},"tested":[{"digest":{"alg":"sha256","value":"7c1e5a0f4b9d2e8a6f3c1b0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f"},"role":"tested","type":"rep:manifest"},{"digest":{"alg":"sha256","value":"a3f1c9e7b5d3a1f0e8c6b4d2a0f9e7c5b3d1a9f8e6c4b2d0a8f7e5c3b1d9a7f6"},"role":"tested","type":"urn:aibom:rep:tensor-subset"}]}
```

A consumer reading this pair recomputes the run id and calibration digest, checks the tested manifest against the deployed bytes, verifies the policy artifact and crosswalk row (`spdx@3.0.1 descendantOf` → descent, any, directed, equivalent), resolves the run and evidence, checks the domain and witness bindings, and only then maps `satisfied` to pass. If the deployed digest is absent, the same pair returns `unbound`.

## 13. Prototype behavior to drop deliberately

The following are not compatibility requirements. They are defects or prototype accidents and SHOULD NOT be preserved:

1. **The identity "no row, no path" state.** No identity crosswalk row plus a generic gate that admits identity is a dead end. This contract chooses a distinct identity path and removes `identity` from crosswalk evaluation.
2. **Crosswalk digest over a code table at a source-code fragment URI.** A policy digest covers the policy artifact, not whichever table happens to be in `check.py`. The URI identifies the actual policy bytes, and the digest covers the id/URI/version/entries/relation claims. The legacy code-table digest is legacy-only.
3. **Decision score/calibration as independent-looking copies.** The run is authoritative. A decision copy must equal the run or the decision is invalid; it cannot stand in for a missing run.
4. **`payload`/top-level lineage fields in the generic envelope.** The new envelope's `result`, `decision`, and profile-specific `policy.parameters` replace them. Domain fields stay out of the core.
5. **Stringly typed or multi-algorithm digest sets and legacy keys.** Drop `pk1`, `ws1`, `copy1`, `family1` as digest keys and the old `{sha256: ...}` shape. Use `{alg, value}` and a sibling representation `type`.
6. **`status` as a catch-all at the top level.** Run state belongs in `run.status`; lifecycle state belongs in `lifecycle`; judgment belongs in `decision.outcome`. Do not reintroduce a top-level `status` that mixes them.
7. **Identity's calibrated-LR ambiguity.** The prototype admits identity into transform claim and negative rules while its crosswalk cannot resolve it. Identity is an equality test and MUST NOT inherit LR thresholds or a requirement for a null fit.
8. **Implicit multi-run aggregation.** No averaging, best-score selection, or voting. A contract version must define aggregation before multiple runs can be decisive.
9. **Decision-copy coverage as a fallback when the run is unresolved.** Consumer readback shows `runId = null` and `coverage = null`, not a reassuring denominator copied from the decision.
10. **Direction inferred from a symmetric score.** `correspondence`/homology is not `descent` ancestry. The direction and depth must come from the declaration and crosswalk, not from the score's shape.
11. **Reasons that can be mistaken for verdict changes.** The outcome is fixed by the contract; reasons explain it. Unknown reasons are carried, never interpreted as a hidden pass/fail bit.
12. **The old catch-all class as a weak positive.** Merge/component declarations take the non-decisive `composition` mode; membership/copy declarations fit no v1 mode and are residual `inconclusive`. None is `satisfied` with a caveat.
13. **A policy version/digest mismatch being treated as a different opinion.** A mismatched or stale policy is not an alternative valid verdict; it is an unresolved/unsupported input and must hold.
14. **The old field-name aliases.** `mapping.status`, `assessed_transform`, `abstention` as a separate top-level object, `method` at top level, `ws1`-style digest keys, and `supersededBy` stored as a second source of truth are all dropped.

## 14. Remaining choices outside this contract

- The production artifact bytes for the result schemas and the canonical JSON contract artifact are generated by the machine pack. Their digests replace the repeated-byte placeholders in §12; the contract does not change when those bytes are regenerated.
- The concrete method-registration profiles for tensor normalization, `recipe` recipes, `correspondence` transform groups, and non-pool-relative `correspondence` nulls are trust-policy artifacts. This contract defines their required content but does not select a method.
- Multi-run aggregation is deliberately unregistered. If needed, it needs a separate contract major version before it can produce a decisive outcome.
- The final licence sibling contract is outside this document. Its lineage-derivation route is fixed by §11.

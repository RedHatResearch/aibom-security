# Skill/package assessment contract

**Envelope spec:** [AI-BOM Assessment Record v1](../assessment-record-v1.md)  
**Status:** draft; all `urn:aibom:` names are unregistered  
**Contract:** `urn:aibom:contract:skills:1`, version `1.0`  
**Canonical contract bytes:** JSON, media type `application/json`; this Markdown is an informative rendering  
**Envelope:** `urn:aibom:assessment-record:1`, `envelopeVersion` `1.0`  
**Run result type:** `urn:aibom:result:skills-run:1`, `typeVersion` `1.0`  
**Decision result type:** `urn:aibom:result:skills-decision:1`, `typeVersion` `1.0`

## 1. Scope and honest limits

This contract defines a **run**, which records a static inspection of one immutable skill bundle, and a **decision**, which records a deterministic policy judgment derived from one cited run and explicitly bound review evidence. Observation and judgment are separate: a run is not a verdict, and a decision is not a new observation.

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174 when, and only when, they appear in all capitals.

This method does not execute the bundle, its scripts, or its entry points. Therefore:

* declared permissions describe declarations, not runtime capabilities;
* static inspection can miss generated, downloaded, reflective, obfuscated, environment-dependent, or interpreter-mediated behaviour;
* no finding means only that this method reported none, not that none exists;
* full file coverage does not imply complete semantic understanding; and
* a review attests to the review's recorded scope, not to runtime behaviour.

Every conforming run and decision MUST carry the limitation `static_inspection_only`. A `satisfied` outcome means only that the named claim survived the stated procedure over the bound evidence. It MUST NOT be presented as a runtime safety guarantee.

## 2. Envelope, result type, schema, and contract

### 2.1 Record shape

Records use the assessment envelope with `envelope: "urn:aibom:assessment-record:1"`, `envelopeVersion: "1.0"`, `kind`, `issuer`, `issuedAt`, `lifecycle`, one or more `subjects`, `result`, and `contract` (REQUIRED on decisions, OPTIONAL on runs). A decision also carries `claim`, `observations`, `policy`, and `decision`; a run carries `run`. Both kinds MAY carry `evidence` and `extensions`.

`id` is `sha256:` plus 64 lowercase hex characters, computed over the RFC 8785 canonical record with only top-level `id` removed. A consumer MUST recompute it before relying on the record.

A digest is `{"alg":"sha256","value":"<64 lowercase hex>"}`; `sha256` is the only algorithm in this version. A locator is retrieval metadata and never substitutes for a digest.

The assessment-record media type is exactly:

```text
application/vnd.aibom.assessment-record+json
```

Decisions cite runs through `observations: [RecordRef, ...]`, not a singular `observation`. Each `RecordRef` contains the run `id`, this media type, and an OPTIONAL retrieval `uri`. External reports belong in top-level `evidence`, never in `observations`.

### 2.2 Result and contract references

`result` is:

```json
{
  "type": "<result-type URI>",
  "typeVersion": "MAJOR.MINOR",
  "schema": {"uri":"<JSON Schema $id>","version":"<version>","digest":{}},
  "value": {}
}
```

`type` and `typeVersion` are REQUIRED; the type's major version and `typeVersion` major MUST agree. `schema` is OPTIONAL and, when present, binds a JSON Schema 2020-12 document validating `result.value` only. It cannot alter the outcome procedure. `result.type` is a semantic URI, not a schema `$id`.

`contract` is REQUIRED on decisions and OPTIONAL on runs, with REQUIRED `{id, version, digest, mediaType}`. For this contract, `id` is `urn:aibom:contract:skills:1`, `version` is `1.0`, and `mediaType` is `application/json`. `digest` is SHA-256 over the exact bytes of the **canonical JSON contract artifact**, not over this Markdown rendering. This Markdown is informative and MUST NOT be used as the digest preimage. Registry entries and record references for this `(id, version)` MUST name the same canonical JSON artifact and media type. If a cited run has a contract, its `id`, `version`, `digest`, and `mediaType` MUST equal the decision's.

A run without `contract` is acceptable only under the core contract-less-run rule: the trust policy MUST permit contract-less observations, the selected registry entry or trusted contract set MUST establish the run's result type and schema (or schema-less mode), and this decision contract MUST accept that result type, exact version, and schema or schema-less mode. The decision contract MUST NOT unilaterally supply missing run semantics. If compatibility cannot be established, the consumer returns `unsupported`. A missing required decision contract is `unsupported`; a contract digest or metadata mismatch is `invalid`.

### 2.3 Subject and method

Each record has exactly one subject in this version: `role: "assessed"`, `kind: "skill"`, `type: "urn:aibom:rep:skill-bundle"`, and a REQUIRED bundle `digest`. `locator` and `mediaType` are OPTIONAL.

`run.method` is REQUIRED with `{id, version, digest}` and OPTIONAL `uri` and `mediaType`. The digest binds the inspector code or immutable tool image. Different method digests are different inspection bases even when tool names match. A method is acceptable only when the trust policy authorizes its `id`, `version`, and `digest`, or the consumer possesses or reproduces the implementation bytes bound by that digest; an authorized method name alone is insufficient.

`run.inputs` MUST contain exactly one entry with role `bundle`, the subject's type and digest, and MAY contain additional digest-bound rule packs or reports. Every input is outcome-relevant scope material under Section 8.1. `run.startedAt` and `run.endedAt` are OPTIONAL; `endedAt` MUST NOT precede `startedAt`.

### 2.4 Payload resolution, openness, and reason vocabulary

This contract governs `urn:aibom:result:skills-run:1` for `kind: "run"` and `urn:aibom:result:skills-decision:1` for `kind: "decision"`, both at `typeVersion` `1.0`. A result type registered for one kind MUST NOT appear on the other kind.

**Schema-less mode.** Both result types have an explicit schema-less mode. When `result.schema` is absent, a consumer that possesses this contract and is authorized to use it MUST apply Sections 3 and 4 as the complete payload semantics. A trust policy MAY require a schema, in which case schema-less records are `unsupported`. A schema supplied later MUST NOT relax, contradict, or add outcome-determining requirements to this contract.

When `result.schema` is present, it MUST be JSON Schema draft 2020-12, its parsed `$id` MUST equal `schema.uri`, and `schema.digest` MUST cover the exact schema-document bytes. This contract does not pin a schema digest in version 1.0: the exact digest MUST be authorized for the exact `(kind, type, typeVersion)` tuple by the pinned registry entry or trusted contract set, and the schema MUST be a faithful shape schema for the closed payloads below. An unauthorized or unavailable schema is `unsupported`; schema bytes, `$id`, version, or digest that are inconsistent are `invalid`. An explicit schema takes precedence over a registry or contract default and MUST NOT be replaced by a fallback. A schema cannot alter the outcome procedure.

**Closed payloads.** The envelope is closed by the core. For both result types, `result.value` and every object defined within it are closed: an unknown member is `invalid`. `claim.parameters` and `policy.parameters` are also closed. All outcome-determining members are REQUIRED. The open positions are the token-valued fields that this contract explicitly describes as open, including permission strings, capability identifiers, script `language`, `ruleId`, `severity`, bundle `format`, and reason and limitation tokens. Openness of a token does not permit unknown object members. Version 1.0 has no payload extension member.

Vendor-specific or experimental additions MUST use the envelope `extensions` member. An unknown critical extension is `unsupported`; an unknown noncritical extension is preserved and ignored for assessment logic; a recognized extension with an invalid value is `invalid`. An extension MUST NOT change core outcome semantics, the record-id algorithm, or this contract's decision procedure.

**Reason vocabulary.** Reason and limitation tokens are open lowercase snake-case strings. An unknown reason MUST be carried verbatim and ignored for outcome logic. A consumer MAY apply a separate strict reason allowlist, but that rejection is consumer policy and MUST NOT rewrite the record's outcome. Closed enum fields include `run.status`, `bundle.digestStatus`, permission `state`, `kind`, and `status`, capability `basis`, review `disposition`, `decision.outcome`, and `lifecycle.state`; an unknown value in a known closed payload is `invalid`. Unknown result types, contracts, schemas, and critical extensions are `unsupported`, not `invalid`.

**Deterministic recomputation.** The decision procedure in Section 5 is deterministically recomputable from the record, the cited run, the policy, the relied-upon evidence, and the trust policy. A consumer MUST recompute the outcome and the decision readbacks; a mismatch is `invalid`.

## 3. Bundle identity and run payload

### 3.1 Immutable bundle digest

The `urn:aibom:rep:skill-bundle` digest is SHA-256 over the RFC 8785 canonical JSON inventory of bundle entries sorted by relative UTF-8 slash-separated `path`. Paths MUST be non-empty, relative, free of `.` and `..`, and unique. Entries are:

* regular file: `{"path":...,"kind":"file","sha256":<raw-file sha256>,"bytes":<length>}`;
* symbolic link, not followed: `{"path":...,"kind":"symlink","target":...}`;
* anything else: `{"path":...,"kind":"other"}`.

Empty directories are omitted. File mode, ownership, timestamps, archive metadata, and empty directories are not bound; when they could affect installation or execution, the run MUST disclose `entry_metadata_not_bound`.

### 3.2 Run result value

For `urn:aibom:result:skills-run:1`, `result.value` has REQUIRED members:

| Member | Meaning |
|---|---|
| `score` | Raw readback `{value,unit}`; unit is `static_findings`, value is the number of `findings`, or null for a non-completed run |
| `bundle` | Binding and inventory counts, below |
| `permissions` | Declaration state, exact declared set, and sources |
| `scripts` | Discovered scripts and inspection state |
| `entryPoints` | Declared or inferred entry points and inspection state |
| `flags` | Open static flags |
| `findings` | Structured static rule findings |
| `capabilities` | Explicitly inferred capabilities and their bases |
| `coverage` | Detailed coverage |
| `limitations` | Open tokens; MUST include `static_inspection_only` |

The run score is only a finding count. It is not a safety score, probability, or calibrated value, and a decision MUST NOT threshold it. This contract defines no calibration procedure.

`bundle` contains REQUIRED `digest`, `digestStatus`, `format`, `files`, `bytes`, and `entries`. `digest` MUST equal the subject digest. `digestStatus` is `verified`, `unverified`, or `mismatch`; `observedDigest` is REQUIRED for `mismatch`. Counts are non-negative integers or null when unknown. A completed run MUST be `verified` with non-null counts, and only a completed verified run supports a decisive decision.

### 3.3 Run status and coverage

`run.status` is:

* `completed`: a usable observation was produced, possibly with incomplete coverage;
* `cannot_analyse`: no usable inspection was produced; or
* `out_of_scope`: the artifact is outside the method's supported scope.

There is no `recorded` run status. The latter two states REQUIRE at least one `run.reasons` token and a null run score. Neither is a negative security finding.

`result.value.coverage` is REQUIRED:

```json
{
  "files": {"examined":0,"total":0,"unit":"files"},
  "bytes": {"examined":0,"total":0,"unit":"bytes"},
  "entryPoints": {"examined":0,"total":0,"unit":"entry_points"},
  "permissionSources": {"examined":0,"total":0,"unit":"permission_sources"},
  "complete": false,
  "omissions": [{"path":"optional","reason":"unsupported_language","count":1}]
}
```

Counts are JSON non-negative integers; `total` MAY be null when unknown. `omissions` is REQUIRED and MAY be empty; each omission requires `reason`, with OPTIONAL `path` and `count`. Hashing is inventory, not semantic examination. Unsupported code, size/depth limits, unreadable files, and unresolved entry points MUST appear as omissions.

`complete` MUST be true exactly when every total is non-null, every `examined == total`, `omissions` is empty, every script and entry point was inspected, no permission source is unreadable, and the bundle digest is verified. Core `run.coverage` is REQUIRED by this contract and MUST exactly equal `result.value.coverage.files`; a mismatch is invalid.

### 3.4 Permissions and sources

`permissions` has:

```text
{"state":"declared | empty | absent | unreadable","declared":["..."],"sources":[PermissionSource]}
```

Permission strings are verbatim, case-sensitive, exact strings in a canonical sorted set. There are no wildcard, prefix, or implication semantics: `filesystem.read` does not imply `filesystem.write`, and `*` is not special.

A `PermissionSource` has REQUIRED `kind` (`bundle_manifest`, `skill_metadata`, `package_metadata`, `external_report`, or `other`) and `status` (`parsed`, `empty`, `not_present`, or `unreadable`). Digest presence is status-dependent:

* `parsed` and `empty` REQUIRE `digest` of the exact source bytes that were read. A bundle-internal digest MUST match that file's inventory digest. `digestStatus` is REQUIRED and is `verified` or `unverified`; it MUST be `verified` when the source is bundle-internal or the consumer has verified the external bytes.
* `not_present` means that no source bytes exist at the examined location. `digest` and `digestStatus` MUST be absent. The source is identified by its `kind` and, for a bundle-internal location, its bundle-relative `path`; an external `uri` identifies the attempted location.
* `unreadable` means that a source exists or was attempted but bytes could not be obtained or parsed. `digest` and `digestStatus` MUST be absent unless complete bytes were obtained but could not be parsed, in which case `digest` and `digestStatus: "unverified"` MAY be present. `reason` is REQUIRED.

Bundle-internal kinds REQUIRE bundle-relative `path`; external reports REQUIRE `uri`. `mediaType` and `declarationPath` are OPTIONAL. At least one bundle-internal source is REQUIRED; an external report cannot replace inspection of the bundle's declaration locations. A digest is required for every source whose bytes were read, and no fabricated digest is permitted for an absent or unreadable source.

The overall state is derived:

1. any `unreadable` source gives `unreadable`;
2. otherwise any parsed non-empty declaration gives `declared`;
3. otherwise at least one parsed/empty source with all parsed sets empty gives `empty`;
4. otherwise every source `not_present` gives `absent`;
5. any other combination is uninspectable.

Multiple declarations contribute their union. `absent` means no declaration was found in examined locations, not that runtime capabilities are absent. An `unreadable` source or a `parsed` source whose digest is not verified prevents `complete` and prevents a decisive outcome.

### 3.5 Scripts, entry points, findings, and capabilities

Each script has REQUIRED `path`, inventory-matching `digest`, open `language`, boolean `entryPoint`, open `capabilities`, boolean `inspected`, and nullable `reason`. `reason` is REQUIRED when `inspected` is false.

Each entry point has REQUIRED `path`, inventory-matching `digest` when it names a file, `kind` (`script`, `manifest_command`, `binary`, or `other`), `capabilities`, and `inspected`, with OPTIONAL `command` and conditionally REQUIRED `reason`. An unresolved target MUST be `inspected: false`.

A flag has REQUIRED open `code` and OPTIONAL `capability`, `path`, `message`, and `evidenceRef`. A finding has REQUIRED `ruleId`, open `severity`, and `message`, with OPTIONAL `capability`, `path`, positive `line` and `column`, `fingerprint`, and `evidenceRef`. Documented severities are `info`, `low`, `medium`, `high`, and `critical`; unknown severities are preserved and have no independent outcome effect.

`evidenceRef`, whenever used in flags, findings, or decision readback, is an **object**, not an array index. It MUST repeat the complete digest-pinned reference (`uri`, `digest`, `mediaType`, OPTIONAL `role`, and `recordId` exactly when the target is an assessment record) of an entry in the containing record's top-level `evidence`. Resolution requires exact agreement of those fields. A positional index MAY be added for display only; it MUST NOT be the sole binding. If several entries have the same digest but conflicting URI, media type, or record identity and the reference is relied upon, the consumer returns `indeterminate` with `evidence_ambiguous`; an existing valid decision may carry `inconclusive` only when the ambiguity is itself the contract-defined undecidable observation. Duplicate identical entries do not increase an approval count.

A capability entry has REQUIRED `id`, `basis` (`permission`, `script`, `entry_point`, `flag`, or `finding`), and OPTIONAL `evidencePaths`. For decisions, the observed capability set `C` is the exact-string union of declared permissions, `capabilities[].id`, script and entry-point capabilities, flag capabilities, and finding capabilities. Duplicates do not increase counts.

## 4. Decision claims and policy

### 4.1 Common requirements

A decision has exactly one assessed subject, exactly one `observations` entry, one `claim`, one `policy`, one `decision`, and result type `urn:aibom:result:skills-decision:1`. The single-entry `observations` array is the complete v1 observation cardinality: a decision citing more than one run is `unsupported` with `multiple_runs_unsupported`, and a producer MUST NOT discard extra runs to form a decision. This is not a claim that an arbitrary caller-supplied collection of runs can be reduced to one.

The cited run MUST resolve and have a valid id, `kind: "run"`, the assessment-record media type, the same assessed subject digest as the decision, a supported skills-run type, compatible contract binding, and current lifecycle. The decision issuer and run issuer MAY differ, as the core permits. Each MUST be independently authenticated and authorized by the consumer's trust policy; a decision signature does not authenticate the run issuer and a run signature does not authenticate the decision issuer. A trust policy MAY require the same issuer for a particular reliance decision, but that is consumer policy and not record validity. A decision MUST NOT silently substitute a different run.

`decision.coverage` is REQUIRED and MUST equal the cited run's `run.coverage`. It is required for every decision, including `inconclusive`, so an unresolved run cannot be the basis of a conforming decision readback; see Section 5.1. `result.value.bundleDigest` is REQUIRED and MUST equal the subject and run bundle. Every review readback's `bundleDigest` MUST equal it as well. These are verified readbacks, not independent observations.

### 4.4 Decision result value

For `urn:aibom:result:skills-decision:1`, `result.value` is closed and has the following members. “Required for” states the predicates and outcomes for which the member is REQUIRED; a member not required for the selected predicate MUST be absent, and a member that is required MUST be present even when its value is empty or null.

| Member | Type | Required for |
|---|---|---|
| `score` | `{value, unit}` | Always. `value` is the non-negative integer derived in Section 5 for `satisfied` and `contradicted`, and null for every `inconclusive`. `unit` is `denied_permissions` or `unreviewed_capabilities` according to the predicate. |
| `bundleDigest` | `Digest` | Always; equals subject, run bundle, and every relied-upon review's bundle digest |
| `limitations` | `[Token, ...]` | Always; MUST include `static_inspection_only` and retain every applicable run limitation |
| `deniedPermissions` | `[string, ...]` | `no-denied-permission`, sorted; empty for `satisfied`, the nonempty violation set for `contradicted`. MUST be absent for `no-unreviewed-capability`. |
| `reviewedCapabilities` | `[string, ...]` | `no-unreviewed-capability`, sorted subset of `R` meeting `minimumApprovals`; empty when none meet it. MUST be absent for `no-denied-permission`. |
| `unreviewedCapabilities` | `[string, ...]` | `no-unreviewed-capability`, sorted `R \\ reviewedCapabilities`; empty for `satisfied`, nonempty for `contradicted`. MUST be absent for `no-denied-permission`. |
| `reviews` | `[ReviewReadback, ...]` | `no-unreviewed-capability`, possibly empty, as defined in Section 6.2. MUST be absent for `no-denied-permission`. |

For an `inconclusive` decision whose run and policy are known, the predicate-specific members remain REQUIRED when they can be computed from verified inputs; otherwise they MUST be empty arrays and `score.value` MUST be null. `reviews` MUST NOT describe an unresolved or unauthenticated report as inspected. A member whose value cannot be computed because required evidence is unavailable MUST be empty rather than fabricated; the consumer processing status is `indeterminate` where Section 5.1 requires it, and the decision MUST NOT be presented as a newly computed verdict. An `inconclusive` decision whose required evidence is unavailable is not a conforming basis for a verified readback; it remains subject to the consumer's `indeterminate` result.

`limitations` on a run or decision is an open array of lowercase snake-case tokens. Every conforming run and decision MUST include `static_inspection_only`. The decision MUST also retain `declarations_not_runtime_permissions`, `runtime_behavior_not_observed`, `external_reports_not_reexecuted`, `binary_content_not_interpreted`, `entry_metadata_not_bound`, and `permission_declaration_absent` whenever the cited run carries them, and MUST include `review_attests_process_not_runtime` when review evidence is used.

For `satisfied` and `contradicted`, `result.value.score` is the non-negative integer derived below. For every `inconclusive`, its value MUST be null. The unit remains predicate-specific. This score is policy-dependent decision detail derived from the cited run and policy; it is not a raw measurement, does not replace `decision.outcome`, and a mismatch with the procedure makes the decision invalid.

### 4.2 Predicates

**`urn:aibom:skills:predicate:no-denied-permission:1`** claims only: “The declared permission set in the bound bundle contains no member of the policy's denied set.” It does not claim that runtime cannot exercise a denied capability. OPTIONAL `claim.parameters.denied`, if present, MUST equal the policy's denied set.

**`urn:aibom:skills:predicate:no-unreviewed-capability:1`** claims: “Every observed capability for which policy requires review has the required valid approving review evidence.” OPTIONAL `claim.parameters.capabilities`, if present, MUST equal `policy.parameters.requiredReview.capabilities`. Approval does not override a denial; a separate no-denied-permission decision is needed for that claim.

### 4.3 Policy parameters

`policy` has REQUIRED `id`, `version`, `digest`, and complete effective `parameters`, with OPTIONAL `uri` and `mediaType`. The parameters are:

```json
{
  "allowed": ["filesystem.read"],
  "denied": ["shell.exec"],
  "requiredReview": {
    "capabilities": ["network.egress"],
    "allNotAllowed": true,
    "minimumApprovals": 1,
    "acceptedReviewers": ["urn:example:security-review"],
    "notBefore": "2026-01-01T00:00:00Z"
  },
  "minimumCoverage": "complete",
  "requireDeclaredPermissions": true
}
```

`allowed` and `denied` are REQUIRED arrays of unique exact strings and MUST be disjoint. `requiredReview.capabilities` is REQUIRED and unique. `allNotAllowed` is REQUIRED; when true, every observed capability outside `allowed` also needs review. `minimumApprovals` is REQUIRED and positive per capability. `acceptedReviewers` is REQUIRED and unique; empty means no reviewer is accepted. OPTIONAL `notBefore` is the earliest acceptable `reviewedAt`. `minimumCoverage` is REQUIRED and MUST be `complete` in this version; sampling cannot establish either universal absence claim. `requireDeclaredPermissions` is REQUIRED.

Malformed policy, duplicates, overlap, or unsupported coverage requirements make the policy invalid. A producer MUST NOT emit a decisive outcome under it; a consumer MUST abstain with `policy_invalid` or `policy_unsupported`, not invent defaults.

## 5. Deterministic decision procedure

A producer MUST apply these steps in order, and a consumer recomputing the decision MUST obtain the same result. A decision disagreeing with the procedure is invalid and MUST NOT be used as pass or fail.

### 5.1 Common preconditions and processing statuses

`unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` are **consumer processing statuses**, not decision outcomes. A consumer MUST NOT mint an `inconclusive` decision to represent them, and MUST NOT map them to `satisfied` or `contradicted`. `inconclusive` is reserved for a valid, known run and contract where the evidence supports neither decisive outcome. An existing inconclusive decision remains readable, but a must-understand consumer accepts it only when every required semantic and evidence check passes.

Apply the core resolution and verification procedure first, then these ordered checks. A producer MUST NOT emit a decisive outcome unless all applicable checks pass. A consumer returns the listed processing status and abstains; it does not rewrite the record.

1. **Envelope, identity, and policy.** Validate the envelope, id, result type/version, contract, optional schema, subject, and policy. A malformed id or record, schema violation, closed-payload violation, or digest/readback mismatch is `invalid`. A missing required decision contract, unknown contract, unknown result type or exact version, unknown schema semantics, or unknown critical extension is `unsupported`. A contract digest or metadata mismatch is `invalid`. Missing external policy bytes are `indeterminate`; malformed policy is `invalid`; an unauthorized policy or issuer is `untrusted`; an unmet subject expectation is `unbound`.
2. **Resolve the single run.** An unavailable run or required run artifact is `indeterminate` with `run_unresolved`. A run whose result type or exact version is unknown is `unsupported` with `run_type_unsupported`. A run contract that is absent without satisfying Section 2.2, or whose contract identity differs, is `unsupported` when compatibility cannot be established and `invalid` when a present binding's digest or metadata disagrees (`run_contract_mismatch`). A subject mismatch is `unbound` (or `invalid` when the record bindings are internally inconsistent), with `subject_mismatch`. A non-current run is `stale` under Section 8.2; a withdrawn run is retracted and cannot support a decisive outcome. An unresolved run MUST NOT produce a newly minted `inconclusive` decision.
3. **Known unusable observation.** For a resolvable, authentic, known-type run with `cannot_analyse` or `out_of_scope`, copy the applicable run reasons and return `inconclusive` with a null score. This is the only run-status route to `inconclusive`.
4. **Completed observation and coverage.** Require `completed`, a verified bundle digest, and `coverage.complete == true`. Otherwise return `inconclusive` with `coverage_incomplete`, `coverage_unknown`, `bundle_digest_mismatch`, or a more specific run reason. Null denominators are unknown, not zero. A completed run with incomplete inspection is a valid known observation that supports neither universal absence claim, so `inconclusive` is the correct outcome.
5. **Inspectable permissions.** `unreadable` gives `inconclusive` with `permission_source_unreadable`. `absent` gives `inconclusive` with `permission_declaration_absent` when policy requires declarations; when policy permits it, `absent` contributes an empty set and that limitation MUST be retained.
6. **Review evidence.** Resolve, digest-verify, parse, authenticate, and authorize every relied-upon review under Section 6.2. A review that cannot be retrieved is `indeterminate` with `review_unresolved`; digest or parse failure is `invalid` with `review_digest_mismatch`; an unauthenticated or unauthorized reviewer is `untrusted` with `review_unauthenticated` or `review_unauthorized`. Missing required review evidence is `indeterminate`. None of these conditions may become a missing-review violation or a newly minted `inconclusive` decision.
7. **Remaining evidence and lifecycle.** Missing required evidence is `indeterminate`; malformed or digest-mismatched evidence is `invalid`; superseded history and withdrawn evidence are not current and cannot support a decisive outcome unless the contract and trust policy explicitly permit historical use, and never when the withdrawal retracts the relied-upon assertion. A stale decision is `stale`; a conflicting current decision set is `conflict` with `decision_conflict`.

Only when steps 1-7 establish a valid known run, contract, policy, and evidence can the predicate yield `satisfied` or `contradicted`. A `cannot_analyse` run, incomplete inspection, or another usable-but-undecidable observation yields `inconclusive` as stated above. `contradicted` requires a completed observation and a positive violation.

### 5.2 No denied permission

Let `P` be the sorted declared set and `D` the sorted denied set:

```text
violations = P ∩ D
score.value = |violations|
score.unit = "denied_permissions"
result.value.deniedPermissions = violations
```

Non-empty violations give `contradicted`; empty violations give `satisfied`. `allowed` does not override `denied`. `denied_permission_present` SHOULD appear in decision reasons for a contradiction.

### 5.3 No unreviewed capability

Let `C` be the observed capability set, `L = requiredReview.capabilities`, and `A = allowed`. The review-required set is:

```text
R = (L ∩ C) ∪ ({c in C | c not in A} if allNotAllowed else empty)
```

A valid approval for capability `c` requires all of the following:

* a top-level `evidence` entry with role `capability-review`, media type `application/vnd.dsse+json`, and a digest of the exact DSSE envelope octets;
* a review document conforming to Section 6.2 whose `bundleDigest` equals the assessed bundle;
* an authenticated reviewer whose authenticated URI is in `acceptedReviewers` and is identical in the report and decision readback;
* `reviewedAt` no later than the decision's `issuedAt`, and no earlier than `notBefore` when present; and
* an `approved` disposition for `c` after the deterministic reduction below.

An unauthenticated or unauthorized review is not an approval, a rejection, or a conflict. It MUST NOT be counted toward `minimumApprovals` and MUST NOT cause `contradicted`. A review is authorized only when the trust policy maps a verified review signature to the `reviewer` URI and authorizes that URI for `acceptedReviewers`; a decision signature, a matching `reviewer` string, or a digest does not authenticate the reviewer.

**Deterministic review reduction.** Apply these steps in order to all relied-upon review evidence:

1. **Validate each report.** A report with duplicate `capability` entries is malformed, including exact duplicates. Reject it as `invalid` with `review_duplicate_capability`; do not deduplicate it and do not convert it into a conflict. A report whose signature is cryptographically invalid is `invalid` with `review_signature_invalid`. A report that cannot be retrieved is `indeterminate` with `review_unresolved`. A report whose digest does not match is `invalid` with `review_digest_mismatch`.
2. **Authenticate and authorize.** Group reports by the authenticated `reviewer` URI established under Section 6.2, not by the asserted string and not by report digest. An unauthenticated reviewer gives `untrusted` with `review_unauthenticated`; a cryptographically valid signature by a key not authorized for the asserted reviewer, or a reviewer not in `acceptedReviewers`, gives `untrusted` with `review_unauthorized`. Such a report contributes no disposition. Multiple signatures or reports from one reviewer count once for that reviewer.
3. **Reduce each reviewer and capability.** For each `c` in `R`, collect the dispositions for `c` across all of that reviewer's valid reports. No entries means no disposition; only `approved` means approved; only `rejected` means rejected; both means **reviewer conflict** for `c`. Report count, `reviewedAt` order, and array order MUST NOT break a tie.
4. **Classify each capability.** Let `approvals(c)` and `rejections(c)` be the numbers of distinct authenticated, authorized reviewers whose reduced disposition for `c` is approved or rejected:
   * `conflict` if any reviewer has both dispositions for `c`;
   * otherwise `rejected` if `rejections(c) > 0` (a rejection overrides approvals from other reviewers);
   * otherwise `approved` if `approvals(c) >= minimumApprovals`;
   * otherwise `insufficient` if `approvals(c) > 0`;
   * otherwise `unreviewed`.
5. **Apply the outcome.** Let `reviewedCapabilities` be the sorted set of capabilities classified `approved`, and let `U = R \ reviewedCapabilities` be sorted into `unreviewedCapabilities`:
   * if any capability is `conflict`, the decision is `inconclusive` with `review_conflict`, `score.value` is null, and `U` includes every capability not classified `approved`;
   * otherwise, if any capability is `rejected`, the decision is `contradicted` with `review_rejected` only when every capability in `R` is `approved` or `rejected`; if any capability is `insufficient` or `unreviewed`, the consumer returns `indeterminate` for the missing approval evidence and no decisive outcome is accepted;
   * otherwise, if `U` is empty, the decision is `satisfied`;
   * otherwise the consumer returns `indeterminate`: `required_review_missing` when no valid review disposition covers a capability, `review_scope_mismatch` when a valid report does not cover the capability or assessed bundle, and `review_insufficient` when approvals are below `minimumApprovals`. Missing, insufficient, out-of-scope, unauthenticated, or unauthorized approval evidence MUST NOT be converted into `contradicted`, and an `inconclusive` decision MUST NOT be minted for these conditions.

For a `contradicted` decision under this rule, `U` is exactly the set of capabilities classified `rejected`, and:

```text
score.value = |U|
score.unit = "unreviewed_capabilities"
```

For `satisfied`, `U` is empty and `score.value` is `0`. For `inconclusive`, `score.value` is null. `review_rejected` is emitted exactly when the `contradicted` branch above is taken; it MUST NOT be emitted for a missing, unresolved, unauthenticated, unauthorized, or non-covering review. A resolved report that does not cover the capability or bundle is not an approval and does not by itself refute the claim.

### 5.4 Reasons

`decision.reasons` is REQUIRED and non-empty for `inconclusive`, OPTIONAL otherwise. A reason explains a result and never changes it. Unknown reason tokens MUST be carried verbatim and MUST NOT flip an outcome. A consumer MAY apply a separate strict-reason allowlist, but that rejection is consumer policy and MUST NOT rewrite the record's outcome.

## 6. Evidence and review binding

### 6.1 Evidence references

Every top-level `evidence` entry has REQUIRED `uri`, `digest`, and `mediaType`, with OPTIONAL `role`. Non-record evidence MUST omit `recordId`. Assessment-record evidence MUST use the assessment-record media type and a `recordId` satisfying `digest.alg + ":" + digest.value == recordId`. Documented roles include `static-report`, `capability-review`, and `permission-source`.

For a `capability-review`, `mediaType` is `application/vnd.dsse+json`, `digest` covers the exact DSSE envelope octets, and the review payload media type is carried inside `payloadType` as specified in Section 6.2. For a `static-report` or `permission-source` whose bytes were obtained, `digest` covers those exact bytes. No digest is fabricated for a source that was not read; the status-dependent permission-source rule in Section 3.4 applies.

A relied-upon assessment record MUST be current. Superseded history does not support a current decisive outcome; withdrawn evidence is retracted. External evidence is bound by digest and by the scope recorded in the run or review, not by an assumed lifecycle.

External static reports MAY supplement the inspection. If not independently reproduced, the run MUST disclose `external_reports_not_reexecuted`. Mere presence of a favourable report MUST NOT satisfy a claim.

### 6.2 Review document, authentication profile, and readback

A capability review payload is the exact octets of a UTF-8 JSON document. Its unsigned content is:

```json
{
  "reviewer": "urn:example:security-review",
  "reviewedAt": "2026-12-19T16:00:00Z",
  "bundleDigest": {"alg":"sha256","value":"<64 lowercase hex>"},
  "reviews": [
    {"capability":"network.egress","disposition":"approved","comment":"..."}
  ]
}
```

The review document is a closed object. `reviewer`, `reviewedAt`, `bundleDigest`, and `reviews` are REQUIRED. `reviews` MUST contain at least one entry; each entry is closed and requires `capability` and `disposition` (`approved` or `rejected`), with OPTIONAL `comment`. A capability MUST NOT appear more than once in one report. Unknown members are `invalid`. The `reviewer` string is only an asserted identity until authenticated.

**Offline authentication profile.** Version 1.0 accepts exactly one review authentication profile: an external DSSE envelope whose payload is the review document above. A `capability-review` evidence entry MUST use media type `application/vnd.dsse+json`, and its digest MUST cover the exact DSSE envelope octets. The DSSE envelope is:

```json
{
  "payloadType": "application/vnd.aibom.skill-review+json",
  "payload": "<base64 of the exact review-document octets>",
  "signatures": [
    {"keyid": "<64 lowercase hex>", "sig": "<base64 Ed25519 signature>"}
  ]
}
```

`payloadType` MUST be exactly `application/vnd.aibom.skill-review+json`. `payload` is standard base64 of the review-document octets; the signature is computed over the DSSE pre-authentication encoding `PAE(payloadType, payload) = "DSSEv1 " + LEN(payloadType) + " " + payloadType + " " + LEN(payload) + " " + payload`, where each `LEN` is the ASCII decimal octet length and the literal separators are single spaces. The signature algorithm is Ed25519 over those PAE octets. `keyid` is the lowercase hexadecimal SHA-256 of the raw 32-byte Ed25519 public key; it is a hint, not a trust root. `sig` is standard base64 of the 64-byte signature. At least one signature is REQUIRED.

The consumer MUST reject duplicate JSON member names, invalid base64, a mismatched `payloadType`, a cryptographically invalid signature, and any payload that is not a conforming review document. Verification MUST use the raw payload octets, not a re-serialization. The trust policy MUST map the authenticated public key to the reviewer URI and authorize that URI in `acceptedReviewers`; a `keyid` or `reviewer` string alone confers no authority. A signature by a key not authorized for the asserted reviewer is `untrusted` with `review_unauthorized`. No signature means `untrusted` with `review_unauthenticated`. A decision signature or a digest match does not authenticate a reviewer.

A review is bound to the assessed subject only when the authenticated payload's `bundleDigest` equals the assessed subject digest and the payload type and media type match. `reviewedAt` is a signed assertion by the reviewer; an offline signature does not prove the wall-clock time. A trust policy that needs trusted review time MUST require a separate trusted timestamp over the same DSSE digest and apply its own freshness policy; `notBefore` and the decision `issuedAt` comparisons otherwise use the signed `reviewedAt` value.

For `no-unreviewed-capability`, `result.value.reviews` is REQUIRED, possibly empty, and contains exactly one entry for every disposition in a valid, authenticated, authorized review report whose capability is in `R`. Each entry is closed and contains REQUIRED `capability`, digest-pinned `evidenceRef`, `reviewer`, `bundleDigest`, `disposition`, and `reviewedAt`. `evidenceRef` MUST repeat the complete DSSE evidence reference. `reviewer`, `bundleDigest`, `disposition`, and `reviewedAt` MUST equal the authenticated report entry. Entries are sorted by `capability`, `reviewer`, `evidenceRef.digest.value`, then `disposition` in UTF-8 byte order (`approved` before `rejected`). The array is verified decision readback, not an independent observation. A mismatch is `invalid`. An implementation MUST NOT describe an unresolved, unauthenticated, or unauthorized review as inspected.

`review_attests_process_not_runtime` MUST appear in the decision limitations when this predicate is used.

## 7. Unknown and uninspectable semantics

Envelope readability does not imply semantic support. A consumer MUST distinguish the outcome asserted inside a record from its own processing status. The following table is normative; Section 5.1 gives the ordered procedure.

| Condition | Consumer processing status and reason | May the producer assert a decisive outcome? |
|---|---|---|
| Unknown envelope major/minor, result type or exact version, contract, schema semantics, or critical extension | `unsupported` with `contract_unsupported`, `run_type_unsupported`, `schema_unresolved`, or `extension_unsupported` as applicable | No |
| Required run unavailable | `indeterminate` with `run_unresolved` | No |
| Required evidence, review, or policy bytes unavailable | `indeterminate` with `review_unresolved`, `evidence_unresolved`, or `policy_unavailable` | No |
| Malformed record, id/digest mismatch, schema or closed-payload violation, invalid signature encoding, review digest mismatch, or readback mismatch | `invalid` with the applicable reason | No |
| Unauthenticated or unauthorized record issuer, reviewer, policy, method, or registry | `untrusted` with `review_unauthenticated` or `review_unauthorized` for reviews | No |
| Subject binding does not satisfy the relying party | `unbound` with `subject_mismatch` | No |
| Required run or decision is expired, superseded, withdrawn, or outside trust-policy freshness | `stale` with `run_not_current`, `run_withdrawn`, `decision_expired`, `decision_superseded`, or `decision_withdrawn` | No current verdict |
| Current decisions in one conflict scope have opposite decisive outcomes | `conflict` with `decision_conflict` | No current verdict |
| Known `cannot_analyse` or `out_of_scope` run | `accepted` with asserted outcome `inconclusive` | Yes, `inconclusive` only |
| Known completed run with incomplete coverage, unreadable permissions, or other usable-but-undecidable observation | `accepted` with asserted outcome `inconclusive` | Yes, `inconclusive` only |

`unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` MUST NOT be written as `decision.outcome`. A consumer MUST NOT mint an `inconclusive` decision to represent one of those statuses, and MUST NOT map any of them to pass or fail. `inconclusive` is asserted only by a valid decision under a known contract. Unknown open tokens are preserved and ignored for outcome logic. Unknown members in the known closed payload, and unknown values in known closed enums, are `invalid`; they MUST NOT be coerced.

Uninspectable is not negative. `cannot_analyse`, `out_of_scope`, incomplete coverage, unreadable permissions, and other valid but undecidable observations produce `inconclusive` under the contract procedure. `contradicted` requires a completed observation and a positive violation.

## 8. Scope, lifecycle, conflict, and versioning

### 8.1 Scope keys

Scopes are computed RFC 8785 canonical JSON objects, not record members. Arrays are sorted by their canonical JSON bytes and duplicate entries are removed. An implementation MAY hash the canonical scope with SHA-256 as a compact comparison key. Locators, media types, `issuedAt`, record ids, coverage readbacks, timestamps, and lifecycle state are excluded. Contract-defined projections of `result.value`, such as permission-source digests and observed capability identifiers, are scope inputs; wholesale `result.value`, `decision.outcome`, record id, and lifecycle state are not.

**Run supersession scope.** A run is comparable for supersession only with another run having the same:

```text
{
  issuer,
  kind: "run",
  result: {type, typeVersion},
  contract: {id, version, digest, mediaType} or null,
  subjects: [{role, kind, type, digest}, ...],
  method: {id, version, digest},
  inputs: [{role, type, digest}, ...],
  permissionSources: [{kind, path-or-null, uri-or-null, digest-or-null}, ...],
  evidence: [{role, uri, digest, mediaType, recordId-or-null}, ...]
}
```

`subjects`, `inputs`, `permissionSources`, and `evidence` are sorted canonical arrays. Every `run.inputs` entry is included, so a rule pack, static report, or other method input creates a different scope. `permissionSources` is the contract-defined projection of `result.value.permissions.sources`; a `not_present` source contributes its `kind`, `path`, and `uri` with `digest: null`, and an unreadable source contributes its `digest` only when bytes were actually obtained. `evidence` contains every top-level evidence entry referenced by a flag, finding, capability entry, or other outcome-relevant run field, including `recordId` when present. Unreferenced evidence is excluded. A different rule pack, report, permission source, or relied-upon evidence item therefore creates a different observation scope, not a false conflict.

**Decision supersession scope.** A decision is comparable for supersession only with another decision having the same:

```text
{
  issuer,
  kind: "decision",
  contract: {id, version, digest, mediaType},
  claim: {predicate, parameters},
  policy: {id, version, digest, parameters},
  subjects: [{role, kind, type, digest}, ...],
  runScope: <the cited run's run-supersession scope>,
  reviews: [{role, uri, digest, mediaType}, ...]
}
```

`claim.parameters` and `policy.parameters` are the complete effective values, with absent parameters canonicalized as `{}`. `reviews` is the sorted set of every authenticated review evidence entry used in the reduction, including a report with no disposition for a capability in `R`; an unrelated or unauthenticated review is excluded. A different method, rule pack, permission source, policy parameter, claim parameter, or relied-upon review creates a different scope.

**Conflict scope.** In version 1.0 the conflict scope is identical to the decision-supersession scope, except that `issuer` is excluded when the trust policy designates multiple issuers as authoritative for the same scope. A conflict scope includes the method and input digests through `runScope`, so independent reruns with the same method and evidence can conflict while different methods or rule packs do not. A contract extension that adds observation-independent conflict members requires a contract major version.

### 8.2 Lifecycle and currentness

`lifecycle.state` is `active` or `withdrawn`; `expiresAt` and `supersedes` are OPTIONAL. A record is **current at evaluation time T** exactly when all core conditions hold:

1. its `issuedAt` is not in the future beyond the consumer's permitted clock skew;
2. `lifecycle.state` is `active`;
3. `expiresAt` is absent or `T` is earlier than `expiresAt`;
4. no structurally valid, authenticated record from the same issuer, of the same kind, and with the same applicable supersession scope lists the record's id in `supersedes`; and
5. the consumer's trust policy does not impose a shorter maximum age or another freshness requirement.

A lifecycle link counts only when the superseding record is structurally valid, its id is verified, its signature authenticates the same issuer, and its kind and applicable supersession scope are identical to the target's. A record cannot supersede a record from another issuer, another kind, or another scope. An invalid or unauthenticated record MUST NOT supersede anything. Supersession is permanent; expiry, withdrawal, or later supersession of the superseder does not revive the target.

To withdraw record R, the same issuer creates R' with `lifecycle.state: "withdrawn"`, `supersedes` containing R's id, and the same kind and supersession scope. R' is history and not a verdict. Its withdrawal retracts R for current and decisive use. A withdrawn run MUST NOT support a decisive outcome.

A decision offered as a current verdict MUST itself be current and its cited run MUST be current. A consumer returns `stale` with `run_not_current` for an expired or superseded run, and `run_withdrawn` for a withdrawn run; it MUST NOT mint an `inconclusive` decision for these conditions. A superseded decision is history; a withdrawn decision is a retraction. Neither is a current verdict, and latest `issuedAt` does not choose between records. Superseded or expired runs and evidence MAY be used only when this contract and the trust policy explicitly permit historical use, and never when withdrawal retracts the relied-upon assertion.

### 8.3 Conflict

Two current, authenticated decisions with the same conflict scope conflict when one is `satisfied` and the other `contradicted`. `inconclusive` asserts no opposite decisive result and neither creates nor suffers this conflict. Different issuers do not conflict at the record layer unless the trust policy explicitly designates shared authority for the scope.

Every decision in a conflict set is unusable as a current verdict. A consumer MUST report `conflict` with `decision_conflict` and abstain. Only a valid withdrawal or supersession that leaves no current opposite decisive decisions resolves it. Consumer trust policy decides whose assertions are accepted across issuers.

### 8.4 Versioning

* A breaking change to required fields, set derivation, score units, scope composition, or outcome semantics requires a new result-type major URI and contract major version.
* `typeVersion` is `MAJOR.MINOR`. Compatible minor versions MAY add OPTIONAL members or open tokens without changing existing outcomes.
* Contract version is independent and digest-bound. A semantic change that preserves every existing outcome and record's conformance requires a new minor version and a new digest. Any change that can alter an existing outcome, scope, or acceptance result requires a new major contract version and URI major. A version MUST NOT be reused for different bytes.
* Result schema has independent URI/version/digest and validates shape only.
* Policy version/digest is independent. Changed effective parameters change the policy digest and scope.
* Unknown compatible OPTIONAL members MAY be ignored; unknown required semantics, unknown critical extensions, and unknown closed enum values MUST NOT be treated as understood.

## 9. Reason and limitation vocabulary

Reason tokens are open lowercase snake-case strings. Documented tokens include:

| Area | Tokens |
|---|---|
| Bundle/run | `bundle_unavailable`, `bundle_digest_mismatch`, `bundle_malformed`, `unsupported_bundle_format`, `not_a_skill_bundle`, `non_regular_file`, `size_limit_exceeded`, `file_limit_exceeded`, `internal_error` |
| Permissions/coverage | `permission_source_unreadable`, `permission_source_unbound`, `permission_declaration_absent`, `entry_point_unresolved`, `coverage_incomplete`, `coverage_unknown` |
| Binding | `run_unresolved`, `run_not_current`, `run_withdrawn`, `run_type_unsupported`, `run_contract_mismatch`, `subject_mismatch`, `multiple_runs_unsupported` |
| Contract/policy | `contract_unsupported`, `schema_unresolved`, `policy_invalid`, `policy_unsupported`, `policy_unavailable`, `extension_unsupported` |
| Evidence/review | `evidence_unresolved`, `evidence_ambiguous`, `evidence_withdrawn`, `external_report_unresolved`, `review_unresolved`, `review_digest_mismatch`, `review_signature_invalid`, `review_duplicate_capability`, `review_unauthenticated`, `review_unauthorized`, `review_scope_mismatch`, `review_conflict`, `review_insufficient`, `required_review_missing`, `review_rejected` |
| Violation | `denied_permission_present` |
| Lifecycle | `decision_conflict`, `decision_expired`, `decision_superseded`, `decision_withdrawn` |

Documented limitations include `static_inspection_only`, `declarations_not_runtime_permissions`, `runtime_behavior_not_observed`, `review_attests_process_not_runtime`, `external_reports_not_reexecuted`, `binary_content_not_interpreted`, `entry_metadata_not_bound`, and `permission_declaration_absent`. Both lists are open.

## 10. Complete examples

These examples are structurally complete test vectors: record `id` values are computed as specified in Section 2.1. Timestamps, locators, and non-record digests other than the review envelope are illustrative placeholders and MUST be replaced and resealed by a producer. The decision cites the run and one external review report. The review is carried as the DSSE envelope in Section 10.3; the raw Ed25519 public key and the trust-policy mapping to `urn:example:security-review` are pinned there, so the approval is a verifiable test vector rather than an assertion. The canonical JSON contract artifact is not reproduced here, so its `d1d1…` digest remains an illustrative placeholder.

### 10.1 Run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:c41e5b4332af16e266213832bbc138f8901f02ec29c5292eb58f7befb8eb7f3f",
  "kind": "run",
  "issuer": "urn:example:skill-inspector",
  "issuedAt": "2026-12-20T10:05:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2027-03-20T10:05:00Z"
  },
  "subjects": [
    {
      "role": "assessed",
      "kind": "skill",
      "type": "urn:aibom:rep:skill-bundle",
      "digest": {
        "alg": "sha256",
        "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
      },
      "locator": "https://example.org/skills/release-notes/1.4.0",
      "mediaType": "application/x-tar"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:skills:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1"
    },
    "mediaType": "application/json"
  },
  "result": {
    "type": "urn:aibom:result:skills-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:skills-run:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c"
      }
    },
    "value": {
      "score": {
        "value": 1,
        "unit": "static_findings"
      },
      "bundle": {
        "digest": {
          "alg": "sha256",
          "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
        },
        "digestStatus": "verified",
        "format": "tar",
        "files": 4,
        "bytes": 18342,
        "entries": 4
      },
      "permissions": {
        "state": "declared",
        "declared": [
          "filesystem.read",
          "network.egress"
        ],
        "sources": [
          {
            "kind": "bundle_manifest",
            "status": "parsed",
            "path": "skill.json",
            "digest": {
              "alg": "sha256",
              "value": "5151515151515151515151515151515151515151515151515151515151515151"
            },
            "mediaType": "application/json",
            "declarationPath": "/permissions",
            "digestStatus": "verified"
          }
        ]
      },
      "scripts": [
        {
          "path": "scripts/fetch_notes.py",
          "digest": {
            "alg": "sha256",
            "value": "5252525252525252525252525252525252525252525252525252525252525252"
          },
          "language": "python",
          "entryPoint": true,
          "capabilities": [
            "network.egress"
          ],
          "inspected": true,
          "reason": null
        }
      ],
      "entryPoints": [
        {
          "path": "scripts/fetch_notes.py",
          "digest": {
            "alg": "sha256",
            "value": "5252525252525252525252525252525252525252525252525252525252525252"
          },
          "kind": "script",
          "command": "python scripts/fetch_notes.py",
          "capabilities": [
            "network.egress"
          ],
          "inspected": true,
          "reason": null
        }
      ],
      "flags": [
        {
          "code": "network_client",
          "capability": "network.egress",
          "path": "scripts/fetch_notes.py",
          "message": "The entry point constructs an HTTPS client."
        }
      ],
      "findings": [
        {
          "ruleId": "SK-NET-001",
          "severity": "medium",
          "message": "The entry point opens HTTPS connections.",
          "capability": "network.egress",
          "path": "scripts/fetch_notes.py",
          "line": 18,
          "column": 9,
          "fingerprint": "fetch-notes-https-client"
        }
      ],
      "capabilities": [
        {
          "id": "filesystem.read",
          "basis": "permission",
          "evidencePaths": [
            "skill.json"
          ]
        },
        {
          "id": "network.egress",
          "basis": "script",
          "evidencePaths": [
            "scripts/fetch_notes.py"
          ]
        }
      ],
      "coverage": {
        "files": {
          "examined": 4,
          "total": 4,
          "unit": "files"
        },
        "bytes": {
          "examined": 18342,
          "total": 18342,
          "unit": "bytes"
        },
        "entryPoints": {
          "examined": 1,
          "total": 1,
          "unit": "entry_points"
        },
        "permissionSources": {
          "examined": 1,
          "total": 1,
          "unit": "permission_sources"
        },
        "complete": true,
        "omissions": []
      },
      "limitations": [
        "declarations_not_runtime_permissions",
        "runtime_behavior_not_observed",
        "static_inspection_only"
      ]
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:example:tool:skill-static",
      "version": "0.4.2",
      "digest": {
        "alg": "sha256",
        "value": "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"
      },
      "uri": "https://example.org/tools/skill-static/0.4.2",
      "mediaType": "application/octet-stream"
    },
    "inputs": [
      {
        "role": "bundle",
        "type": "urn:aibom:rep:skill-bundle",
        "uri": "https://example.org/skills/release-notes/1.4.0",
        "digest": {
          "alg": "sha256",
          "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
        },
        "mediaType": "application/x-tar"
      }
    ],
    "startedAt": "2026-12-20T10:04:51Z",
    "endedAt": "2026-12-20T10:04:59Z",
    "coverage": {
      "examined": 4,
      "total": 4,
      "unit": "files"
    }
  }
}
```

### 10.2 Decision

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:8db456c7f5f8a994843c11ec17ba7bcc4679b3eb68eb51612fe1cf25fa7bf338",
  "kind": "decision",
  "issuer": "urn:example:skill-inspector",
  "issuedAt": "2026-12-20T10:06:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2027-03-20T10:06:00Z"
  },
  "subjects": [
    {
      "role": "assessed",
      "kind": "skill",
      "type": "urn:aibom:rep:skill-bundle",
      "digest": {
        "alg": "sha256",
        "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
      },
      "locator": "https://example.org/skills/release-notes/1.4.0",
      "mediaType": "application/x-tar"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:skills:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1"
    },
    "mediaType": "application/json"
  },
  "result": {
    "type": "urn:aibom:result:skills-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:skills-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d"
      }
    },
    "value": {
      "score": {
        "value": 0,
        "unit": "unreviewed_capabilities"
      },
      "bundleDigest": {
        "alg": "sha256",
        "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
      },
      "reviewedCapabilities": [
        "network.egress"
      ],
      "unreviewedCapabilities": [],
      "reviews": [
        {
          "capability": "network.egress",
          "evidenceRef": {
            "role": "capability-review",
            "uri": "https://example.org/reviews/release-notes-1.4.0.dsse",
            "digest": {
              "alg": "sha256",
              "value": "8009c69a730020dff8354097117eebd00c4494656e0b99b1d1c54d7775150064"
            },
            "mediaType": "application/vnd.dsse+json"
          },
          "reviewer": "urn:example:security-review",
          "bundleDigest": {
            "alg": "sha256",
            "value": "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
          },
          "disposition": "approved",
          "reviewedAt": "2026-12-19T16:00:00Z"
        }
      ],
      "limitations": [
        "declarations_not_runtime_permissions",
        "review_attests_process_not_runtime",
        "static_inspection_only"
      ]
    }
  },
  "claim": {
    "id": "release-notes-capabilities",
    "predicate": "urn:aibom:skills:predicate:no-unreviewed-capability:1",
    "parameters": {
      "capabilities": [
        "network.egress"
      ]
    }
  },
  "observations": [
    {
      "id": "sha256:c41e5b4332af16e266213832bbc138f8901f02ec29c5292eb58f7befb8eb7f3f",
      "uri": "https://example.org/records/skills/run-1",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:example:policy:skills:1",
    "uri": "https://example.org/policies/skills/1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c"
    },
    "parameters": {
      "allowed": [
        "filesystem.read"
      ],
      "denied": [
        "shell.exec"
      ],
      "requiredReview": {
        "capabilities": [
          "network.egress"
        ],
        "allNotAllowed": true,
        "minimumApprovals": 1,
        "acceptedReviewers": [
          "urn:example:security-review"
        ],
        "notBefore": "2026-01-01T00:00:00Z"
      },
      "minimumCoverage": "complete",
      "requireDeclaredPermissions": true
    }
  },
  "decision": {
    "outcome": "satisfied",
    "coverage": {
      "examined": 4,
      "total": 4,
      "unit": "files"
    }
  },
  "evidence": [
    {
      "role": "capability-review",
      "uri": "https://example.org/reviews/release-notes-1.4.0.dsse",
      "digest": {
        "alg": "sha256",
        "value": "8009c69a730020dff8354097117eebd00c4494656e0b99b1d1c54d7775150064"
      },
      "mediaType": "application/vnd.dsse+json"
    }
  ]
}
```

The review report is the payload of the DSSE envelope at `evidence[0]`. The exact payload octets are:

```json
{"bundleDigest":{"alg":"sha256","value":"b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"},"reviewedAt":"2026-12-19T16:00:00Z","reviewer":"urn:example:security-review","reviews":[{"capability":"network.egress","comment":"HTTPS fetch is limited to the documented release-notes endpoint.","disposition":"approved"}]}
```

### 10.3 Review DSSE envelope and trust vector

The exact octets of `evidence[0]` are:

```json
{"payload":"eyJidW5kbGVEaWdlc3QiOnsiYWxnIjoic2hhMjU2IiwidmFsdWUiOiJiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwYjBiMGIwIn0sInJldmlld2VkQXQiOiIyMDI2LTEyLTE5VDE2OjAwOjAwWiIsInJldmlld2VyIjoidXJuOmV4YW1wbGU6c2VjdXJpdHktcmV2aWV3IiwicmV2aWV3cyI6W3siY2FwYWJpbGl0eSI6Im5ldHdvcmsuZWdyZXNzIiwiY29tbWVudCI6IkhUVFBTIGZldGNoIGlzIGxpbWl0ZWQgdG8gdGhlIGRvY3VtZW50ZWQgcmVsZWFzZS1ub3RlcyBlbmRwb2ludC4iLCJkaXNwb3NpdGlvbiI6ImFwcHJvdmVkIn1dfQ==","payloadType":"application/vnd.aibom.skill-review+json","signatures":[{"keyid":"be9697b5c7bbea32367169ff6a88b513b491a58629b826cc10fb81679945f067","sig":"uKsYlMcKdm6Ky1TeCXjp3jFy+bQ1NZQC1KAdtWJ+q9ReGy6BBbxuOwjiMe8JGASpx4lgkLnz46oaCMTl9smVBw=="}]}
```

Its SHA-256 is `8009c69a730020dff8354097117eebd00c4494656e0b99b1d1c54d7775150064`. The `keyid` is SHA-256 of the raw Ed25519 public key:

```text
4ca6e99602f11c3d85948e7cc43ec7d3b9400f126b507df07b03989d0cef20ef
```

A trust policy for this vector maps that public key to `urn:example:security-review` and authorizes it for the accepted reviewer. The signature verifies over the DSSE PAE of the exact payload octets shown above; it MUST NOT be re-canonicalized before verification.

Here `C = {filesystem.read, network.egress}`. `filesystem.read` is allowed and not named for review. `network.egress` is both named and outside `allowed`, so it requires one approval. The authenticated review supplies it, giving `U = {}` and score `0 unreviewed_capabilities`. This says nothing about whether the script actually honours the reviewed endpoint restriction at runtime.

## Appendix A. Non-normative implementation candidates

Possible components include a bundle inventory/hasher, Python `ast` or tree-sitter extraction, a shell parser, Semgrep- or YARA-style static rules, and a review-report verifier. An LLM-assisted reviewer could propose flags or capabilities for human confirmation, but its output would remain a method-bound observation, not a verdict. These candidates are non-normative: none defines this contract's permissions, capability set, review requirements, or outcomes, and none is required or endorsed.
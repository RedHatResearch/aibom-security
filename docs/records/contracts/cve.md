# CVE and vulnerability assessment contract

**Envelope specification:** [AI-BOM Assessment Record v1](../assessment-record-v1.md)

This document is the normative vulnerability assessment contract for that envelope; the envelope owns generic record structure, resolution, trust, and lifecycle mechanics.

**Status:** draft for review. The `urn:aibom:` identifiers and media types are proposed, unregistered names. This document is an assessment contract under the AI-BOM Assessment Record core specification; it is not a standard and does not imply endorsement by a standards body.

## 1. Scope and conformance

### 1.1 Purpose

This contract governs vulnerability assessments of software-bearing subjects: packages, container or infrastructure artifacts, and model distributions that contain software components. It defines two result types:

1. a **run**, which records what a vulnerability scanner observed, using which scanner and vulnerability-database snapshot, over which subject and coverage; and
2. a **decision**, which applies a pinned policy to one such observation and records whether a vulnerability-related claim is `satisfied`, `contradicted`, or `inconclusive`.

A scan observation is not a safety verdict. A decision is not proof that no vulnerability exists. Both are limited by the scanner, its database snapshot, its inventory, its coverage, and the evidence actually available.

Candidate tools such as Grype, Trivy, or OSV-Scanner are **non-normative examples only**. This contract neither requires nor prefers a scanner, vulnerability database, reachability analyzer, or VEX implementation. The deployment selects those tools and accepts their methods under its trust policy.

### 1.2 Normative conventions

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in BCP 14 [RFC2119] [RFC8174] when, and only when, they appear in all capitals.

This contract uses the core forms `Version`, `Digest`, `RecordId`, `Token`, `Decimal`, `uint`, `DateTime`, `EvidenceRef`, `ResourceRef`, `RecordRef`, `Method`, and `Coverage`. In particular:

- `Digest` is `{"alg": "sha256", "value": "<64 lowercase hex>"}` in version 1;
- `RecordId` is `sha256:<64 lowercase hex>` and is computed over the RFC 8785 canonical record with only the top-level `id` removed;
- fractional values and thresholds use `Decimal` strings, never binary JSON floats;
- coverage counts use non-negative JSON integers;
- a locator helps find bytes but never substitutes for a required digest.

### 1.3 Separation of observation, supplier assertion, and judgment

The following are deliberately different:

- a **scanner finding**, which says that a scanner matched an advisory or vulnerability record to a component;
- **execution or reachability evidence**, which says that a declared method produced evidence about whether vulnerable code is reachable;
- a **supplier VEX statement**, which records the supplier's assertion such as `not_affected`, `affected`, `fixed`, or `under_investigation`; and
- a **policy outcome**, which is the decision issuer's judgment under a pinned claim and policy.

A supplier VEX statement MUST NOT be written as a reachability result, a scanner observation, or a fix observation. A scanner's bare `reachable: true` property is not execution evidence unless the run identifies the reachability method and digest-bound evidence required by Section 4.5. A supplier `fixed` status does not establish that the scanned artifact contains a fix.

Version 1 decisions MUST ignore supplier VEX statements when computing the outcome. They MAY carry those statements for audit and display. A policy that wishes to rely on VEX requires a later contract version or a separately identified contract with explicit trust and conflict rules.

## 2. Identifiers, versions, and payload resolution

### 2.1 Envelope and contract

| Item | Value |
|---|---|
| Envelope identifier | `urn:aibom:assessment-record:1` |
| Envelope version | `"1.0"` |
| Record media type | `application/vnd.aibom.assessment-record+json` |
| Contract identifier | `urn:aibom:contract:cve:1` |
| Contract version | `"1.0"` |
| Canonical contract artifact | Generated `application/json` document; this Markdown rendering is informative |
| Contract media type | `application/json` |
| Run result type | `urn:aibom:result:cve-run:1` |
| Run result-type version | `"1.0"` |
| Decision result type | `urn:aibom:result:cve-decision:1` |
| Decision result-type version | `"1.0"` |
| Decision procedure | `urn:aibom:procedure:cve-policy:1` |

The run result type is registered for `kind: "run"` only. The decision result type is registered for `kind: "decision"` only. A type registered for one kind MUST NOT appear on the other kind.

The `(id, version)` pair `urn:aibom:contract:cve:1` / `"1.0"` names exactly one canonical byte stream: the generated JSON contract artifact. This Markdown document is an informative rendering and is not a second contract artifact for that pair. A registry entry, record reference, or trust-policy pin for this contract MUST use the canonical JSON artifact's digest. A digest computed over Markdown bytes is not a digest of this contract.

Every record governed by this contract, including a run, MUST carry a `contract` member with:

- `id` equal to `urn:aibom:contract:cve:1`;
- `version` equal to `"1.0"`;
- `digest` equal to the SHA-256 digest of the exact octets of the canonical JSON contract artifact; and
- `mediaType` equal to `application/json`.

A conforming implementation MUST treat the JSON artifact as authoritative wherever this Markdown differs. A different JSON digest under the same `(id, version)` is a different artifact and MUST NOT be substituted; because an `(id, version)` pair has one canonical artifact, such a fork is `invalid` for records that pin the other digest. A consumer that possesses only this Markdown and no trusted canonical JSON artifact MUST treat the contract as unavailable and return `unsupported`, not infer a digest from the Markdown bytes.

Requiring the contract on runs is a deliberate profile rule stricter than the core's optional run contract. It prevents a scan payload from being interpreted under guessed semantics.

### 2.2 Result type, schema, and contract are distinct

`result.type` identifies payload meaning, not a JSON Schema `$id`. `result.typeVersion` is the exact semantic version. `result.schema`, when present, is a separate `{uri, version, digest}` reference to a JSON Schema draft 2020-12 document whose `$id` equals `schema.uri` and whose exact bytes match `schema.digest`.

This contract explicitly permits **schema-less operation**: `result.schema` is OPTIONAL for both result types and no schema digest is mandated. When it is absent, a consumer that possesses this contract MUST use Sections 4 and 5 as the complete payload semantics. A schema supplied later MUST NOT relax, contradict, or add outcome-determining requirements to this contract; such a change requires a contract version change. A consumer that does not possess an acceptable schema or this contract returns `unsupported`, not a negative assessment.

When `result.schema` is present, it MUST be a JSON Schema draft 2020-12 document whose `$id` and exact bytes match the reference, and the consumer's trust policy MUST authorize its `{uri, version, digest}` tuple. An unavailable or unauthorized schema is `unsupported`; a schema-invalid payload is `invalid`. The schema never replaces the contract's binding, evidence, or outcome rules.

For version 1, both result payloads are closed: an unknown member in either `result.value` is `invalid`. There are no contract-defined payload extension points; new payload members that affect meaning require a new result-type or contract major version. Envelope extensions remain governed by the core `critical`/`value` rules. Run and decision reason vocabularies are both open: an unknown reason is carried as written and ignored for outcome logic, as specified in Sections 4.8 and 5.8.

## 3. Subject, input, and evidence binding

### 3.1 Tested subject

Every run and decision MUST have at least one subject with `role: "tested"`. A decision MUST reproduce the run's complete `subjects` array exactly, including roles, representation types, and digests. A locator-only match is not a binding.

Version 1 permits these representation types:

| `type` | Digest meaning |
|---|---|
| `urn:aibom:rep:cve:raw-bytes:1` | SHA-256 of the exact package archive, file, or other artifact bytes. |
| `rep:manifest` | The single normative `rep:manifest` construction defined by the core specification's normative representation registry ([AI-BOM Assessment Record v1](../assessment-record-v1.md), Section 4.2). This contract does not define a CVE-specific variant. |
| `urn:aibom:rep:cve:oci-image-manifest:1` | SHA-256 of the exact OCI image manifest bytes. |
| `urn:aibom:rep:cve:oci-image-index:1` | SHA-256 of the exact OCI image index bytes. |
| `urn:aibom:rep:cve:sbom:1` | SHA-256 of the exact SPDX or CycloneDX document bytes used as the assessed inventory. |
| `urn:aibom:rep:cve:scanner-db-snapshot:1` | SHA-256 of the exact scanner vulnerability-database snapshot artifact or scanner-defined snapshot manifest. Used on the `scanner_db` input, not as a subject type. |

The `urn:aibom:rep:cve:*` identifiers are contract-namespaced representation types, not `rep:` tokens. They are defined here and MUST NOT be treated as core-registered representations. A `rep:manifest` digest MUST be computed and compared only under the core construction referenced above. A `rep:manifest` value from another contract is comparable only when that contract references the same core construction; a contract-local or deployment-local manifest definition is a different representation and MUST NOT be compared as though it were `rep:manifest`.

A package URL, repository name, image tag, version string, or `locator` identifies where to find a copy; none binds the assessed bytes. When the subject is a single package, its locator SHOULD be the package URL and its digest SHOULD be the package artifact digest. When the subject is an image, filesystem, SBOM, or model distribution, findings MUST be tied back to that subject through the affected-component rules in Section 3.4.

A consumer MUST return `unbound` when the digest or representation type it needs is absent or differs. It MUST NOT compare digests across representation types as though they were interchangeable.

### 3.2 Run method and scanner identity

`run.method` identifies the scanner implementation that the run issuer asserts was executed:

- `run.method.id` is the scanner method URI;
- `run.method.version` is its exact version;
- `run.method.digest` is the digest of the scanner implementation artifact or a scanner-defined implementation manifest.

`run.method` is REQUIRED for every run status, including `cannot_analyse` and `out_of_scope`, and MUST satisfy the core `Method` shape with nonempty `id`, `version`, and `digest`. `result.value.scanner.id` and `result.value.scanner.version` MUST equal `run.method.id` and `run.method.version` on every run. The scanner implementation digest is the one in `run.method.digest`. A method id or version string alone does not prove which code ran.

An attempt for which the scanner id, version, or implementation digest cannot be established has no conformant run shape under this contract. It MUST NOT be represented with placeholder or invented method values and MUST NOT be cited as a run by a decision. Such a failed attempt MAY be retained in deployment logs or as non-conformant diagnostic material outside this contract.

### 3.3 Scanner database snapshot

A completed run MUST identify the vulnerability data actually used:

```text
Database = {
  "id":          URI,       // database family or feed identifier
  "snapshot":    string,    // exact publisher snapshot/version label
  "digest":      Digest,    // exact database artifact or snapshot-manifest digest
  "createdAt":   DateTime,  // OPTIONAL, publisher's stated creation time
  "retrievedAt": DateTime,  // REQUIRED
  "sources":     [URI, ...] // OPTIONAL advisory/feed sources
}
```

`run.inputs` MUST contain a `ResourceRef` with role `scanner_db` whose digest equals `database.digest`. Its `uri`, when present, is only a locator. For a database that is not distributed as one artifact, the digest MUST cover a scanner-defined snapshot manifest that enumerates the exact advisory records or response bytes used. A mutable URL, a date alone, or `"latest"` is not a snapshot binding.

A run without a verifiable database snapshot MUST use `run.status: "cannot_analyse"` with reason `scanner_db_unavailable` or `scanner_db_unbound`; it MUST NOT be presented as a completed clean scan.

### 3.4 Inventory and affected-component binding

For a composite subject, `run.inputs` SHOULD contain a `ResourceRef` with role `inventory` whose digest identifies the SBOM, package inventory, or file manifest from which `coverage.total` was derived. A decisive `satisfied` outcome for a composite subject REQUIRES such an inventory input. A direct single-package scan MAY use the subject itself as the inventory.

Every finding MUST carry at least one `affected` entry with:

- `locator`: the component's package URL or another locator within the target;
- `version`: the affected installed or packaged version; and
- `digest`: OPTIONAL component digest, REQUIRED when the component is itself a separately addressable artifact and the policy relies on a positive finding.

A finding used to support `contradicted` or to block `satisfied` MUST be bound to the tested subject. Binding means either:

1. the affected component digest and locator match a tested subject; or
2. the affected locator, version, and optional digest match an entry in the digest-bound inventory input.

Binding is evaluated for every unexcepted expanded finding before severity classification, regardless of its severity. An unbound match is not proof about the tested subject. It produces a `finding_unbound` entry in `indeterminateFindings`, prevents `satisfied`, is excluded from `policyRelevantFindings`, and cannot increment the violation count or support `contradicted`. An unbound finding below the severity threshold is not ignored: it still prevents `satisfied`. A different, bound finding can independently support `contradicted` under the positive-finding asymmetry in Section 5.6.

### 3.5 Evidence references and external reports

Evidence that is not an assessment record MUST be referenced as an `EvidenceRef` with exact-byte `digest`, `uri`, and `mediaType`. Evidence whose media type is the assessment-record media type MUST additionally follow the core `recordId` rule.

The following evidence roles are used:

| Role | Meaning |
|---|---|
| `scanner_db` | The exact vulnerability database snapshot or snapshot manifest. |
| `inventory` | The SBOM, package inventory, or manifest used for coverage and component binding. |
| `reachability_evidence` | A call graph, runtime trace, static-analysis result, or other artifact produced by the declared reachability method. |
| `supplier_vex` | The exact supplier VEX document. |
| `advisory` | An exact advisory document relied upon for severity, fix, or applicability information. |
| `external_report` | A SARIF, CycloneDX, scanner-native, or other external report. |
| `policy_exception` | Evidence supporting an `ignoredIds` or `allowedIds` entry. |
| `scanner_config` | The exact scanner configuration, when `configurationDigest` is used. |

An `external_report` reference means only: **these exact report bytes were available, their digest matched, and the run or decision used them as stated**. It does not mean that the report is truthful, complete, current, independently produced, or that the referenced scan was executed by the record issuer. A URI without a digest does not establish even byte identity.

Version 1 does not permit a decisive decision to rest solely on an external report. The decision MUST cite a conformant run. A report MAY be an input to that run, but the run's scanner, method, database snapshot, coverage, and finding-binding requirements still apply. If those cannot be established, the run MUST be `cannot_analyse` and the decision `inconclusive`.

### 3.6 Supplier VEX carriage

A run MAY carry `result.value.supplierStatements`, an array of:

```text
SupplierStatement = {
  "vulnerabilityId": string,
  "component":       string,
  "status":          "not_affected" | "affected" | "fixed" | "under_investigation",
  "justification":   Token,          // REQUIRED for not_affected
  "issuer":          URI,
  "statement":       EvidenceRef     // exact VEX bytes
}
```

The referenced statement MUST also appear in the run's top-level `evidence` with role `supplier_vex`, or be resolvable by digest in the consumer's artifact store. The `statement` reference identifies the bytes; it does not authenticate the supplier unless the outer evidence is separately authenticated and authorized.

Supplier statements MUST NOT alter `findings`, `severity`, `fix`, `reachability`, or coverage. In particular:

- `not_affected` is not `not_reachable`;
- `fixed` is not a `fix.state` observation;
- `affected` is not reachability evidence; and
- `under_investigation` is an explicit unknown, not a negative finding.

## 4. Run result: the vulnerability-scan observation

### 4.1 Run envelope requirements

A conformant run has `kind: "run"`, `result.type: "urn:aibom:result:cve-run:1"`, `result.typeVersion: "1.0"`, the contract reference from Section 2.1, and the following content.

| Location | Requirement |
|---|---|
| `subjects` | REQUIRED; at least one `tested` subject under Section 3.1. |
| `run.status` | REQUIRED: `completed`, `cannot_analyse`, or `out_of_scope`. |
| `run.method` | REQUIRED for every status; scanner identity and implementation digest under Section 3.2. |
| `run.inputs` | REQUIRED for a completed run; MUST include `scanner_db`, and MUST include `inventory` when Section 3.4 requires it. |
| `run.coverage` | REQUIRED for a completed run; OPTIONAL otherwise. It is the authoritative coverage. |
| `run.reasons` | REQUIRED for `cannot_analyse` and `out_of_scope`; OPTIONAL for `completed`. |
| `result.value.scanner` | REQUIRED for every status; scanner id and version equal to `run.method`, optional configuration digest, and database identity when available. |
| `result.value.findings` | REQUIRED; an array, possibly empty for `completed`, and empty for `cannot_analyse` and `out_of_scope`. |
| `result.value.score` | REQUIRED; raw finding count or null, under Section 4.7. |
| `result.value.exclusions` | OPTIONAL; component-level coverage exclusions under Section 4.6. |
| `result.value.supplierStatements` | OPTIONAL; supplier assertions under Section 3.6 only. |
| `evidence` | OPTIONAL; required when findings or supplier statements reference evidence that is not otherwise resolvable. |

`completed` means the scanner finished and produced the typed observation. It can still have partial coverage, unknown reachability, unknown severity, or findings. `cannot_analyse` means no usable observation was produced, for example because the target, inventory, or database was unavailable. `out_of_scope` means the subject is outside this contract's domain, for example because it contains no identifiable software component. The latter two statuses MUST carry reasons and MUST NOT be converted into a clean scan.

A conformant `cannot_analyse` or `out_of_scope` run has the same required method and scanner identity as a completed run, `findings: []`, `score.value: null`, and at least one reason. Its `run.inputs` and `run.coverage` MAY be present when known. In particular, a database-snapshot failure can be conformant when the scanner identity is known but the snapshot is unavailable or unbound, using `scanner_db_unavailable` or `scanner_db_unbound`. A failure that prevents establishment of the scanner identity itself has no conformant run shape, as stated in Section 3.2.

### 4.2 Scanner object

```text
Scanner = {
  "id":                  URI,
  "version":             string,
  "configurationDigest": Digest,   // OPTIONAL
  "database":            Database  // REQUIRED for completed; OPTIONAL otherwise
}
```

When `configurationDigest` is present, `run.inputs` SHOULD include a matching `scanner_config` resource. Scanner configuration that changes matching, severity selection, reachability, or exclusions SHOULD be pinned. An unrecorded configuration reduces reproducibility but does not by itself prove that a finding is wrong.

### 4.3 Findings

Each member of `findings` has this shape:

```text
Finding = {
  "id":              string,          // CVE, GHSA, OSV, vendor advisory, or other stable id
  "severity":        "unknown" | "none" | "low" | "medium" | "high" | "critical",
  "scannerSeverity": string,          // OPTIONAL, scanner's verbatim label
  "cvss":            [Cvss, ...],     // OPTIONAL; absent or empty means not reported
  "fix":             Fix,
  "source":          string,           // advisory source the scanner read
  "affected":        [Affected, ...],  // at least one
  "reachability":    Reachability,     // OPTIONAL; absent means unknown
  "references":      [EvidenceRef, ...] // OPTIONAL
}

Cvss = {
  "version": "2.0" | "3.0" | "3.1" | "4.0",
  "vector":  string,                  // OPTIONAL
  "score":   Decimal,                 // REQUIRED, 0.0 through 10.0
  "source":  string                   // OPTIONAL
}

Fix = {
  "state":    "fixed" | "not_fixed" | "wont_fix" | "unknown" | "not_applicable",
  "versions": [string, ...],
  "advisory": URI                     // OPTIONAL
}
```

Semantics and constraints:

- `id` is matched case-sensitively and exactly. Aliases are not implicitly equivalent for `allowedIds` or `ignoredIds`.
- `severity` is the producer's normalized severity. `scannerSeverity` preserves the native label when it differs. `unknown` means the scanner could not assign a severity; it is not `none` or zero.
- A CVSS `score` is a decimal from 0.0 through 10.0. An empty or absent `cvss` array means no score was reported; it does not mean 0.0. Scores MUST NOT be summed or averaged to produce a policy score.
- `fix.state: "fixed"` means the scanner reports that a remediation exists. It does **not** mean the tested artifact is patched. `versions` MAY be empty when the scanner only reports fix availability. `not_fixed`, `wont_fix`, and `unknown` are distinct. `not_applicable` means remediation is not meaningful for the finding.
- `source` names the advisory feed or vendor source, such as NVD, OSV, or a distribution security tracker. A source name is not a digest-bound advisory; use `references` when the exact advisory bytes matter.
- Multiple findings MAY share an `id` when they concern different affected components or sources. Duplicate entries for the same vulnerability and affected component MUST be flattened and deduplicated by the decision procedure in Section 5.6; a multi-component finding MUST NOT be collapsed to one CVE.

#### 4.3.1 Canonical flattening, deduplication, and ordering

The decision procedure operates on **expanded findings**, not on the raw `findings` array order. Expansion, deduplication, and ordering are normative and MUST be performed exactly as follows.

1. **Flatten.** For each raw finding in array order, and for each of its `affected` entries in array order, create one expanded finding containing the raw finding's members with `affected` replaced by the singleton array `[entry]`. A raw finding with `n` affected entries therefore produces `n` expanded findings. An empty `affected` array is `invalid`.
2. **Key.** The deduplication key is the RFC 8785 canonical JSON array
   ```text
   [id, affected[0].locator, affected[0].version,
    affected[0].digest or null, source]
   ```
   where `digest` is the complete `{alg, value}` object. An absent optional digest is encoded as `null`; an absent digest and a present digest are different keys. The component digest is part of the key so that distinct artifacts sharing a locator and version are never merged.
3. **Group and compare.** Group expanded findings by exact key bytes. Within a group, compute the RFC 8785 canonical JSON of this comparison projection:
   ```text
   {
     "severity": severity,
     "cvss": cvss or null,
     "fix": fix,
     "reachability": {
       "state": state,
       "reason": reason or null,
       "method": method or null,
       "evidence": evidence or null
     } or null
   }
   ```
   An absent optional member is encoded as `null`; `fix` is required. `scannerSeverity`, `reachability.scannerReported`, `references`, and other non-outcome members do not distinguish variants. Distinct projections are conflicting variants; identical projections are true duplicates.
4. **Deduplicate or preserve.** If a group has one distinct projection, retain one expanded finding for it. If it has more than one, retain one expanded finding for **each** distinct projection and record a conflict marker whose `id`, `affected`, `version`, `digest`, and `source` reproduce the complete key. Conflicting variants MUST NOT be silently merged, and a conflict MUST NOT suppress a variant that would otherwise be a violation. When several expanded findings share both key and projection, retain the one whose complete expanded-finding canonical JSON is octet-wise lexicographically smallest. Exact duplicates within a variant collapse to one.
5. **Order.** Sort retained expanded findings by their key bytes, then by the canonical bytes of the comparison projection. Process them in that order. Sort `indeterminateFindings` and `exceptedFindings` by the RFC 8785 canonical bytes of each complete entry, octet-wise lexicographically. Repeated identical entries are retained and remain adjacent; array order is normative, and a different order is `invalid`.

`evaluatedFindings` counts the retained expanded findings after this procedure, including findings later excepted and findings that become indeterminate. The run's raw `score.value` remains the number of raw `findings` entries and is not the expanded count.

### 4.4 Effective severity

For policy comparisons, severity ranks are `none = 0`, `low = 1`, `medium = 2`, `high = 3`, and `critical = 4`. `unknown` has no rank.

The effective severity of a finding is the **highest** of its normalized scanner severity and any severity derivable from its CVSS entries:

- CVSS v3.0, v3.1, and v4.0: 0.0 is `none`; 0.1–3.9 is `low`; 4.0–6.9 is `medium`; 7.0–8.9 is `high`; 9.0–10.0 is `critical`.
- CVSS v2.0: 0.0–3.9 is `low`; 4.0–6.9 is `medium`; 7.0–10.0 is `high`. A v2 score does not by itself establish `critical`.
- A CVSS entry with an unrecognized version or malformed score is not used for derivation.

Taking the highest value prevents a scanner label from silently lowering a higher CVSS-derived severity. If neither the scanner nor a usable CVSS entry supplies a severity, effective severity is `unknown`. The raw values remain in the finding so a consumer can reproduce the derivation.

### 4.5 Reachability

`reachability`, when present, has this shape:

```text
Reachability = {
  "state":           "reachable" | "not_reachable" | "unknown" | "not_applicable",
  "scannerReported": boolean,         // OPTIONAL raw scanner flag; no policy weight
  "reason":          Token,           // REQUIRED for not_applicable
  "method":          Method,          // REQUIRED except for unknown
  "evidence":        [EvidenceRef, ...] // REQUIRED except for unknown
}
```

- `reachable` means the declared method found a path under which the vulnerable component or code can execute or be invoked.
- `not_reachable` means the declared method completed and found no such path within its stated scope.
- `unknown` means reachability was not evaluated, the method failed, or the available information is insufficient. An absent `reachability` member also means `unknown`.
- `not_applicable` means the method determined that the reachability concept does not apply to this component. It requires a reason and the same method and evidence binding as a decisive state.

For `reachable`, `not_reachable`, and `not_applicable`, `method` MUST identify the analysis implementation and version by digest, and every `evidence` reference MUST resolve and verify. Evidence MUST also be present in the run's top-level `evidence` or be resolvable in the consumer's artifact store. A missing method or evidence reference makes the effective state `unknown` with reason `reachability_evidence_missing`; it does not make the finding unreachable.

`scannerReported` is retained only as scanner-native information. A bare scanner boolean, an SBOM property, or a supplier VEX justification MUST NOT be promoted to `reachable` or `not_reachable` without the required method and evidence.

### 4.6 Coverage and exclusions

`run.coverage` is `{examined, total, unit}` under the core rules. `total` MAY be null only when the population size is genuinely unknown. If non-null, `examined <= total`.

Version 1 defines these units:

| Unit | Population meaning |
|---|---|
| `components` | Installed or packaged software-component instances in the target inventory. |
| `packages` | Distinct package coordinates, deduplicated by package URL without version qualifiers where applicable. |
| `files` | Regular files in the target representation. |
| `bytes` | Bytes of the target representation. |
| `artifacts` | Discrete artifacts enumerated by a digest-bound inventory. |

The policy names the required unit. A decision MUST NOT compare coverage across different units.

`total` is the number of in-scope units after documented `not_applicable` exclusions. Units that were selected but not scanned, were unreadable, or were unsupported remain in `total` and are not counted in `examined`.

`result.value.exclusions`, when present, is an array of:

```text
Exclusion = {
  "locator": string,
  "reason":  "not_scanned" | "unsupported" | "unreadable" | "not_applicable",
  "count":   uint,       // OPTIONAL, default 1
  "detail":  string      // OPTIONAL
}
```

Exclusions MUST be disjoint. For the same coverage unit, the sum of `count` for `not_scanned`, `unsupported`, and `unreadable` MUST equal `total - examined` when `total` is known. `not_applicable` units are outside `total` and MUST NOT be used to make an otherwise incomplete scan appear complete.

A `completed` run with `examined < total`, or with `total: null`, MUST carry reason `partial_coverage` or `coverage_unknown`. Empty findings over partial coverage mean only that nothing was observed in the examined portion.

### 4.7 Run score and raw counts

`result.value.score` is:

```text
{ "value": Decimal | null, "unit": "findings" }
```

For a completed run, `value` MUST be a non-negative integer encoded as a `Decimal` string and MUST equal the number of entries in `findings`. For `cannot_analyse` or `out_of_scope`, `value` MUST be null. The unit `findings` means raw scanner findings, including findings later excepted by policy and findings of every severity. It is not a vulnerability probability, a CVSS aggregate, or a policy violation count.

### 4.8 Run reason codes

Reason tokens are open. The following are defined by this contract; a producer MAY add another token without changing the outcome. Consumers MUST carry an unknown reason as written and ignore it for outcome logic unless they apply a separately configured strict vocabulary. These reasons apply only to a run that satisfies Section 4.1; a failed attempt without established scanner identity is not a conformant run and has no run reason code in version 1.

| Reason | Meaning |
|---|---|
| `target_unreadable` | The target bytes or inventory could not be read. |
| `inventory_unavailable` | No usable package or file inventory was produced. |
| `inventory_unbound` | An inventory existed but was not digest-bound to the tested subject. |
| `scanner_db_unavailable` | No vulnerability database snapshot was available. |
| `scanner_db_unbound` | Database identity or digest did not match the input actually used. |
| `scanner_error` | The scanner failed or returned an error. |
| `scan_timeout` | The scan did not finish within its execution bound. |
| `unsupported_ecosystem` | The scanner could not assess the component ecosystem. |
| `not_software_artifact` | The subject is outside the vulnerability-assessment domain. |
| `parser_limit` | A size, depth, schema, or validation limit stopped processing safely. |
| `reachability_not_evaluated` | The scan completed without a reachability assessment. |
| `partial_coverage` | The scan examined fewer units than the known total. |
| `coverage_unknown` | The total population was not known. |

A parser or scanner failure MUST be contained to the affected run. It MUST NOT abort unrelated assessments and MUST NOT be reported as zero findings.

## 5. Decision: claim, policy, and deterministic judgment

### 5.1 Decision envelope requirements

A conformant decision has:

- `kind: "decision"`;
- `result.type: "urn:aibom:result:cve-decision:1"` and `result.typeVersion: "1.0"`;
- the contract reference from Section 2.1;
- `subjects` exactly equal to the cited run's subjects;
- exactly one `observations` entry, referring to the run by `RecordRef`;
- a `claim`, `policy`, `decision`, and `result.value`; and
- no `run` member.

Version 1 deliberately permits exactly one cited run per decision so that the outcome is deterministically recomputable without a multi-run aggregation rule. A decision that needs several scanners or partitioned scans MUST use a contract version that defines their aggregation. A decision MUST NOT cite another decision as an observation.

The run is the evidence. The decision MUST NOT replace it with a copied score or findings. The decision's `result.value` is derived readback and MUST agree with the run and the procedure below.

### 5.2 Claim predicates

Three predicates are defined. Each is evaluated only over the tested subject, the cited observation, and the policy-filtered findings. None asserts that the subject is secure.

| Predicate | Required claim parameters | Meaning under the stated policy |
|---|---|---|
| `urn:aibom:predicate:no-known-critical:1` | `severityThreshold: "critical"`, `reachableOnly: false`, `coverageUnit` | No unexcepted scanner finding of effective severity `critical` is present in the assessed scope. Reachability does not hide a critical finding. |
| `urn:aibom:predicate:no-reachable-high-severity:1` | `severityThreshold: "high"`, `reachableOnly: true`, `coverageUnit` | No unexcepted finding of effective severity `high` or `critical` is confirmed reachable. A `not_reachable` result requires method evidence. Unknown reachability prevents satisfaction. |
| `urn:aibom:predicate:no-vulnerabilities-at-or-above:1` | `severityThreshold`, `reachableOnly`, `coverageUnit` | Generic form. If `reachableOnly` is false, no unexcepted finding at or above the threshold is present. If true, no unexcepted finding at or above the threshold is confirmed reachable, and unknown reachability prevents satisfaction. |

`claim.parameters` MUST contain the complete effective `severityThreshold`, `reachableOnly`, and `coverageUnit`; hidden defaults are not permitted. For the two fixed predicates, the values MUST be exactly those in the table. `severityThreshold` is one of `low`, `medium`, `high`, or `critical`; `reachableOnly` is boolean; `coverageUnit` is one of the units in Section 4.6.

`claim.predicate` identifies the proposition. `claim.id`, when present, is only a local identifier. `claim.asserter` and `claim.source` do not prove that the assertion is true or that the named asserter signed it.

### 5.3 Policy parameters

`policy` MUST follow the core shape: `id`, optional `uri`, `version`, `digest`, and complete effective `parameters`. `policy.parameters` MUST contain every outcome-determining value, including materialized defaults:

```text
PolicyParameters = {
  "severityThreshold":     "low" | "medium" | "high" | "critical",
  "reachableOnly":         boolean,
  "coverageUnit":          Token,
  "allowedIds":            [Exception, ...],
  "ignoredIds":            [Exception, ...],
  "supplierVex":           { "mode": "ignore" },
  "maxDatabaseAgeSeconds": uint | null
}

Exception = {
  "id":            string,
  "justification": string,          // nonempty
  "evidence":      [EvidenceRef, ...] // OPTIONAL for allowedIds; REQUIRED, nonempty for ignoredIds
}
```

Rules:

- `severityThreshold`, `reachableOnly`, and `coverageUnit` MUST equal the claim parameters.
- An `allowedIds` entry records **accepted risk**. The finding remains a known scanner finding and remains visible in the run and in `exceptedFindings`; it is not counted as a policy violation. This is a policy exception, not a claim that the vulnerability is absent.
- An `ignoredIds` entry records that the policy treats the match as inapplicable or erroneous. It requires nonempty justification and at least one resolvable `policy_exception` evidence reference. The finding remains visible in the run and in `exceptedFindings`.
- An id MUST NOT occur in both lists, and ids MUST be unique within each list. A duplicate id within either list, or an empty `ignoredIds.evidence` array, is `invalid`. Matching is exact and case-sensitive. An exception applies to every finding with that id; version 1 has no wildcard or alias expansion.
- `supplierVex.mode` MUST be `"ignore"` in version 1. Supplier statements are not an outcome input.
- `maxDatabaseAgeSeconds: null` means no contract-level age limit. Otherwise, `decision.issuedAt - scanner.database.retrievedAt` MUST be less than or equal to the limit for a decisive outcome. Trust policy MAY impose a stricter limit.
- Evidence cited by an exception MUST also appear in the decision's top-level `evidence` with role `policy_exception`, or be resolvable by digest in the consumer's artifact store. An `ignoredIds` entry is effective only when every required evidence reference resolves, verifies, and is authorized by trust policy. An unresolved required evidence reference makes the exception ineffective and produces consumer `indeterminate`; malformed evidence or a digest mismatch makes the record `invalid`. Neither outcome may yield a newly minted `satisfied` decision. An `allowedIds` entry has no required evidence; when it carries optional evidence, the same resolution and verification rules apply.

**Exception effectiveness precheck.** Before Step 0 of Section 5.6, a producer or consumer MUST evaluate every `ignoredIds` entry. If any required evidence is unresolved, the consumer returns `indeterminate`; if any evidence is malformed or its digest does not match, the consumer returns `invalid`. A producer MUST NOT emit `satisfied` while any exception is ineffective. This precheck is independent of whether the exception's id matches a finding: an ineffective exception blocks a clean decision even when no finding carries that id.

A self-contained policy digest is computed under the core canonical-policy rule. An external policy's digest covers its exact bytes. A matching digest does not make a permissive policy acceptable: the consumer's trust policy MUST authorize the policy identity, digest, or parameter bounds.

### 5.4 Decision result payload

`result.value` for a decision has this shape:

```text
DecisionResult = {
  "procedure":              "urn:aibom:procedure:cve-policy:1",
  "score":                  { "value": Decimal | null, "unit": "policy_violations" },
  "evaluatedFindings":      uint,
  "policyRelevantFindings": uint,
  "indeterminateFindings":  [IndeterminateFinding, ...],
  "exceptedFindings":       [ExceptedFinding, ...],
  "coverageComplete":       boolean
}

IndeterminateFinding = {
  "id":       string,
  "affected": string,       // OPTIONAL locator
  "version":  string,       // CONDITIONAL, see below
  "digest":   Digest | null,// CONDITIONAL, see below
  "source":   string,       // CONDITIONAL, see below
  "reason":   Token
}

ExceptedFinding = {
  "id":            string,
  "affected":      string,  // OPTIONAL locator
  "mode":          "allowed" | "ignored",
  "justification": string
}
```

`version`, `digest`, and `source` are REQUIRED on a `finding_duplicate_conflict` entry and carry the conflicting deduplication key together with `id` and `affected`; `digest` is null when the key's optional component digest is absent. They MUST be absent on other indeterminate entries, which identify one retained expanded finding by `id` and `affected`. Their presence makes conflict entries byte-distinguishable and their Section 4.3.1 ordering total. Section 4.3.1 records conflict markers during deduplication; Step 0.6 emits one only when at least one variant remains after exceptions, so an ineffective or excepted conflict does not force `inconclusive`.

Semantics:

- `evaluatedFindings` is the number of retained expanded findings after Section 4.3.1 flattening and deduplication, including excepted findings and findings that become indeterminate. For a non-completed run it is zero.
- `policyRelevantFindings` is the number of unexcepted, bound findings whose effective severity is at or above the threshold. It is incremented only after binding and severity classification, under Step 1. For `reachableOnly: true`, it includes findings whose reachability is unknown or indeterminate; it is therefore not the same as the violation count.
- `indeterminateFindings` lists findings that prevent a clean negative or positive determination because of duplicate conflict, unknown severity, unknown reachability, missing reachability evidence, or missing subject binding. Entries are ordered by Section 4.3.1. A `finding_duplicate_conflict` entry carries the conflicting key's `id`, `affected`, `version`, `digest`, and `source` and does not suppress any retained variant.
- `exceptedFindings` lists every expanded finding removed by an effective `allowedIds` or `ignoredIds` exception, with the policy justification, ordered by Section 4.3.1. It MUST be complete enough to reconcile the evaluated findings with the score. It contains only effective exceptions; an exception removed by the Section 5.3 precheck appears in no `exceptedFindings` array because no `satisfied` decision can be produced.
- `coverageComplete` is true exactly when the run is `completed`, has a non-null `coverage.total`, has `coverage.examined == coverage.total`, and uses the policy's `coverageUnit`.
- `score.value` is a non-negative integer `Decimal` string for a completed run and null for a non-completed run. It counts deduplicated, bound, unexcepted findings that meet the severity threshold and, when `reachableOnly` is true, are confirmed `reachable`. Its unit is `policy_violations`.

The score is deliberately not a complete decision function. `score: 0` can coexist with `inconclusive` when reachability is unknown, severity is unknown, a finding is unbound, or coverage is incomplete. A positive score requires `contradicted`; a zero score does not by itself require `satisfied`. CVSS values MUST NOT be averaged into this score.

### 5.5 Decision coverage and reasons

`decision.coverage`, when present, MUST exactly equal the cited run's `run.coverage`. It is a readback convenience; the run remains authoritative. `decision.reasons` MUST contain at least one reason when `decision.outcome` is `inconclusive`. Reasons never change the outcome.

### 5.6 Deterministic outcome procedure

A producer MUST compute, and a consumer MUST be able to recompute, the outcome using exactly this procedure after the structural, binding, evidence, policy, and run checks in Section 6 have succeeded.

**Step 0: normalize the observation.**

1. If the run is not `completed`, set `score.value` to null, all counts to zero, `coverageComplete` to false, and go to Step 3.
2. Check that the run coverage unit equals the policy `coverageUnit`. If it does not, set `coverageComplete` to false and record the wrong-unit condition for Step 2.3. Coverage values MUST NOT be compared across different units.
3. If `maxDatabaseAgeSeconds` is non-null and the database snapshot is older than that limit at `decision.issuedAt`, record the stale-database condition for Step 2.3. A `retrievedAt` later than the permitted clock skew is not fresh evidence.
4. Flatten and deduplicate findings using Section 4.3.1, and process the retained expanded findings in its deterministic order. `evaluatedFindings` is the retained count.
5. For each expanded finding, apply `ignoredIds` first and then `allowedIds`. Record each match in `exceptedFindings`. Excepted findings do not proceed to binding, severity, reachability, or violation counting. Only effective exceptions are applied; the Section 5.3 exception-effectiveness precheck has already completed before Step 0.
6. For each Section 4.3.1 conflict marker whose key has at least one retained variant that was not excepted, add one `finding_duplicate_conflict` indeterminate entry carrying that key. A conflict marker whose variants were all excepted adds no entry.
7. Bind every remaining expanded finding under Section 3.4, before severity classification. If it is not bound, add an indeterminate entry `{"id", "affected" (the locator when present), "reason": "finding_unbound"}` and continue. The finding is not policy-relevant and cannot increment the violation count.
8. Classify each bound finding using Step 1, in the Section 4.3.1 order.

**Step 1: classify each bound, unexcepted finding.**

1. Compute effective severity using Section 4.4. If it is `unknown`, add an `indeterminateFindings` entry with reason `severity_unknown` and continue.
2. If effective severity is below the threshold, the finding is not policy-relevant. Continue.
3. Increment `policyRelevantFindings` only after binding has succeeded and the severity is at or above the threshold.
4. If `reachableOnly` is false, the finding is a confirmed policy violation. Increment the violation count and continue.
5. If `reachableOnly` is true:
   - effective `reachable` with valid method and evidence: the finding is a confirmed policy violation; increment the violation count;
   - effective `not_reachable` or `not_applicable` with valid method and evidence: the finding is not a violation;
   - `unknown`, absent reachability, or missing/invalid reachability evidence: add an indeterminate entry with reason `reachability_unknown` or `reachability_evidence_missing`.

**Step 2: apply the outcome rules in order.**

1. If the violation count is at least one, the outcome MUST be `contradicted`, even if coverage is incomplete or other findings are indeterminate. The reason `policy_violations_present` MUST be present. Set `score.value` to the violation count.
2. Otherwise, if `indeterminateFindings` is nonempty, the outcome MUST be `inconclusive`. Set `score.value` to `"0"`. Include the applicable reasons, such as `finding_duplicate_conflict`, `severity_unknown`, `reachability_unknown`, `reachability_evidence_missing`, or `finding_unbound`.
3. Otherwise, if `coverageComplete` is false or the stale-database condition was recorded, the outcome MUST be `inconclusive`. Set `score.value` to `"0"`. Include every applicable reason: `coverage_incomplete` when `total` is non-null and `examined < total`; `coverage_unknown` when `total` is null or the unit is wrong; and `scanner_db_stale` when the age limit was exceeded.
4. Otherwise, the outcome MUST be `satisfied`. Set `score.value` to `"0"`. Include `no_policy_violations`; include `accepted_risk_present` when any allowed exception was applied, and `ignored_by_policy` when any ignored exception was applied.

A positive finding can refute a universal "no known" claim even when other components were not examined, provided the finding itself is bound to the tested subject. A clean result cannot be extended beyond the examined coverage. This asymmetry is intentional.

**Step 3: non-completed runs.**

- `out_of_scope` produces `inconclusive` with reason `subject_out_of_scope`.
- `cannot_analyse` produces `inconclusive` with reason `run_cannot_analyse`; the run's reasons SHOULD also be copied to the decision.
- Neither case may produce `satisfied` or `contradicted`, and neither may use a zero score.

### 5.7 Outcome consistency

A consumer MUST check all of the following:

- `decision.outcome == "contradicted"` exactly when the recomputed violation count is at least one, without an additional coverage or "all other checks" precondition; a recorded decisive outcome that conflicts with this rule is `invalid`;
- `decision.outcome == "satisfied"` exactly when the run completed, the violation count is zero, there are no indeterminate findings, `coverageComplete` is true, no stale-database condition applies, and every `ignoredIds` entry is effective (an `allowedIds` entry has no effectiveness precondition beyond its shape);
- every other valid case is `inconclusive`;
- `score.value` and the counts in `decision.result.value` equal the recomputed values;
- `decision.result.value.procedure` is `urn:aibom:procedure:cve-policy:1`;
- an `inconclusive` outcome has at least one reason; and
- reasons do not alter the outcome.

A mismatch between a recorded decisive outcome and the deterministic procedure is `invalid`, not a different verdict. `satisfied` is checked last and only when the run completed, the violation count is zero, `indeterminateFindings` is empty, `coverageComplete` is true, no stale-database condition applies, and every `ignoredIds` entry is effective. `contradicted` follows Step 2.1 alone: a bound violation makes the outcome `contradicted` even when coverage is incomplete, the database is stale, or other findings are indeterminate. That positive-finding asymmetry is intentional and does not add a coverage, freshness, or binding precondition to `contradicted`.

### 5.8 Decision reason codes

The following decision reasons are defined. As with run reasons, the vocabulary is open and an unknown reason is carried without changing the outcome.

| Reason | Meaning |
|---|---|
| `run_cannot_analyse` | The cited run could not produce a usable observation. |
| `subject_out_of_scope` | The cited run found the subject outside this contract's domain. |
| `scanner_db_stale` | The database snapshot exceeded the policy's age limit. |
| `coverage_incomplete` | Some in-scope units were not examined. |
| `coverage_unknown` | The population, total, or coverage unit could not support the claim. |
| `severity_unknown` | A finding could not be placed relative to the severity threshold. |
| `reachability_unknown` | A relevant finding had no decisive reachability result. |
| `reachability_evidence_missing` | A claimed reachability state lacked its method or evidence. |
| `finding_unbound` | A relevant finding was not tied to the tested subject or its inventory. |
| `finding_duplicate_conflict` | One deduplication key carried conflicting outcome-relevant variants; every variant was retained. |
| `policy_violations_present` | At least one unexcepted policy violation was observed. |
| `no_policy_violations` | No unexcepted violation remained after the procedure. |
| `accepted_risk_present` | One or more findings were allowed by policy; they remain disclosed. |
| `ignored_by_policy` | One or more findings were ignored under an evidence-backed policy exception. |

Consumer processing statuses such as `unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` are not decision outcomes and MUST NOT be written as though they were `inconclusive` records. In particular, an unavailable run is `indeterminate` processing, not a negative scan.

## 6. Consumer verification and gate behavior

A consumer MUST perform the core envelope, canonical-id, signature/trust, subject-binding, offline-resolution, schema, policy, evidence, lifecycle, and conflict checks. For this contract it MUST additionally establish the following before accepting a decision outcome:

1. **Exact semantics.** The record kind, result type, exact type version, contract id/version/digest, and optional schema are supported and mutually compatible. The contract is present on both run and decision. No URI is fetched during verification.
2. **Closed payload and cross-field validity.** The payload satisfies Sections 4 and 5, including scanner/method equality on every status, database-input equality, finding shape, coverage arithmetic, exception shape, and decision-result shape. A `cannot_analyse` or `out_of_scope` run has empty `findings` and null `score.value`; an attempt without established scanner identity is not a conformant run and cannot be resolved as one.
3. **Subject binding.** The expected artifact digest and representation type match a `tested` subject. The decision and run subject arrays are identical.
4. **Run resolution.** The single observation resolves to a run of the correct type, with a valid id and the required issuer authentication. A missing run is `indeterminate`; an invalid or untrusted run produces the corresponding failure.
5. **Scanner and database binding.** The run method and scanner agree; the `scanner_db` input matches the database digest; a completed run has a snapshot and coverage. The scanner implementation digest and database digest are authorized by trust policy when required.
6. **Inventory and finding binding.** Composite-target coverage and every outcome-relevant finding are tied to the digest-bound inventory after Section 4.3.1 expansion and deduplication. Evidence references resolve to the exact bytes and verify. Binding is checked for every unexcepted expanded finding before severity classification, including below-threshold findings.
7. **Reachability evidence.** Every `reachable`, `not_reachable`, or `not_applicable` state used by the procedure has an authorized method and resolving evidence. Otherwise the state is treated as `unknown` for decision purposes, and a recorded decision that relied on it is inconsistent.
8. **Policy.** The policy digest, complete parameters, exception evidence, and trust authorization are valid. The claim predicate and parameters are supported and match the policy. Run the Section 5.3 exception-effectiveness precheck before Section 5.6: unresolved required `ignoredIds` evidence is `indeterminate`, malformed evidence or a digest mismatch is `invalid`, and neither can be accepted as `satisfied`.
9. **Lifecycle and conflict.** The decision is current for a current verdict. Run lifecycle treatment follows Section 7. Conflict handling follows Section 7.3.
10. **Outcome recomputation.** Apply Section 5.6, including Section 4.3.1 expansion, deduplication, and ordering, and compare the computed outcome, score, counts, and coverage flag with the decision. A mismatch is `invalid`.

Only after these checks succeed may the consumer return `accepted` with the recorded outcome. The default gate mapping is:

| Consumer result | Gate action |
|---|---|
| `accepted` + `satisfied` | `pass` |
| `accepted` + `contradicted` | `fail` |
| `accepted` + `inconclusive` | `hold` |
| `invalid`, `unsupported`, `untrusted`, `unbound`, `indeterminate`, `stale`, or `conflict` | `hold` / abstain |

A deployment MAY be more conservative, but it MUST NOT map an unsupported result, missing evidence, unknown reachability, or an inconclusive outcome to `pass`, and MUST NOT map them to `fail` as though they were negative evidence.

## 7. Scope keys, lifecycle, and conflict

Scopes are canonical objects, not raw payload copies. Under the core's scope-projection rule, only the **wholesale** `result.value` and wholesale run `result.value` members are prohibited, together with `decision.outcome`, the record id, timestamps, and lifecycle state. A contract-defined projection of a named result member is permitted. Each scope below names its exact projected members, and a consumer MUST construct that canonical projection rather than copying a whole `result.value`; the only result-derived values used here are the explicitly listed scanner/database identity fields and reachability method/evidence projections.

### 7.1 Run supersession scope

The run supersession scope is the RFC 8785 canonical JSON of:

```text
{
  "issuer": issuer,
  "contract": {"id": contract.id, "digest": contract.digest},
  "result": {"type": result.type, "typeVersion": result.typeVersion},
  "subjects": sort([{"role": role, "type": type,
                      "digest": digest}, ...]),
  "method": {"id": run.method.id, "version": run.method.version,
             "digest": run.method.digest},
  "inputs": sort([{"role": role, "type": type, "digest": digest}, ...])
}
```

`sort` orders tuples by their RFC 8785 canonical bytes, octet-wise lexicographically. The input projection is `(role, type, digest)`; `uri`, `mediaType`, and any locator are excluded. `type` and `digest` are required; an absent optional input `role` is projected as JSON `null`, never omitted or defaulted. Subject and input array order does not affect scope. A scope MUST NOT include the run id, issuance time, `run.status`, findings, score, coverage, or lifecycle state. Thus a corrected run with the same method, inputs, and subject can supersede an earlier run, while a different database snapshot or scanner implementation is a different scope.

### 7.2 Decision supersession scope

The decision supersession scope is the RFC 8785 canonical JSON of:

```text
{
  "issuer": issuer,
  "contract": {"id": contract.id, "digest": contract.digest},
  "claim": {"predicate": claim.predicate, "parameters": claim.parameters},
  "policy": {"id": policy.id, "version": policy.version,
             "digest": policy.digest, "parameters": policy.parameters},
  "subjects": sort([{"role": role, "type": type,
                      "digest": digest}, ...]),
  "scope": "cve-decision-supersession"
}
```

It MUST NOT include the decision id, the cited run id, issuance time, outcome, score, or lifecycle state. A corrected decision can therefore supersede an earlier decision that cites a different run, including a run with a different scanner or database snapshot. A different claim, policy, subject, or contract is a different scope.

The supersession scope deliberately omits scanner, database, and reachability projections, which are observation-instance properties rather than claim-series properties. It includes the complete effective policy parameters, while the conflict scope uses policy identity and digest; the two scopes therefore differ in both directions and are never substituted for one another.

### 7.3 Decision conflict scope

The conflict scope is the RFC 8785 canonical JSON of:

```text
{
  "issuer": issuer,
  "contract": {"id": contract.id, "digest": contract.digest},
  "claim": {"predicate": claim.predicate, "parameters": claim.parameters},
  "policy": {"id": policy.id, "version": policy.version,
             "digest": policy.digest},
  "subjects": sort([{"role": role, "type": type,
                      "digest": digest}, ...]),
  "scanner": {"id": run.method.id, "version": run.method.version,
              "digest": run.method.digest},
  "database": {"id": database.id, "snapshot": database.snapshot,
               "digest": database.digest},
  "reachability": sort([{"method": {"id": id, "version": version,
                                     "digest": digest},
                          "evidence": sort([digest, ...])}, ...]),
  "scope": "cve-decision-conflict"
}
```

`scanner` and `database` are projections of the cited run's method and scanner object; `reachability` contains, for each reachability state actually used by the decision procedure, the authorized method and the sorted exact-byte evidence digests. The recorded `decision.result.value.indeterminateFindings` member and other result values are not conflict-scope members.

Version 1 conflict is same-issuer only. It applies to decisions only; there is no run conflict scope. Two runs are observations, and differing findings or statuses do not by themselves create a conflict. A run's series is governed only by the run supersession scope in Section 7.1. A decision citing a non-completed run is `inconclusive` and never conflicts, so its conflict scope need not be constructed.

A scope MUST NOT include the decision id, observation record id, issuance time, outcome, score, or lifecycle state. Independent reruns of the same method and evidence therefore share a conflict scope, while a different database snapshot or reachability method is a different scope.

For lifecycle links, every `supersedes` reference counts only when the referenced record is structurally valid, authenticated, and has the same issuer, kind, and supersession scope as the superseding record. This applies to runs and decisions. A lifecycle link that fails any of those conditions does not make the older record non-current and does not withdraw it. A `withdrawn` record MUST have at least one valid `supersedes` entry and MUST reproduce the referenced record's scope-bearing content; a cross-issuer or cross-scope target is `invalid`.

Two current, authenticated decisions in the same conflict scope with opposite decisive outcomes conflict. A consumer MUST return `conflict` and abstain for each; it MUST NOT choose the newest, highest-scoring, or locally preferred record. An `inconclusive` decision does not conflict with another outcome. The issuer resolves a conflict by supersession or withdrawal, or the trust policy designates an authoritative issuer.

### 7.4 Lifecycle

Core lifecycle rules apply, including the Section 7.3 link-validity conditions:

- `active` plus optional `expiresAt` and `supersedes`;
- `withdrawn` is a retraction, not a negative assessment;
- supersession is permanent and an expired or withdrawn superseder does not revive the older record; and
- a consumer sees only the record set supplied to it.

A run or decision is current at time T only when all of the following hold: `issuedAt` is not in the future beyond the consumer's permitted clock skew; `lifecycle.state` is `active`; `expiresAt` is absent or T is earlier than `expiresAt`; no structurally valid, authenticated record of the same issuer, kind, and supersession scope in the supplied record set lists its id in `supersedes`; and the consumer's trust policy does not impose a shorter maximum age or another freshness requirement. Failure of currentness is `stale`, not a different outcome.

A decision offered as a current verdict MUST itself be current. For a decisive outcome, the cited run MUST also be current unless the consumer's trust policy explicitly permits historical evidence. A withdrawn run MUST NOT support a decisive outcome. An expired or superseded run MAY support historical analysis only under that explicit policy; a current clean verdict SHOULD require a current run.

A database snapshot can be old while the run record remains current. `maxDatabaseAgeSeconds` and the consumer's freshness policy address that separate question. There is no implicit "newest database wins" rule across different conflict scopes.

## 8. Versioning and unknown handling

### 8.1 Independent version axes

The envelope, result types, result schemas, contract, registry entries, and assessment policies version independently. Exact versions are pinned; resolution never means "latest."

Within major version 1:

- new payload information MUST be optional and MUST NOT change the outcome for an existing conformant record;
- a schema minor MUST accept every payload accepted by the earlier schema of the same major;
- a contract minor MUST preserve conformance and outcomes for the same inputs;
- adding required evidence, changing the severity derivation, changing exception semantics, changing coverage requirements, changing a scope key, or changing the outcome procedure requires a new major version; and
- a new result type or schema does not change the envelope version.

A producer MUST NOT use a withdrawn result type for new records. Existing records remain readable and MAY be accepted under an explicitly historical trust policy.

### 8.2 Unknown and unsupported features

- An unknown envelope major, result type, result-type version, kind/type combination, required schema, required contract, digest algorithm, or critical extension produces `unsupported` and abstention.
- A known result type with an unknown member in its closed payload produces `invalid`.
- A missing run, policy bytes, required evidence, or required artifact produces `indeterminate`.
- An unknown noncritical envelope extension is preserved and ignored. A recognized extension with an invalid value is `invalid`.
- An unknown reason token is carried as written and ignored for outcome logic. A consumer MAY apply a separate strict reason-vocabulary check, but that check MUST NOT rewrite the recorded outcome.
- Unknown payload semantics MUST NOT be inferred from URI spelling or payload shape. Supplying a schema does not make an unknown result type understood.

The envelope remains readable for unknown result types so that records can be stored, displayed, and forwarded. Readability is not acceptance.

## 9. Security and privacy considerations

- **False completeness.** A scanner can report a small denominator. Composite-target `satisfied` outcomes therefore require a digest-bound inventory and complete coverage. A finding list alone does not establish the population.
- **Database substitution.** A scanner name and version do not identify the vulnerability data. The `scanner_db` digest is required so that a stale or substituted database is visible.
- **Policy substitution.** A signer can construct a permissive policy and matching digest. Trust policy MUST constrain acceptable policy ids, digests, or parameter bounds, including exceptions and age limits.
- **Reachability overclaim.** Static reachability is method- and scope-dependent. `not_reachable` is evidence from one method, not proof that no execution path exists. Missing reachability remains unknown.
- **VEX confusion.** Supplier status and execution evidence have different issuers and meanings. Version 1 carries VEX but gives it no outcome weight.
- **Evidence withholding.** A single run cannot prove that no other scan or conflicting record exists. Consumers requiring completeness need a fresh, source-complete record set or independent corroboration.
- **Replay and freshness.** Subject binding, expiry, supersession, conflict checks, database age, and maximum record age reduce replay risk. `issuedAt` is not a trusted timestamp without an external timestamping mechanism.
- **Malicious artifacts and parsers.** Malformed packages, archives, SBOMs, schemas, and reports MUST map to a contained `cannot_analyse`, `invalid`, `unsupported`, or `indeterminate` result, never a crash or a clean scan.
- **Privacy.** Package URLs, image names, advisory matches, and evidence locators can reveal customer or product information. Producers SHOULD omit unnecessary locators and publish only evidence that the intended audience may resolve. Digest equality can itself enable correlation.
- **Resource limits.** Implementations SHOULD bound input size, nesting, schema expansion, regular-expression work, and validation time. Hitting a limit MUST NOT result in acceptance of a partially validated record.

## 10. Complete illustrative examples

The following records show the envelope shape and the contract's semantics. **The record ids are computed test vectors:** each top-level `id` is the SHA-256 digest of the RFC 8785 canonical JSON record with only the top-level `id` member removed, encoded as `sha256:<lowercase hex>`. The non-record placeholder digests, timestamps, scanner data, and vulnerability identifiers remain illustrative; a conformant producer MUST recompute all of them over the actual canonical bytes. The examples omit `result.schema`, which is permitted because Section 2.2 explicitly defines schema-less operation.

### 10.1 Completed scan run

The scanner observed one high finding and one medium finding. The high finding has a raw scanner reachability flag, but no reachability method or evidence, so its effective reachability is `unknown`. A supplier VEX `not_affected` statement is carried separately and does not change the finding or its reachability.

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:7870a2a849851b511bf811bd73e882dee2e4c80282154e682c7cbd8e8f92507a",
  "kind": "run",
  "issuer": "https://example.org/verifiers/cve",
  "issuedAt": "2026-12-20T09:30:00Z",
  "lifecycle": {
    "state": "active"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "urn:aibom:rep:cve:raw-bytes:1",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "pkg:pypi/example@1.0",
      "mediaType": "application/octet-stream"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:cve:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
    },
    "mediaType": "application/json"
  },
  "result": {
    "type": "urn:aibom:result:cve-run:1",
    "typeVersion": "1.0",
    "value": {
      "scanner": {
        "id": "urn:aibom:scanner:grype",
        "version": "0.80.0",
        "database": {
          "id": "urn:aibom:scanner-db:grype-db",
          "snapshot": "2026-12-01",
          "digest": {
            "alg": "sha256",
            "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
          },
          "createdAt": "2026-12-01T00:00:00Z",
          "retrievedAt": "2026-12-01T01:00:00Z",
          "sources": [
            "https://nvd.nist.gov/",
            "https://osv.dev/"
          ]
        }
      },
      "findings": [
        {
          "id": "CVE-2026-0001",
          "severity": "high",
          "scannerSeverity": "High",
          "cvss": [
            {
              "version": "3.1",
              "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
              "score": "8.1",
              "source": "NVD"
            }
          ],
          "fix": {
            "state": "fixed",
            "versions": [
              "1.0.1"
            ],
            "advisory": "https://example.org/advisories/CVE-2026-0001"
          },
          "source": "NVD",
          "affected": [
            {
              "locator": "pkg:pypi/example@1.0",
              "version": "1.0",
              "digest": {
                "alg": "sha256",
                "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
              }
            }
          ],
          "reachability": {
            "state": "unknown",
            "scannerReported": true
          }
        },
        {
          "id": "CVE-2026-0002",
          "severity": "medium",
          "scannerSeverity": "Medium",
          "cvss": [],
          "fix": {
            "state": "not_fixed",
            "versions": []
          },
          "source": "OSV",
          "affected": [
            {
              "locator": "pkg:pypi/example@1.0",
              "version": "1.0",
              "digest": {
                "alg": "sha256",
                "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
              }
            }
          ]
        }
      ],
      "score": {
        "value": "2",
        "unit": "findings"
      },
      "exclusions": [],
      "supplierStatements": [
        {
          "vulnerabilityId": "CVE-2026-0001",
          "component": "pkg:pypi/example@1.0",
          "status": "not_affected",
          "justification": "vulnerable_code_not_present",
          "issuer": "https://example.org/supplier",
          "statement": {
            "role": "supplier_vex",
            "uri": "https://example.org/vex/example-1.0.json",
            "digest": {
              "alg": "sha256",
              "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
            },
            "mediaType": "application/json"
          }
        }
      ]
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:aibom:scanner:grype",
      "version": "0.80.0",
      "digest": {
        "alg": "sha256",
        "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
      }
    },
    "inputs": [
      {
        "role": "scanner_db",
        "type": "urn:aibom:rep:cve:scanner-db-snapshot:1",
        "uri": "https://example.org/db/grype/2026-12-01.tar.zst",
        "digest": {
          "alg": "sha256",
          "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
        },
        "mediaType": "application/zstd"
      }
    ],
    "startedAt": "2026-12-20T09:29:00Z",
    "endedAt": "2026-12-20T09:30:00Z",
    "coverage": {
      "examined": 1,
      "total": 1,
      "unit": "components"
    },
    "reasons": [
      "reachability_not_evaluated"
    ]
  },
  "evidence": [
    {
      "role": "supplier_vex",
      "uri": "https://example.org/vex/example-1.0.json",
      "digest": {
        "alg": "sha256",
        "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
      },
      "mediaType": "application/json"
    }
  ]
}
```

### 10.2 Decision: reachable-high claim is inconclusive

The high finding meets the severity threshold, but its reachability is unknown. The supplier's `not_affected` statement is ignored for the version 1 outcome and does not supply execution evidence. The medium finding is below the threshold. Coverage is complete, so the only blocker is reachability. The decision is therefore `inconclusive`, with zero confirmed policy violations.

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:614969ad2ba497f4905d41e740852fb6c210dea212789c5987f920317790d18e",
  "kind": "decision",
  "issuer": "https://example.org/policy-services/cve",
  "issuedAt": "2026-12-20T10:00:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2026-12-21T10:00:00Z"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "urn:aibom:rep:cve:raw-bytes:1",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "pkg:pypi/example@1.0",
      "mediaType": "application/octet-stream"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:cve:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
    },
    "mediaType": "application/json"
  },
  "result": {
    "type": "urn:aibom:result:cve-decision:1",
    "typeVersion": "1.0",
    "value": {
      "procedure": "urn:aibom:procedure:cve-policy:1",
      "score": {
        "value": "0",
        "unit": "policy_violations"
      },
      "evaluatedFindings": 2,
      "policyRelevantFindings": 1,
      "indeterminateFindings": [
        {
          "id": "CVE-2026-0001",
          "affected": "pkg:pypi/example@1.0",
          "reason": "reachability_unknown"
        }
      ],
      "exceptedFindings": [],
      "coverageComplete": true
    }
  },
  "claim": {
    "id": "claim-cve-1",
    "predicate": "urn:aibom:predicate:no-reachable-high-severity:1",
    "parameters": {
      "severityThreshold": "high",
      "reachableOnly": true,
      "coverageUnit": "components"
    }
  },
  "observations": [
    {
      "id": "sha256:7870a2a849851b511bf811bd73e882dee2e4c80282154e682c7cbd8e8f92507a",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:example:policy:cve-high-reachable",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    },
    "parameters": {
      "severityThreshold": "high",
      "reachableOnly": true,
      "coverageUnit": "components",
      "allowedIds": [],
      "ignoredIds": [],
      "supplierVex": {
        "mode": "ignore"
      },
      "maxDatabaseAgeSeconds": null
    }
  },
  "decision": {
    "outcome": "inconclusive",
    "reasons": [
      "reachability_unknown"
    ],
    "coverage": {
      "examined": 1,
      "total": 1,
      "unit": "components"
    }
  }
}
```

For comparison, the `no-known-critical:1` predicate over the same run would use `severityThreshold: "critical"` and `reachableOnly: false`. The high and medium findings are below that threshold, so complete coverage and an otherwise valid run would support `satisfied` for that narrower claim. It would not support a claim that the package has no vulnerabilities, and the unknown reachability would still block the reachable-high claim shown above.
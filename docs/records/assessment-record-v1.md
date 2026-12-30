# AI-BOM Assessment Record: Architecture and Processing

**Status:** Draft for review. This document is not an OWASP standard and does not imply endorsement by any standards body. The `urn:aibom:` identifiers and `application/vnd.aibom.*` media types below are proposed, unregistered names; no identifier or media type in this document is registered. Section 12 records the publication choices that remain open.

## 1. Scope, conformance, and terminology

### 1.1 Purpose

This specification defines a JSON record format and consumer processing rules for **code-based assessments of AI-system components**. A component can be a model, dataset, prompt, tool, MCP server, agent harness, software package, infrastructure element, access policy, skill, or another kind of artifact. The envelope does not assign special status to models, tensors, lineage, or any particular assessment method.

An assessment has two separable parts:

1. an execution observes a subject and produces a typed result; and
2. a policy interprets one or more observations of a claim and produces a decision.

The first part is evidence about what was done. The second is a judgment relative to a claim and a policy. Neither part, by itself, establishes that a claim is true.

The format is intended to support, among other things, vulnerability scans, benchmark runs, licence checks, tool reviews, and weight-level lineage comparisons. Its distinguishing feature is support for a calibrated score, a null distribution, and a policy-defined abstention band without making those concepts mandatory for every assessment.

### 1.2 Scope and non-goals

This specification defines:

- a closed, versioned record envelope with two record kinds, `run` and `decision`;
- typed result payloads whose semantics are identified independently of their validation schemas;
- content-addressed record identity and digest-pinned references;
- a result-type registry index and deterministic, offline resolution rules;
- independent versioning of the envelope, result types, result schemas, and assessment contracts;
- consumer verification, trust boundaries, and a three-valued policy outcome; and
- lifecycle, currentness, and conflict handling.

This specification does not define:

- any particular assessment algorithm, claim vocabulary, relation crosswalk, or score unit;
- a universal policy language or assessment-contract language;
- signature algorithms, a public-key infrastructure, or a transparency log;
- a transport protocol, a BOM mapping, or a user interface;
- a registry governance model; or
- a certification that an issuer, method, policy, or result is correct.

A human assertion without an identified, digest-pinned method is a claim, not a `run` under this specification. A `run` can record that a method failed or could not examine its subject; it need not produce a useful score.

### 1.3 Conventions

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** in this document are to be interpreted as described in BCP 14 [RFC2119] [RFC8174] when, and only when, they appear in all capitals, as shown here.

JSON means RFC 8259 JSON encoded as UTF-8. URI means an RFC 3986 absolute URI; a URN is a URI and is not implicitly dereferenceable. Date-time values use RFC 3339 with an explicit offset. Media types use RFC 6838.

The following primitive forms are used throughout:

| Form | Definition |
|---|---|
| `Version` | A string `MAJOR.MINOR`, where each part is a nonnegative decimal integer without a leading zero. There is no patch component: `"1.0.1"` is not a `Version`. Example: `"1.0"`. |
| `Digest` | An object `{"alg": Token, "value": Hex}` with no other members. Version 1 requires `sha256` and a value of exactly 64 lowercase hexadecimal characters. |
| `RecordId` | `ALG + ":" + HEX`, where `ALG` is the digest algorithm and `HEX` is its lowercase hexadecimal value. In version 1, the only form is `sha256:` followed by 64 lowercase hexadecimal characters. |
| `Token` | A string matching `^[a-z][a-z0-9_.-]*$`. Tokens are scoped by the contract that defines them unless this specification gives them a core meaning. |
| `Decimal` | A string matching `^-?(0\|[1-9][0-9]*)(\.[0-9]+)?$`. It is not a JSON number, and it cannot express NaN or infinity. |
| `uint` | A JSON integer from 0 through 2^53-1 inclusive. |

Core measurements and thresholds that can be fractional MUST use `Decimal`. Coverage counts MUST use `uint`. Result schemas and contracts SHOULD apply the same rule. This avoids making semantic equality depend on binary floating-point behavior.

A field described as a **locator** helps find bytes. A field described as an **identifier** or **digest** identifies bytes or semantics. A locator never substitutes for a digest when subject binding is required. In version 1 every locator is a URI string; structured locations are carried by a contract-defined extension, not by an object-valued `locator` or `ResourceRef.uri`.

### 1.4 Conformance classes

A **conformant producer** emits records that satisfy the envelope and the applicable result schemas and contracts, computes identifiers correctly, and does not use withdrawn result types for new records.

A **conformant consumer** implements the envelope, canonicalization, offline resolution, and verification rules in this specification. It MAY support only a subset of result types, contracts, digest algorithms, and signature profiles. Returning `unsupported` for an unsupported feature is conformant behavior; returning `satisfied` or `contradicted` without the required understanding is not.

A **conformant registry publisher** emits an index that satisfies Section 6, does not mutate a published result schema or contract under an existing version, and advances the registry revision for every index change.

A **conformant assessment contract** satisfies the separation and declaration requirements in Section 2.4. A contract can be used without a registry if a consumer already trusts and possesses it.

Conformance does not imply trustworthiness. A record can be well formed, correctly signed, and still wrong.

### 1.5 Terminology

| Term | Meaning |
|---|---|
| **Assessment** | The overall activity of observing a subject and, optionally, applying a policy to a claim about that subject. |
| **Artifact** | Bytes or structured content identified by a digest. |
| **Subject** | An artifact that a record is about, qualified by role, representation type, and digest. |
| **Representation type** | An identifier that states what a subject digest covers, such as raw bytes, a canonical file manifest, or a defined tensor subset. Core-registered `rep:` types are defined in Section 4.2; other types are contract-namespaced. Digests of different representation types are not directly comparable. |
| **Claim** | The assertion under test, including its predicate, parameters, and optionally its asserter and source. A claim is not presumed true. |
| **Asserter** | The party that made the claim under test, identified by `claim.asserter` when known. The asserter can differ from every record issuer. |
| **Verifier** | The party that executed the assessment method and asserts a `run`. The verifier is identified by the run's `issuer`. |
| **Issuer** | The party that asserts a particular record. The run issuer and decision issuer can differ. An `issuer` member is only a claimed identity until a signature and trust policy authenticate it. |
| **Consumer / relying party** | The party that verifies records and decides whether to rely on them. |
| **Method** | The code or procedure that produced a run, identified by id, version, and implementation digest. |
| **Run** | A record of kind `run`: method, inputs, execution status, coverage, and a typed observation result. |
| **Observation** | What a run established: its method, inputs, status, coverage, and `result.value`. An observation is not a policy verdict. |
| **Decision** | A record of kind `decision`: a claim, references to observations, an assessment policy, and a policy outcome. |
| **Outcome** | The core policy judgment in a decision: `satisfied`, `contradicted`, or `inconclusive`. |
| **Result type** | A URI, with a major version, that identifies the semantics of a `result.value` for a particular record kind. It is not a schema URI. |
| **Result schema** | An optional JSON Schema artifact that validates `result.value`. Its `$id`, version, and digest are distinct from the result type. |
| **Assessment contract / profile** | A separately versioned and digest-pinned set of rules for conducting and checking an assessment: allowed result types, required subjects and evidence, policy parameters, decision procedure, payload openness, and supersession and conflict scopes. |
| **Assessment policy** | The criteria and effective parameters used by a decision. This is distinct from the consumer's local trust policy. |
| **Trust policy** | Consumer-local configuration that identifies trusted issuers, keys, registries, contracts, policies, subject bindings, clocks, and freshness requirements. |
| **Registry** | A discovery index that maps result types and versions to schemas and compatible contracts. A registry is not, by itself, a trust root or a contract. |
| **Evidence** | An artifact or record referenced by digest and used as an input to an assessment. Evidence is distinct from the observation produced by the run. |
| **Current** | A lifecycle state of being active, unexpired, not superseded, and within the consumer's freshness policy. |
| **Must-understand assessment** | A consumer mode in which every feature that can affect the assessment MUST be locally understood. Unknown result types, contracts, schemas, or critical extensions produce `unsupported` and abstention. |
| **Unsupported** | A consumer processing status meaning that required semantics are not locally available or not implemented. It is not a decision outcome. |
| **Invalid** | A consumer processing status meaning that bytes, structure, digests, schema validation, signatures, or cross-record consistency failed. |
| **Inconclusive** | A valid decision outcome meaning that the policy does not justify either `satisfied` or `contradicted`. It is not a processing failure. |

## 2. Architectural model

### 2.1 Two record kinds

The envelope has exactly two record kinds:

- A **`run`** records an execution and its observation. It contains a typed `result` and a `run` member. It cannot contain a policy outcome.
- A **`decision`** records a policy judgment. It contains a typed `result`, a `claim`, one or more `observations` references, an assessment `policy`, and a `decision` member. It cannot contain a `run` member.

A run can exist without a decision. A decision MUST reference at least one run, even when that run says that no analysis was possible. A decision with an empty `observations` array is `invalid`; a decision that cannot cite a run cannot be formed. One run can support several decisions under different claims or policies, and one decision can cite several runs.

The decision issuer can differ from the run issuer. For example, a verifier can issue a run while a separate policy service issues the decision. A consumer MUST authenticate and authorize each issuer according to its trust policy.

### 2.2 Observation is separate from policy outcome

The run's `result.value` is the observation. The decision's `decision.outcome` is the policy outcome. A decision's `result.value` can carry contract-specific decision details, but it MUST NOT replace or redefine the core outcome.

This separation has three consequences:

- The same score can be `satisfied` under one policy and `inconclusive` under another.
- The same observation can support different claims only if the applicable contract says that the method and evidence are valid for those claims.
- `inconclusive` can mean either "the method looked and the policy could not decide" or "the method could not look." The run status and reason codes preserve that distinction.

A consumer MUST NOT infer a policy outcome from the presence of a record, a signature, a score, or a locator.

### 2.3 Result type, schema, contract, registry, and policy are different artifacts

| Artifact | Question answered | Identity and version |
|---|---|---|
| Result type | What does this payload mean? | URI with major version; exact `typeVersion` in the record. |
| Result schema | Is this payload structurally valid? | Optional `$id` URI with major version, exact schema version, and byte digest. |
| Assessment contract | What evidence and procedure are required, and how is an outcome determined? | Separate id URI with major version, exact version, and byte digest. |
| Registry | Where can a consumer discover schemas and contracts for a result type? | Registry format URI and version, plus a monotonic registry revision and content id. |
| Assessment policy | What criteria and parameters did this decision apply? | Policy id and version, byte or self-contained digest, and complete effective parameters. |

A result type URI is not a JSON Schema `$id`. A registry entry is not an assessment contract. A policy digest does not make a policy acceptable. These artifacts evolve independently and MUST NOT be collapsed into one version number.

### 2.4 Assessment contracts

An assessment contract, also called a profile, is a separate artifact identified by `contract.id`, `contract.version`, and `contract.digest`. It is not defined by a registry row. A registry can point to a contract, and a consumer can also use a trusted contract without any registry.

A contract `(id, version)` has exactly one canonical artifact. For the contracts accompanying this specification, that artifact is the machine-readable JSON contract artifact with media type `application/json`. Its digest is the digest of its exact bytes, and it is the resolution authority for every record and registry reference to the contract. A Markdown or other prose rendering of the same contract is informative documentation: it MUST NOT be the target of `contract.digest`, MUST NOT appear as a registry `ContractRef`, and MUST NOT override or supplement the canonical artifact's normative semantics. A prose rendering MAY be digest-pinned separately as evidence, but that digest is not a contract digest and does not identify a second contract.

If a contract has no machine-readable artifact, its single prose or declarative artifact is canonical and its media type describes those bytes. A publisher MUST NOT change the canonical artifact, media type, or bytes for an existing `(id, version)`, and MUST NOT publish two different canonical artifacts under one `(id, version)`. Records and registry entries that reference a contract MUST agree on `id`, `version`, `digest`, and `mediaType`. A consumer MUST NOT choose between competing artifacts for the same `(id, version)`; a disagreement is a resolution failure, not an opportunity to select the more permissive or more convenient bytes. A referenced artifact whose bytes or media type disagree with the reference is `invalid`; a canonical artifact that cannot be obtained is `unsupported`.

A contract MUST state, in a form its consumers can implement:

1. the run and decision result types, kinds, and versions it governs, and the allowed schema digests or an explicit schema-less mode;
2. required subject roles, representation types, and subject-binding rules;
3. allowed method ids, versions, and implementation digests, or the rules by which they are accepted;
4. required input and evidence roles, media types, authentication requirements, and currentness requirements;
5. observation requirements, including permitted run statuses, score units, calibration requirements, and coverage requirements;
6. supported claim predicates and claim-parameter rules;
7. the assessment-policy parameter schema, acceptable policy identities or digests, and any parameter bounds;
8. the decision procedure, including the treatment of null scores, missing calibration, partial coverage, `cannot_analyse`, and `out_of_scope`;
9. the decision result type and any consistency rules between `result.value`, the core `decision`, and the cited runs;
10. the supersession scope key and the conflict scope key, with any differences between them;
11. whether result payloads are open or closed and which extensions are permitted or critical;
12. whether reason-code vocabularies are open or closed; and
13. whether the decision procedure is deterministically recomputable by a consumer.

The canonical artifact is one byte stream. It MAY be a JSON contract document, a declarative rule document, or another media type. Its digest covers the complete canonical artifact bytes. The registry does not supply missing contract semantics.

A contract MUST NOT redefine the core meanings of `satisfied`, `contradicted`, or `inconclusive`; it refines the conditions under which they apply. It MUST NOT make a reason code change an outcome. It MUST NOT require runtime network access. A contract that requires a decisive outcome to be recomputable MUST provide a deterministic procedure and all outcome-determining inputs.

### 2.5 Accompanying assessment contracts

Six assessment contracts are planned to accompany this core. Each is a separate artifact with its own identifier, version, digest, result types, and payload schemas. This specification does not define their payloads, claim predicates, or decision procedures; a contract supplies those under Section 2.4.

| Contract | Assessment it governs |
|---|---|
| Lineage | Weight-level or artifact-level comparison of a candidate against declared base or reference artifacts, including calibrated similarity or likelihood-ratio results. |
| Licence | Declared licence obligations and compatibility against observed licence evidence for a component. |
| CVE | Vulnerability applicability for a component, including affected-version and reachability evidence. |
| MCP | Tool and Model Context Protocol server review, including declared capabilities and observed behaviour. |
| Skills | Agent skill or harness review, including declared permissions and observed behaviour. |
| Benchmark | Evaluation runs that report metrics for a model or system against a defined benchmark. |

The core envelope, result resolution, lifecycle, and verification rules apply to all six contracts. A consumer that does not implement a contract returns `unsupported` for its records; it does not treat them as a negative assessment. The Markdown files that accompany this specification are informative renderings of those contracts; the canonical artifacts are the machine-readable JSON contract artifacts identified under Section 2.4.

## 3. Record envelope

### 3.1 Media type and envelope version

The proposed media type for a record is:

```text
application/vnd.aibom.assessment-record+json
```

The envelope major identifier is `urn:aibom:assessment-record:1`. The record also carries `envelopeVersion`, initially `"1.0"`. The major part of `envelopeVersion` MUST match the final major component of the `envelope` URI.

The `envelope` URI identifies the envelope schema family. A consumer uses its local envelope schema; the record does not fetch one.

### 3.2 Top-level shape

A record has the following logical shape. Members marked "iff" are REQUIRED when the stated condition holds and MUST be absent otherwise.

```mermaid
erDiagram
    RECORD ||--o| RUN : "iff kind is run"
    RECORD ||--o| DECISION : "iff kind is decision"
    RECORD ||--|{ SUBJECT : carries
    RECORD ||--o| CONTRACTREF : references
    RECORD ||--|| RESULT : contains
    RECORD ||--o{ EVIDENCEREF : cites
    DECISION ||--|{ OBSERVATION_REF : "observations"
    OBSERVATION_REF }|--|| RECORD : "must cite a run"
    RUN ||--|| METHOD : identifies
    RUN ||--o{ RESOURCE_REF : "inputs"
    DECISION ||--|| CLAIM : evaluates
    DECISION ||--|| POLICY : applies
    RESULT ||--o| SCHEMA : "validates value"
    RESULT_VALUE ||--o| CALIBRATION : "lineage profile"
    CALIBRATION ||--o{ CALIBRATIONREF : "null, fit, domain"
    RECORD {
        string envelope
        string envelopeVersion
        string id
        string kind
        string issuer
        string issuedAt
    }
    RUN {
        string status
        string startedAt
        string endedAt
    }
    DECISION {
        string outcome
        string reasons
        string coverage
    }
    CLAIM {
        string predicate
        string parameters
        string asserter
    }
    POLICY {
        string id
        string version
        string digest
        string parameters
    }
    SUBJECT {
        string role
        string type
        string digest
        string locator
    }
    CONTRACTREF {
        string id
        string version
        string digest
        string mediaType
    }
    RESULT {
        string type
        string typeVersion
        string value
    }
    CALIBRATION {
        string status
        string digest
    }
    OBSERVATION_REF {
        string id
        string digest
    }
```

Two record kinds share one closed envelope. References are digest-pinned, never name-based. A decision cites at least one run through `observations`; a run stands alone as a verified observation.

```text
Record = {
  "envelope":         URI,                  // REQUIRED
  "envelopeVersion":  Version,              // REQUIRED
  "id":              RecordId,             // REQUIRED
  "kind":            "run" | "decision",   // REQUIRED
  "issuer":          URI,                  // REQUIRED
  "issuedAt":        DateTime,             // REQUIRED
  "lifecycle":       Lifecycle,            // REQUIRED
  "subjects":        [Subject, ...],       // REQUIRED, at least one
  "contract":        ContractRef,          // decision: REQUIRED; run: OPTIONAL
  "result":          Result,               // REQUIRED
  "run":             Run,                  // iff kind = "run"
  "claim":           Claim,                // iff kind = "decision"
  "observations":    [RecordRef, ...],     // iff decision; at least one
  "policy":          Policy,               // iff kind = "decision"
  "decision":        Decision,             // iff kind = "decision"
  "evidence":        [EvidenceRef, ...],   // OPTIONAL
  "extensions":      Extensions            // OPTIONAL
}
```

The envelope is closed: a record MUST NOT contain top-level members other than those listed above. Standardized members added in a later minor envelope version are handled by the version rule in Section 7. Vendor-specific or experimental additions MUST use `extensions`.

Every object defined as part of the envelope is closed unless this specification explicitly makes it open. In particular, unknown members in `lifecycle`, `run`, `decision`, `claim`, `policy`, `method`, subjects, references, and coverage are `invalid`. `result.value`, `claim.parameters`, `policy.parameters`, and extension `value` are the open payload-bearing positions; their contents are governed by the applicable result schema, contract, policy, or extension specification.

`id` is the content address of the record. To compute it, remove only the top-level `id` member, canonicalize the remaining JSON value with RFC 8785, hash those octets with the algorithm named by the `id` prefix, and encode the result as `ALG + ":" + HEX`. The `id` member is REQUIRED even though it is omitted from its own computation. Signatures are not part of this computation because they are carried outside the record.

`issuer` is the URI of the party asserting the record. `issuedAt` is the issuer's claimed issuance time. Neither is self-authenticating.

### 3.3 Result object

Every record contains:

```text
Result = {
  "type":        URI,          // REQUIRED, result-type URI with major version
  "typeVersion": Version,      // REQUIRED, exact result-type version
  "schema":      SchemaRef,    // OPTIONAL
  "value":       object        // REQUIRED, typed result payload
}

SchemaRef = {
  "uri":     URI,              // REQUIRED, JSON Schema $id, major-versioned
  "version": Version,          // REQUIRED, exact schema version
  "digest":  Digest            // REQUIRED, digest of the schema bytes
}
```

For a `run`, `result.value` is the observation. For a `decision`, it is contract-specific decision detail. The authoritative outcome remains `decision.outcome`.

`typeVersion.major` MUST match the major component of `result.type`. `schema.version.major` MUST match the major component of `schema.uri`.

The schema, when present, validates only `result.value`, not the envelope. It MUST be JSON Schema draft 2020-12. The parsed schema's `$id` MUST equal `schema.uri`. `schema.digest` is computed over the exact schema document bytes. The schema version is carried in the reference; it is not inferred from `$id`.

If `schema` is absent, a pinned registry entry or trusted contract can supply the schema. If no schema is available, the result is schema-less. A schema-less result is readable, but a must-understand assessment can accept it only when the applicable contract explicitly defines its semantics and permits schema-less validation.

A result type is registered for a record kind. A type registered only for `run` MUST NOT appear in a `decision`, and vice versa.

### 3.4 Run member

```text
Run = {
  "status":    "completed" | "cannot_analyse" | "out_of_scope", // REQUIRED
  "method":    Method,              // REQUIRED
  "inputs":    [ResourceRef, ...],  // OPTIONAL
  "startedAt": DateTime,            // OPTIONAL
  "endedAt":   DateTime,            // OPTIONAL
  "coverage":  Coverage,            // OPTIONAL
  "reasons":   [Token, ...]         // CONDITIONAL
}

Method = {
  "id":        URI,                 // REQUIRED
  "version":   string,              // REQUIRED, nonempty
  "digest":    Digest,              // REQUIRED, implementation artifact digest
  "uri":       URI,                 // OPTIONAL, locator
  "mediaType": string               // OPTIONAL
}
```

`completed` means that the method finished and produced the typed result. The result can still contain a null score. `cannot_analyse` means that the method could not produce a usable observation, for example because a probe or input was unavailable. `out_of_scope` means that the method or contract determined that the subject is outside the assessment's domain. `cannot_analyse` and `out_of_scope` runs MUST carry at least one reason. `completed` runs MAY carry reasons.

A failed or refused attempt is representable as a run; it is not an impossible record. A failed attempt does not require a score, inputs, or coverage: the envelope requires the typed `result` object, at least one subject, and the run member's method and status, and `cannot_analyse` and `out_of_scope` runs carry reasons. Attempt metadata, such as the attempted endpoint or source, attempt time, and failure reason, belongs in `result.value` under the contract's failure schema. A contract that requires a failed attempt MUST define that failure shape and MUST NOT require digest-bearing artifacts that do not exist when the attempt fails. If the method identity itself is unknown, the contract MUST either define an explicit unknown-method representation or state that the attempt cannot produce a conformant run; it MUST NOT invent a method id, version, or digest. A run with no inputs beyond its subjects omits `inputs`; a run that could not obtain an input MUST NOT invent a digest for it.

`method.digest` identifies the implementation artifact or a method-defined implementation manifest. It is an assertion unless the consumer reproduces it, possesses the bytes, or trusts an attestation about it. `method.id` and `method.version` identify method semantics; they do not prove which code ran.

A method version is publisher-defined. There is no global method registry and no cross-vendor ordering of method versions. The contract states how a method version and implementation digest are authorized.

`inputs` lists artifacts read or compared by the method. It is not a claim. A run with no inputs beyond its subjects omits the member. A contract can require particular input roles.

If both timestamps are present, `startedAt` MUST NOT be later than `endedAt`. Timestamps are issuer assertions unless a trusted timestamping mechanism is used.

### 3.5 Decision member

```mermaid
stateDiagram-v2
    direction TB
    state "decision.outcome (asserted in the record)" as Outcome {
        satisfied
        contradicted
        inconclusive
    }
    [*] --> Outcome : producer signs decision
    Outcome --> Verify : consumer applies Section 8
    Verify : binding, trust, semantics, evidence, lifecycle
    Verify --> accepted : every required check passes
    Verify --> unsupported : unknown semantics
    Verify --> invalid : bad structure or digest
    Verify --> untrusted : not authorized
    Verify --> unbound : wrong subject
    Verify --> indeterminate : missing inputs
    Verify --> stale : expired or superseded
    Verify --> conflict : opposite outcomes in scope
    accepted --> pass : satisfied
    accepted --> fail : contradicted
    accepted --> hold : inconclusive
    unsupported --> hold
    invalid --> hold
    untrusted --> hold
    unbound --> hold
    indeterminate --> hold
    stale --> hold
    conflict --> hold
    pass --> [*]
    fail --> [*]
    hold --> [*] : abstain
```

The outcome/status lattice: three producer outcomes asserted in the record, the eight consumer statuses computed by verification, and the Section 8.3 gate mapping to `pass`/`fail`/`hold`.

```text
Decision = {
  "outcome":  "satisfied" | "contradicted" | "inconclusive", // REQUIRED
  "reasons":  [Token, ...],       // REQUIRED for inconclusive; otherwise OPTIONAL
  "coverage": Coverage            // OPTIONAL
}
```

`satisfied` means that the claim is supported under the stated policy. `contradicted` means that the claim is refuted under the stated policy. `inconclusive` means that neither judgment is justified. These are claim-relative and policy-relative outcomes, not statements of absolute truth.

A decisive outcome (`satisfied` or `contradicted`) requires all contract conditions for decisive evidence. An `inconclusive` decision can cite a completed run with an in-band score, a completed run with missing calibration, a `cannot_analyse` run, or an `out_of_scope` run. The run and decision reasons distinguish these cases.

`inconclusive` is a valid signed outcome. `accepted`, `unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` are consumer processing statuses and MUST NOT be written as decision outcomes.

### 3.6 Claim, observations, and policy references

```text
Claim = {
  "id":         string,           // OPTIONAL, local identifier
  "predicate":  URI,              // REQUIRED
  "asserter":   URI,              // OPTIONAL
  "parameters": object,           // OPTIONAL
  "source":     EvidenceRef       // OPTIONAL
}
```

`claim.predicate` is a URI identifying the predicate semantics. It is not a human-readable source label. Source labels, declared relation terms, and other source-vocabulary spellings belong in `claim.parameters`, preserved as asserted. A contract MAY define a claim-mode parameter in `claim.parameters` (for example `mode: "descent"`) to identify the epistemic mode of the claim its decision procedure evaluates; the complete effective value of that parameter MUST be present when the contract requires it. `claim.id` remains an optional local identifier and MUST NOT substitute for the required URI `claim.predicate`. A contract that defines a claim-mode parameter MUST require that parameter when the mode affects the outcome; it MUST NOT rely on a local `claim.id` as a hidden substitute.

`claim.parameters` contains the complete effective claim parameters. A consumer MUST NOT depend on hidden, out-of-record defaults. If `source` is present, it identifies evidence of the claim. A signature on that source is needed before the source authenticates the asserter's statement; the decision issuer's signature alone does not prove authorship by `claim.asserter`.

`observations` is an array of `RecordRef` values. Every referenced record MUST be a `run`. The references identify the observations on which the decision relies. A decision MUST contain at least one `observations` entry. A decision that references an unavailable run remains readable, but a must-understand consumer returns `indeterminate` rather than accepting its outcome.

The observation reference establishes reliance, not duplication. A decision MUST NOT carry an independent copy of an observation's score as though it were the observation. Contract-specific decision detail belongs in the decision's `result.value`; the measured evidence belongs to the cited run.

A contract MAY permit a decision's `result.value` to repeat a measured value or calibration state as derived readback. When it does, the contract MUST require the repeated value to equal the cited run's corresponding value, or the contract-defined aggregation when several runs are cited. A mismatch is `invalid`; the copy MUST NOT substitute for an unresolved run.

```text
Policy = {
  "id":         URI,              // REQUIRED, policy identity
  "uri":        URI,              // OPTIONAL, policy-document locator
  "version":    string,           // REQUIRED, nonempty
  "digest":     Digest,           // REQUIRED
  "parameters": object,           // REQUIRED, complete effective parameters
  "mediaType":  string            // OPTIONAL
}
```

`policy.parameters` MUST contain every parameter that can affect the outcome, including materialized defaults. The parameters are covered by the record id and signature. Every `policy.digest` is over exact octets: either the external policy-document bytes or the self-contained canonical form defined below.

If `policy.uri` is present, `policy.digest` is the digest of the exact policy-document bytes resolved for that URI. There is one external-policy rule: hash the document bytes as they are, with no parsing, normalization, or re-serialization. If a contract requires the policy document to be in RFC 8785 canonical form, the document bytes themselves MUST be that canonical form; the digest is still over those exact bytes. A digest of a separately constructed canonical policy object is not a substitute for the document-byte digest. If `policy.uri` is absent, the policy is self-contained: its digest is computed, using the algorithm named by `policy.digest.alg`, over the RFC 8785 canonical JSON of exactly:

```json
{"id": "<policy.id>", "version": "<policy.version>", "parameters": {}}
```

with the actual `parameters` value substituted. The `digest` and `mediaType` members are not part of this canonical object. This makes a simple threshold policy verifiable offline. It does not make the policy trusted or appropriate.

A contract defines whether policy parameters must also appear in an external policy document and how the two are reconciled. A mismatch is `invalid`. A consumer MUST NOT accept a policy merely because its digest is internally consistent; the trust policy MUST authorize the policy identity, digest, or parameter bounds.

### 3.7 Coverage and reasons

```text
Coverage = {
  "examined": uint,
  "total":    uint | null,
  "unit":     Token
}
```

If `total` is not null, `examined` MUST be less than or equal to `total`. A null `total` means that the population size is unknown. Coverage is meaningful only with its `unit` and the contract that defines the population.

The run is the authority for coverage. A decision MAY copy coverage for standalone readback, but a must-understand consumer still resolves the cited runs. If a decision cites one run and carries coverage, the values MUST match. If it cites several runs, the contract MUST define the aggregation; without such a rule, decision coverage MUST be omitted. A mismatch is `invalid`.

Reasons are open tokens unless a contract closes the vocabulary. A reason explains a run status or a decision outcome. A reason MUST NOT change the outcome. An unknown reason in an open vocabulary is carried as written and ignored for decision logic. An unknown reason in a contract-closed vocabulary is `invalid` or `unsupported` as the contract specifies.

### 3.8 Extensions and strictness

```text
Extensions = {
  "<absolute extension URI>": {
    "critical": boolean,
    "value":    any JSON value
  },
  ...
}
```

`extensions` is the only envelope extension point. Each extension URI identifies the extension's specification. The extension object is closed: `critical` and `value` are REQUIRED and no other members are allowed.

An extension MUST NOT change the meaning of a core member, the record-id algorithm, or the core outcome semantics. Such a change requires a new envelope major, result type, or contract, as applicable.

For an unknown extension:

- if `critical` is `false`, a consumer MUST preserve the extension when forwarding the record and MUST ignore it for assessment logic;
- if `critical` is `true`, a must-understand consumer MUST return `unsupported` and abstain.

A consumer that recognizes an extension but finds its value invalid returns `invalid`. A consumer MUST NOT silently treat a critical extension as noncritical. An unknown noncritical extension MUST NOT change resolution or outcome logic, but its presence is covered by the record id and signature.

Payload extensions are governed by the result schema and contract, not by the envelope's `extensions` member. Section 7.5 defines open and closed payload rules.

## 4. Subjects, references, evidence, and lifecycle

### 4.1 Digest and subject

```text
Subject = {
  "role":      Token,             // REQUIRED
  "type":      string,            // REQUIRED, representation type
  "digest":    Digest,            // REQUIRED
  "locator":   URI,               // OPTIONAL
  "mediaType": string             // OPTIONAL
}
```

`role` identifies the subject's function in the assessment, such as `tested`. It is a contract-scoped token. There is no subject `kind` member: subjects carry no component-category label, because the representation type plus the contract that assesses it state what the digest covers, and in-toto's digest-bound subjects work without one.

`type` is REQUIRED because a digest has no useful meaning without the representation it covers. A subject with only a locator is not a bound subject in version 1. Multiple representations are expressed as repeated subject entries, each with its own type and digest.

A record's `subjects` array MUST NOT contain two entries with the same `role`, `type`, and `digest`. Repetition is for distinct roles or representations, not duplicate claims of the same subject.

A consumer MUST NOT compare digests across different representation types as though they were the same value, except when Section 4.2 establishes that the types have identical constructions. If a BOM carries one representation and a record carries another, a contract-defined binding rule or a separately verified binding record is required.

`locator` and `ResourceRef.uri` are URI strings. Object-valued locators used by earlier record-pack drafts are superseded and are `invalid` in version 1. A contract that needs structured location data, such as a repository, revision, or path within an artifact, MUST carry it in a contract-defined extension or in a separately digest-bound artifact; it MUST NOT make `locator` or `ResourceRef.uri` an object.

### 4.2 Representation registry

This subsection is the normative registry for core representation types. A representation type is one of:

- a core-registered token of the form `rep:<name>` defined in this specification (`rep:manifest` and `rep:oms-root` in version 1); or
- a contract-namespaced URI, which SHOULD contain the governing contract's namespace and MUST NOT use the `rep:` scheme.

A contract MUST NOT assign private semantics to a `rep:` token. A contract that uses a core-registered token MUST use exactly the construction defined here. A contract that needs a different construction MUST use a contract-namespaced URI. A reference to `rep:manifest` in any contract is a reference to the construction below, not to a deployment-local profile. Every representation type other than the core-registered tokens is contract-namespaced, including tensor-subset and method-specific representations. `rep:tensor-subset` is not a core-registered token; a contract that needs it MUST use a contract-namespaced URI such as `urn:aibom:rep:tensor-subset` and define its normalization, byte encoding, and subset membership. Two such digests are comparable only when those definitions are identical.

`rep:oms-root` identifies an OpenSSF Model Signing root digest as defined in Section 9.5. Its construction is the OMS root construction, not the `rep:manifest` construction, and the two MUST NOT be compared.

`rep:manifest` identifies a file set. Its digest is computed as follows:

1. Enumerate the regular files in the artifact, using paths relative to the artifact root. Paths MUST be unique, nonempty, relative, and use `/` as the separator, with no empty, `.`, or `..` segments and no leading or trailing `/`; directory entries and symbolic links are not included.
2. For each file, compute the lowercase hexadecimal SHA-256 digest of its exact bytes and form the object `{"path": "<relative path>", "sha256": "<file digest>"}` with exactly those two members.
3. Sort the entry objects by `path` in ascending UTF-8 byte order, with no Unicode normalization.
4. Canonicalize the resulting JSON array with RFC 8785 and compute its SHA-256 digest.

The resulting `Digest` has `alg` `sha256` and the lowercase hexadecimal value computed in step 4.

The same construction applies to a model directory, an unpacked archive, or any other file-set artifact. A contract MAY define how the artifact root is located, but it MUST NOT filter the file set or change the entry shape, sort order, canonicalization, or digest algorithm. A contract that needs a subset or a different entry construction MUST use a contract-namespaced type; it MUST NOT call that type `rep:manifest`.

Two digests are comparable across contracts only when their representation type and construction are identical. Equal digest values under different representation types, or under different constructions that share a token, establish nothing. A consumer MUST NOT compare a `rep:manifest` digest with a `rep:oms-root` digest, a raw-file digest, or a contract-defined tensor-subset digest. A contract-namespaced representation type MAY normatively reference the `rep:manifest` construction; only in that case, and only when the bytes are constructed identically, is its digest comparable to `rep:manifest`.

### 4.3 Resource and record references

```text
ResourceRef = {
  "role":      Token,             // OPTIONAL
  "type":      string,            // REQUIRED, representation type
  "uri":       URI,               // OPTIONAL, locator
  "digest":    Digest,            // REQUIRED
  "mediaType": string             // OPTIONAL
}

RecordRef = {
  "id":        RecordId,          // REQUIRED
  "uri":       URI,               // OPTIONAL, locator
  "mediaType": string             // REQUIRED
}
```

A `ResourceRef` identifies an artifact by digest. Its `uri` is only a locator. For a `RecordRef`, `mediaType` MUST be the assessment-record media type, and `id` is the referenced record's content-addressed identity. If `uri` is a record URN, it MUST agree with `id`.

`RecordRef` has no separate digest member because the id already carries the canonical record-content digest. A consumer that retrieves a record by a content-addressed URI MUST still recompute its id.

### 4.4 Evidence references

```text
EvidenceRef = {
  "role":      Token,             // OPTIONAL
  "uri":       URI,               // REQUIRED, locator or URN
  "digest":    Digest,            // REQUIRED
  "mediaType": string,            // REQUIRED
  "recordId":  RecordId           // CONDITIONAL
}
```

For evidence that is not an assessment record, `digest` covers the exact target octets and `recordId` MUST be absent. For evidence whose media type is the assessment-record media type, `recordId` is REQUIRED, `digest` is the same RFC 8785 canonical body digest that the record id commits to, with the record's `id` member omitted from the canonicalized value, and `digest.alg + ":" + digest.value` MUST equal `recordId`. If such evidence uses a record URN as its `uri`, that URN MUST also agree with `recordId`.

A URI can be a URN, so evidence need not have a network location. The digest is still REQUIRED. A consumer resolves the URI in its local artifact store or through a separately provisioned cache. It MUST NOT fetch the URI during verification.

Evidence digest verification establishes byte integrity only. It does not establish that the evidence is relevant, truthful, complete, or independently produced. A contract states which evidence must also be signed, current, or issued by an authorized party.

A `supersession scope` identifies the series within which a record can be replaced. For a decision, that scope MUST include the issuer, contract id and digest, claim predicate and parameters, policy id and digest, and bound subject roles, representation types, and digests. For a run, it MUST include the issuer, result-type URI and version, subject roles, representation types and digests, contract reference when present, method id, version and digest, and input roles, representation types and digests.

Scope members are contract-defined projections of record members. A projection selects named members from `result.value`, `decision.result.value`, `claim.parameters`, `policy.parameters`, `run`, or another record member and gives them a canonical scope encoding. Only the following are excluded from every scope:

- the wholesale `result.value` object, as opposed to named members projected from it;
- `decision.outcome`;
- the record id; and
- timestamps and lifecycle state, including `issuedAt`, `lifecycle.state`, `expiresAt`, and `supersedes`.

A projection MUST state which members it selects and how absent or null values are represented. A contract MUST NOT put an entire `result.value` into a scope merely by wrapping it in another object.

For example, a contract can define a canonical decision-scope projection as:

```json
{
  "subject": {"role": "tested", "type": "rep:manifest", "digest": {"alg": "sha256", "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
  "claim": {"predicate": "urn:example:lineage:descendantOf", "parameters": {"mode": "descent"}},
  "decisionValue": {
    "relation": "descent",
    "transformationClass": "training_descent"
  },
  "method": {"id": "urn:example:method:compare", "version": "2.0", "digest": {"alg": "sha256", "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}
}
```

Here `decisionValue.relation` and `decisionValue.transformationClass` are permitted projections of `decision.result.value`; the whole `decision.result.value` is not. Two scopes are equal only when their complete canonical projections are equal.

Thus a corrected decision can supersede an earlier decision that cites a different run, while a different claim, policy, subject, or method starts a different series.

A `conflict scope` identifies decisions that cannot both stand when their decisive outcomes are opposite. It can differ from the supersession scope: conflict can be cross-issuer when the contract says so, and it can exclude a particular run instance so that independent reruns of the same method and evidence are compared. It is subject to the same projection rules and the same exclusions as a supersession scope.

### 4.5 Lifecycle

```text
Lifecycle = {
  "state":      "active" | "withdrawn", // REQUIRED
  "expiresAt":  DateTime,               // OPTIONAL
  "supersedes": [RecordId, ...]         // OPTIONAL, at least one if present
}
```

If `expiresAt` is present, it MUST be later than `issuedAt`. `supersedes` entries MUST be unique and MUST NOT include the record's own id.

A record is **current at time T** when:

1. `issuedAt` is not in the future beyond the consumer's permitted clock skew;
2. `lifecycle.state` is `active`;
3. `expiresAt` is absent or T is earlier than `expiresAt`;
4. no structurally valid, authenticated record from the same issuer and with the same kind and supersession scope in the supplied record set lists the record's id in `supersedes`; and
5. the consumer's trust policy does not impose a shorter maximum age or another freshness requirement.

A `withdrawn` record is a retraction, not a negative assessment. It is never current. To withdraw record R, the same issuer creates a new record R' with `lifecycle.state = "withdrawn"`, `supersedes` containing R's id, and the same kind and supersession scope. The rest of R' SHOULD reproduce R, apart from issuance metadata and any members the envelope requires to change. R' remains valid history and is not itself a verdict; a consumer MUST ignore any decision outcome in a withdrawn record.

An active record can supersede an older record to publish a correction. The new record MUST have the same issuer, kind, and supersession scope. A record cannot supersede a record from another issuer.

Supersession is permanent. If the superseding record later expires, is superseded, or is withdrawn, the older record does not become current again. A withdrawal therefore does not revive the record it retracts.

Expiry and supersession affect currency, not historical existence. A superseded or expired run can remain admissible as historical evidence if the contract and trust policy allow it. A decision offered as a current verdict MUST be current; a superseded decision can still be cited as history if the contract allows it.

A withdrawn run MUST NOT support a decisive outcome. More generally, a withdrawn record used as evidence MUST NOT support a decisive outcome unless both the contract and the trust policy explicitly permit historical use of that withdrawn record, and never when the withdrawal retracts the assertion on which the decision relies. The stricter run rule applies even when historical use is permitted for other evidence. A consumer MUST check the lifecycle of every record it relies on, not only runs; "as applicable" does not permit ignoring a known withdrawal. A withdrawal does not turn the assertion into negative evidence; it removes the assertion as support.

### 4.6 Conflict

A contract's conflict scope MUST include the bound subject digests and representations, claim, contract identity and digest, assessment-policy identity and digest, and the observation, method, and input properties that the contract considers material. The contract MAY include the issuer. It is defined in addition to, not instead of, the supersession scope in Section 4.4.

Two current, authenticated decisions in the supplied record set conflict when they have the same scope and assert opposite decisive outcomes. An `inconclusive` decision does not conflict with another outcome. A consumer MUST return `conflict` and abstain for each member of a conflicting set. It MUST NOT choose the newest, highest-scoring, or locally preferred record. The issuer resolves a conflict by supersession or withdrawal, or the trust policy designates an authoritative issuer for the scope.

A consumer sees only the record set it was given. A snapshot cannot reveal a later withdrawal or a conflicting record held elsewhere. A trust policy that requires source freshness MUST obtain a complete, fresh record set in a provisioning step before verification.

## 5. Calibrated results and abstention

### 5.1 A contract-level calibrated-score shape

The core does not require every result to have a scalar score. A contract that uses calibrated scores SHOULD use the following shape inside `result.value`:

```text
CalibratedResult = {
  "score": {
    "value": Decimal | null,
    "unit":  Token
  },
  "calibration": {
    "status":           "valid" | "missing" | "out_of_domain",
    "digest":           Digest | null,
    "nullDistribution": EvidenceRef | null,
    "fit":              EvidenceRef | null,
    "domain":           EvidenceRef | null
  }
}
```

`nullDistribution` identifies the null-distribution artifact against which the score is calibrated. `fit` identifies the calibration-fit artifact. `domain` identifies the calibration domain, such as the transformation, recipe, or population the calibration covers. `digest` identifies the combined calibration state when the contract defines one. These references make calibration evidence inspectable and digest-bound. A contract MAY name the measured value `statistic` in a run and `score` in a decision; the requirements in this section apply to the contract-named member.

When `status` is `valid`, the contract MUST state which of `digest`, `nullDistribution`, `fit`, and `domain` are required. A contract that relies on calibration MUST require at least `digest`, `nullDistribution`, and `fit`; it MUST require `domain` when the calibration is domain-scoped. When status is `missing` or `out_of_domain`, the corresponding references MAY be null. A present reference MUST resolve and verify if the decision relies on it.

**Calibration population separation.** A calibrated comparison can involve three distinct populations: the null distribution, the background population used to derive or normalize it, and the gallery or reference set against which candidates are ranked. Reusing one artifact for two of these roles makes a coverage or ranking claim circular. The core owns this separation rule:

- a contract that uses `nullDistribution` and a gallery/reference-set input MUST require their digests to be distinct;
- a background population, when the method uses one, MUST be a distinct artifact from both the null distribution and the gallery/reference set, unless the contract defines the background as derived from one of them and states the derivation;
- a background defined as derived is not carried as independent evidence; the contract MUST require the derivation to be recomputable from the named null or gallery artifacts;
- every required null, background, and gallery reference MUST resolve and verify before a decisive calibrated outcome;
- a contract that delegates these requirements to a sibling calibration contract MUST name that contract and MUST require the calibrated result to reference the sibling artifact that carries them. A reference to an unstated "deployment profile" is not sufficient.

A contract that does not use calibration populations is not affected by this rule. The lineage contract's null, fit, and reference-set inputs are the core case: the lineage contract MUST reference this subsection and MUST require the `reference_set` input to be distinct from the `null` and `fit` inputs, MUST make all three resolvable for a decisive calibrated outcome, and MUST treat any background population as derived or separately distinct as above. A subject file manifest is not a calibration population merely because it lists files: null, background, and gallery/reference-set artifacts are identified by their own contract input roles and digests, and distinctness is evaluated on those artifacts, not on the subject manifest.

A null score means that no usable score exists. It does not mean zero, and it does not mean `contradicted`.

### 5.2 Calibrated-threshold decision procedure

This specification defines one reusable procedure identifier:

```text
urn:aibom:procedure:calibrated-threshold:1
```

A contract that selects this procedure MUST require policy parameters:

```json
{
  "acceptAt": "2",
  "rejectAt": "-2",
  "unit": "log10_lr"
}
```

`acceptAt`, `rejectAt`, and the score unit MUST use the same unit. `rejectAt` MUST be numerically less than `acceptAt`. The band from `rejectAt` to `acceptAt` is the abstention band.

For a decision using this procedure, the contract MUST identify how the cited run or runs yield the score and coverage. If more than one run is cited, the contract MUST define their aggregation before any decisive outcome is permitted.

1. If any run required for the decision is not `completed`, the selected score is null, required calibration is not `valid`, or required coverage is not met, the outcome MUST be `inconclusive`.
2. Otherwise, a score greater than or equal to `acceptAt` produces `satisfied`.
3. Otherwise, a score less than or equal to `rejectAt` produces `contradicted`.
4. Otherwise, the outcome MUST be `inconclusive`.

The endpoints are inclusive. The abstention band is the open interval between them. A score inside the band with full coverage means "the method looked and the policy could not decide." A `cannot_analyse` run means "the method could not look." Consumers MUST preserve that distinction through run status and reasons.

`contradicted` requires a usable score in the reject region and all contract conditions for decisive evidence. Missing evidence, missing calibration, an unavailable probe, and an unknown result type MUST NOT be converted into `contradicted`.

A contract MAY define a different decision procedure. The core requirement is that the procedure, its parameters, and its treatment of missing evidence are explicit and digest-pinned.

## 6. Result-type registry and offline resolution

### 6.1 Registry purpose and trust

A registry is a discovery index. It maps `(record kind, result type, result-type version)` to an optional result schema and optional compatible contracts. It does not define the semantics of a result type, replace a contract, or confer trust.

A consumer's trust policy MUST identify accepted registry ids or registry signing keys when a registry is used, and MAY impose a minimum revision. A registry entry is only as trustworthy as the registry snapshot and the artifacts it references. A malicious registry can point to a permissive schema or contract; consumers MUST still apply their trusted contract and policy constraints.

A registry is optional when a consumer already possesses a trusted contract that identifies the result types and schemas. In that mode, the contract is the resolution authority. If both a registry and a contract are used, their overlapping statements MUST agree; a conflict produces `unsupported` or `untrusted`, not a choice of the more permissive artifact.

### 6.2 Registry index format

The proposed registry media type is `application/vnd.aibom.result-registry+json`. Its format identifier is `urn:aibom:result-type-registry:1`, with an independent registry-format `version`.

```text
Registry = {
  "format":    URI,                  // REQUIRED
  "version":   Version,              // REQUIRED, registry-format version
  "revision":  uint,                 // REQUIRED, monotonically increasing
  "id":       RecordId,              // REQUIRED, content-addressed registry id
  "issuedAt":  DateTime,             // OPTIONAL
  "entries":   [RegistryEntry, ...], // REQUIRED, possibly empty
  "extensions": Extensions           // OPTIONAL
}

RegistryEntry = {
  "type":      URI,                  // REQUIRED, result-type URI
  "version":   Version,              // REQUIRED, exact result-type version
  "kind":      "run" | "decision",  // REQUIRED
  "status":    "active" | "deprecated" | "withdrawn", // REQUIRED
  "statusAt":  DateTime,             // REQUIRED unless status is active
  "schema":    SchemaRef,            // OPTIONAL
  "contracts": [ContractRef, ...]    // OPTIONAL, at least one if present
}

ContractRef = {
  "id":        URI,                  // REQUIRED, contract URI with major version
  "version":   Version,              // REQUIRED, exact contract version
  "digest":    Digest,               // REQUIRED, digest of canonical contract artifact bytes
  "mediaType": string                // REQUIRED, canonical artifact media type
}
```

Registry entries are sorted by `type` in ascending UTF-8 byte order, then by numeric major and minor `version`, then by `kind`. The tuple `(type, version, kind)` MUST be unique. Duplicate entries make the registry invalid.

The registry `id` is computed exactly like a record id, over the RFC 8785 canonical registry object with `id` omitted. A registry signature, if used, covers the canonical complete registry including `id` and is carried outside the registry document using the profile in Section 9.2.

`revision` increases monotonically and is never reused for different content. A consumer MUST NOT silently roll back to an older revision when its trust policy requires a minimum revision. Because verification is offline, a pinned snapshot can be stale; a trust policy that uses a registry MUST state acceptable revision or age bounds.

The registry and its entry, schema, and contract-reference objects are closed. Registry `extensions` use the same `critical`/`value` rules as envelope extensions. An unknown critical registry extension makes the registry `unsupported`; an unknown noncritical extension is preserved and ignored.

If `contracts` is present, it is the exhaustive set of contracts that the registry associates with that result-type version and kind. A record that names a contract outside the set is `unsupported` when this registry is the resolution authority. If `contracts` is absent, the registry supplies no contract information and the consumer's trust policy decides whether a separately pinned contract can be used.

An `active` entry is current. A `deprecated` entry remains usable, but a producer SHOULD NOT use it for new records after `statusAt`. A `withdrawn` entry MUST NOT be used for new records after `statusAt`; existing records remain readable and MAY be accepted under an explicitly historical trust policy. A consumer MUST NOT treat withdrawal of a type as proof that an old assessment was wrong.

**Status evaluation time.** Registry status is evaluated against the supplied registry snapshot, not against an asserted record time:

- In **current verification**, the consumer applies the status in the supplied snapshot at verification time. A `withdrawn` entry MUST NOT be used for a new record and MUST NOT support a decision in current verification. An existing record that relies on it can be accepted only in historical verification under an explicitly historical trust policy. A snapshot whose `statusAt` is later than the record's `issuedAt` is authoritative for current verification; a producer that needs validation independent of later registry changes MUST pin `result.schema` and the contract and retain the registry snapshot used. A status transition whose `statusAt` is later than the verification time is not yet effective: the consumer MUST use the prior status when the snapshot supplies it, and otherwise return `indeterminate` rather than apply the future status.
- In **historical verification**, the trust policy MUST state the historical evaluation time `T` and whether withdrawn entries are admissible at `T`. The consumer compares `statusAt` with `T`: an entry whose `statusAt` is at or before `T` is evaluated under the recorded status; an entry whose `statusAt` is later than `T` is evaluated using the status it had before that transition, which requires status history. If the snapshot carries no status history for a transition later than `T`, the consumer MUST NOT infer an earlier status. It MUST return `indeterminate` when the policy requires historical reconstruction; otherwise it MUST apply the recorded status as a conservative fallback.
- `issuedAt` is an issuer assertion and is not, by itself, the registry status evaluation time. A consumer MUST NOT use a record's `issuedAt` to escape a withdrawal in the supplied snapshot unless the trust policy explicitly selects historical verification and supplies the snapshot or status history needed to evaluate that time.

The same rule applies to contract and schema references selected from the registry: status is a property of the entry in the supplied snapshot, and a consumer MUST NOT silently substitute a different entry or revision to avoid it.

The registry `schema` is the default for a record that omits `result.schema`. Changing that default changes the registry content and therefore its id and revision. Verification always uses the supplied registry snapshot; a producer that needs validation to be independent of registry revision MUST pin `result.schema` in the record. Contract restrictions on schema digests still apply.

### 6.3 Offline resolution

Resolution takes as input the record kind, `result.type`, `result.typeVersion`, the optional `result.schema`, the optional `contract`, a trusted registry snapshot or trusted contract set, and local artifact stores. It proceeds as follows:

1. **Select the resolution authority.** If a registry is authoritative, find the exact `(kind, type, typeVersion)` tuple. If the type is absent, return `unsupported` with reason `unknown_result_type`. If the type exists but the exact version or kind is absent, return `unsupported` with reason `unknown_result_type_version` or `result_type_kind_mismatch`. If the trusted contract set is authoritative, find the contract that names the exact `(kind, type, typeVersion)` tuple; if none exists, return the corresponding `unsupported` reason. A consumer MUST NOT substitute a newer or older version, and MUST NOT use a registry entry to make an otherwise unknown result type understood.
2. **Check entry status.** When a registry entry was selected, apply the deprecation, withdrawal, and status-evaluation-time rules in Section 6.2 and the trust policy. Do not silently select another entry.
3. **Resolve the schema.**
   - If `result.schema` is present, locate those exact bytes by digest in the local schema store. Verify the digest, `$id`, major version, and JSON Schema dialect. If the bytes are unavailable, return `unsupported`; if they are present but inconsistent, return `invalid`. Do not fall back to a registry or contract schema.
   - If `result.schema` is absent and the selected registry entry or trusted contract names a schema, resolve that schema by digest under the same rules. If both name a schema, they MUST name the same digest; otherwise return `unsupported`.
   - If no schema is available, use the contract's schema-less rules if it has them. Otherwise return `unsupported` for a must-understand assessment.
4. **Resolve the contract.** For a decision, the record's `contract` is REQUIRED. For a run, resolve it when present. Resolve the canonical artifact required by Section 2.4; do not substitute a prose rendering or a different media type. Locate the exact contract bytes by digest, verify the digest and media type, and check that `id` and `version` agree with the reference and with each other. If the registry is authoritative and lists contracts, the record's contract MUST be in that list with the same `id`, `version`, `digest`, and `mediaType`. A missing required contract is `unsupported`; a digest or metadata mismatch is `invalid`.
5. **Check compatibility.** When a contract is present, it MUST permit the record kind, result type, exact result-type version, and selected schema digest or schema-less mode. For a decision, the contract is always required. A run without a contract can be accepted only when the trust policy permits contract-less observations and the selected registry or trusted contract set establishes the result type and schema; the decision contract that later cites the run MUST still accept the run's type, version, and schema or schema-less mode. If compatibility cannot be established, return `unsupported`.
6. **Validate the payload.** Validate `result.value` against the selected schema, if any, and then apply contract-specific payload rules. A schema violation is `invalid`. An unknown result type is not made acceptable by supplying a schema: its semantics remain unknown.

A record's explicit schema takes precedence over the registry schema for validation, but it does not override a trust policy or contract that restricts allowed schema digests. If the explicit schema is not allowed, the consumer returns `unsupported`; it MUST NOT silently validate with a different schema.

When `result.schema` is absent and resolution comes from a trusted contract set, the contract supplies the default schema or the schema-less rule. When a registry supplies the schema, the registry snapshot is part of the verification inputs. A verifier that must reproduce a historical validation result MUST retain the registry snapshot used at the time.

### 6.4 No runtime network fetch

Verification is offline. `result.type`, `schema.uri`, `contract.id`, `policy.uri`, `evidence.uri`, subject `locator`, and every other URI are identifiers or locators only. A consumer MUST NOT dereference HTTP, HTTPS, FTP, or any other URI scheme while resolving or verifying a record.

All required artifacts MUST come from the consumer's local stores or from a provisioning step that completed before verification. A provisioner MAY retrieve artifacts, but it MUST verify their digests before adding them to the local store. A verification run given the same records, artifacts, trust policy, and clock MUST produce the same result without network access.

Missing semantics, such as an unknown result type, schema, or contract, produce `unsupported`. Missing evidence, runs, or policy bytes produce `indeterminate`. Neither condition is a negative assessment.

### 6.5 Unknown types remain readable

The envelope schema requires `result.value` to be a JSON object but does not inspect its members. Consequently, a consumer can parse, display, store, and forward a record whose result type it does not implement. It can expose the raw payload, the claimed issuer, the subject digests, and the core outcome as **unverified** information.

A must-understand consumer MUST NOT accept such a record. It returns `unsupported` with a specific reason and the relying party abstains. In particular:

- an unknown result type or version produces `unsupported`;
- a known type with an unavailable required schema or contract produces `unsupported`;
- an unknown critical envelope extension produces `unsupported`; and
- an unknown payload member in a closed, known schema produces `invalid`, not `unsupported`.

A consumer MUST NOT convert any of these conditions into `contradicted`, `satisfied`, or a newly minted `inconclusive` decision. `inconclusive` is an outcome asserted by a valid decision under a known contract; `unsupported` is the consumer's own processing status.

## 7. Versioning and compatibility

### 7.1 Independent version axes

Four version axes evolve independently:

| Artifact | Major identifier | Exact version and bytes |
|---|---|---|
| Envelope | `envelope` URI, for example `urn:aibom:assessment-record:1` | `envelopeVersion`; the consumer's local envelope schema |
| Result type | `result.type` URI, for example `urn:aibom:result:lineage-run:1` | `result.typeVersion`; semantics and contract rules |
| Result schema | `schema.uri` / `$id`, for example `https://example.org/schemas/lineage-run/v1` | `schema.version` and `schema.digest` |
| Assessment contract | `contract.id`, for example `urn:aibom:contract:lineage:1` | `contract.version` and `contract.digest` |

Every `Version` in this specification has exactly two numeric components, `MAJOR.MINOR`; there is no patch component. A change that cannot be expressed as a new minor version requires a new major version and URI.

For envelope, result-type, result-schema, and contract URIs, the final URI component carries the major version: a URN ends in `:<major>`, and an HTTPS URI ends in `/<major>` or `/v<major>`. The exact `Version` major MUST match that component. This rule does not constrain policy URIs, whose versions are publisher-defined.

An envelope 1.0 record can carry result type 1.0 validated by schema 1.2 under contract 1.4. A change to one axis does not force a change to the others. Assessment-policy versions are a fifth, publisher-defined axis and are always pinned by the policy reference and digest.

### 7.2 Exact pins and monotonic minor versions

Records pin exact versions. Resolution never means "latest." A consumer that does not support the exact version returns `unsupported` rather than silently substituting another version.

Within a major version, minor versions MUST increase monotonically and MUST NOT be reused for different bytes. A minor version is backward compatible in the following sense:

- **Envelope minor:** every record valid under an earlier minor remains valid under the later minor. New members MUST be optional. A consumer that supports only an earlier minor returns `unsupported` for a record with a later `envelopeVersion`; it does not reject the record as malformed merely because it contains members introduced by that later minor. Once the record's minor is within the supported range, an unknown top-level member is `invalid`.
- **Result-type minor:** existing field meanings, score units, required inputs, and the meaning of absent or null values do not change. New payload information MUST be optional. A consumer that supports only an earlier minor returns `unsupported` for a later minor.
- **Schema minor:** the later schema accepts every payload accepted by the earlier schema of the same major. It MAY add optional properties or relax a constraint. It MUST NOT add a required property, remove an allowed property from a closed object, tighten a constraint, or change a type.
- **Contract minor:** every record conforming to the earlier contract remains conforming and receives the same outcome for the same inputs. New requirements MUST be optional. Adding required evidence, changing a threshold procedure, changing a scope key, or changing an outcome mapping requires a major version.

A change that violates these rules requires a new major URI. Major versions are distinct artifacts; there is no implicit migration.

Adding a new result type, schema, or contract does not change the envelope version. It changes the registry revision when the registry is updated.

### 7.3 Digest algorithms

Version 1 consumers MUST support `sha256` for record ids and digests. Additional digest algorithms MAY be introduced in a minor version. A consumer that encounters an unsupported algorithm returns `unsupported`; it MUST NOT treat the digest as valid. A record-id algorithm change is covered by the id's algorithm prefix and does not alter the canonicalization rule.

### 7.4 Closed high-assurance payloads

A contract that requires closed payloads MUST require schemas with `additionalProperties: false` on every closed object, or `unevaluatedProperties: false` where composition is used. All outcome-determining members MUST be required. External schema references MUST be bundled or resolved from digest-pinned local artifacts.

For a closed payload:

- an unknown member is `invalid`;
- an unknown member MUST NOT be ignored because it might change the outcome;
- extensions are permitted only where the schema and contract declare them; and
- the contract SHOULD enumerate allowed schema digests and critical payload extensions.

### 7.5 Open payloads and extensions

An open payload MAY allow additional members. A consumer MUST preserve them when forwarding and MUST ignore them for outcome logic unless the contract explicitly assigns them meaning. Openness does not make an unknown result type acceptable.

If a payload supports extensions, the contract SHOULD use the same `critical`/`value` convention as the envelope. An unknown critical payload extension produces `unsupported`; an unknown noncritical payload extension is preserved and ignored. A closed high-assurance payload can still have a declared extension point, but it cannot have undeclared members.

## 8. Consumer verification algorithm

### 8.1 Inputs and outputs

A consumer verifies a record using:

- the candidate record bytes;
- a local record set and artifact store;
- a pinned registry snapshot or trusted contract set;
- local envelope, result-schema, contract, and policy artifacts;
- a trust policy containing issuer-to-key authorizations, accepted registries, contracts, policies, methods, and parameter bounds;
- the expected subject digest and representation type, or a verified binding to them;
- a clock and freshness policy; and
- the decision scope for which the relying party needs an answer.

The output is a processing status, optional reasons, and, only for an `accepted` decision, the decision outcome. An `accepted` run has no decision outcome; it yields a verified observation for use by a contract.

| Status | Meaning |
|---|---|
| `accepted` | All required checks passed. For a decision, the outcome is `satisfied`, `contradicted`, or `inconclusive`; for a run, the result is a verified observation. |
| `invalid` | Structure, id, digest, schema, signature encoding, or cross-record consistency failed. |
| `unsupported` | A required envelope feature, result type/version, schema, contract, extension, or algorithm is not understood or locally unavailable. |
| `untrusted` | A signature, issuer, registry, contract, policy, or method is not authorized by the trust policy. |
| `unbound` | The record is not bound to the subject the relying party asked about. |
| `indeterminate` | Required evidence, runs, policy bytes, clock information, or other inputs are unavailable. |
| `stale` | The decision is expired, superseded, withdrawn, or outside the freshness policy. |
| `conflict` | Current decisions in the same scope assert opposite decisive outcomes. |

A consumer MAY short-circuit on the first failure and MAY choose a deterministic primary status when several apply. It MUST NOT return `accepted` unless every required check passes. Status names other than `accepted` are consumer-local and MUST NOT be written into a record as a new outcome.

### 8.2 Verification procedure

```mermaid
flowchart TD
    IN["candidate record bytes<br/>+ local stores + trust policy + clock"] --> P["1 parse safely<br/>reject duplicates, limits, wrong envelope"]
    P -->|"malformed"| INV["invalid"]
    P -->|"unknown major/minor"| UNS["unsupported"]
    P --> I["2 verify canonical identity<br/>RFC 8785 + hash == id"]
    I -->|"mismatch"| INV
    I --> A["3 authenticate issuer<br/>signature profile + trust policy"]
    A -->|"bad signature"| INV
    A -->|"unauthorized key"| UNT["untrusted"]
    A --> B["4 bind subject<br/>expected digest + representation type"]
    B -->|"digest mismatch"| INV
    B -->|"wrong subject"| UBD["unbound"]
    B -->|"unknown rep type"| UNS
    B --> S["5 resolve semantics<br/>exact type, schema, contract"]
    S -->|"unknown"| UNS
    S --> V["6 validate typed result<br/>result.value vs schema + contract rules"]
    V -->|"violation"| INV
    V --> Y["7 verify assessment policy<br/>id, version, digest, parameters"]
    Y -->|"mismatch"| INV
    Y -->|"missing bytes"| IND["indeterminate"]
    Y -->|"unauthorized"| UNT
    Y --> O["8 resolve observations and evidence<br/>verify every cited run"]
    O -->|"missing run"| IND
    O -->|"bad cited run"| INV
    O --> L["9 check lifecycle and conflict<br/>expiry, supersession, withdrawal, conflicts"]
    L -->|"expired or superseded"| STL["stale"]
    L -->|"opposite decisive outcomes"| CFL["conflict"]
    L --> W["10 verify outcome<br/>apply contract decision procedure"]
    W -->|"recompute mismatch"| INV
    W --> OK["11 return accepted + outcome"]
    OK --> G["gate mapping (Section 8.3)"]
```

The pipeline: parse, canonical id, issuer authentication, subject binding, semantics, schema, policy, observations, lifecycle, outcome, return. Failures short-circuit to a status; only `accepted` reaches the outcome and the Section 8.3 gate mapping.

The following steps define what MUST be established before an outcome is used. A consumer MAY perform independent steps in a different order, but it MUST NOT read a decision outcome as authoritative before the binding, trust, semantics, evidence, and lifecycle checks succeed.

1. **Parse safely.** Decode UTF-8 JSON and reject duplicate member names, trailing content, invalid JSON, and resource-limit violations. Determine the envelope major and minor. If the major is unknown, return `unsupported`. If the minor exceeds the supported minor, return `unsupported` before rejecting members introduced by that minor. Validate the closed envelope structure for the supported version.
2. **Verify canonical identity.** Require a supported record-id algorithm. Remove `id`, canonicalize the remaining object with RFC 8785, hash it with the named algorithm, and compare the result with `id`. A malformed id is `invalid`; an unsupported id algorithm is `unsupported`; a mismatch is `invalid`.
3. **Authenticate the issuer.** Verify the accompanying signature profile in Section 9.2 and map the authenticated key or identity to `issuer` through the trust policy. A malformed or cryptographically invalid signature is `invalid`. A cryptographically valid signature by a key not authorized for that issuer is `untrusted`. If no signature is present, the record is unauthenticated; it can proceed only in a mode that explicitly permits unauthenticated records. A must-understand high-assurance profile SHOULD require authentication. Check that the issuer is authorized for the record kind, contract, policy, and scope.
4. **Bind the subject.** For every subject role required by the contract, compare the expected digest and representation type with a `subjects` entry. A name, URI, tag, revision, or locator match is insufficient. If the consumer holds the artifact bytes, it MUST recompute the representation digest under Section 4.2 and compare it with the recorded digest; a mismatch is `invalid` for the record being verified, and the binding is not established. If the consumer does not hold the bytes, it MUST verify a separately verified binding record that binds the expected subject to the recorded representation type and digest, under the trust policy; a locator or an unverified assertion is not such a binding. If the representation type is unknown, return `unsupported` unless the trust policy explicitly permits opaque digest comparison. If the decision and its runs have incompatible subject bindings, return `unbound` or `invalid`. If the relying party has no expected digest, return `unbound`.
5. **Resolve semantics.** Apply Section 6.3 to resolve the exact result type and version, schema, and contract. Verify the contract's own id, version, digest, and media type. For a decision, verify that the contract permits the claim predicate, policy, decision result type, and observation result types. Unknown required semantics produce `unsupported`.
6. **Validate the typed result.** Validate `result.value` against the selected schema and contract rules. A violation is `invalid`. Do not attempt schema validation for an unknown type and then treat the result as understood.
7. **Verify the assessment policy.** Check `policy.id`, `version`, `digest`, and complete effective `parameters`. For an external policy, resolve the exact bytes locally and verify their digest. For a self-contained policy, recompute the canonical digest. Check that the contract accepts the policy and that the trust policy authorizes the policy identity, digest, or parameter bounds. A signer MUST NOT be able to authorize its own permissive policy merely by embedding it. Missing required policy bytes produce `indeterminate`; a mismatch produces `invalid`; an unauthorized policy produces `untrusted`.
8. **Resolve observations and evidence.** A decision MUST have at least one `observations` entry; an empty array is `invalid`. For each `observations` entry, locate the run, verify its envelope and id, authenticate its issuer as required, and check its kind, result type, contract, and subject binding. A missing run produces `indeterminate`; an invalid or untrusted run produces the corresponding failure. Resolve the cited run's exact result type, version, schema, and contract under Section 6.3, and require every cited run's `result.value` to validate against that exact resolved schema, when a schema is selected, and against the contract's payload rules, including any schema-less rules. Apply the subject-binding rule of step 4 to every subject role the contract requires of the cited run. A cited run whose `result.value` is schema-invalid or violates those payload rules is `invalid`; the decision MUST NOT be accepted. Do not treat a copied value in the decision as a substitute for this validation. Verify that the run status and result satisfy the decision contract. Resolve every evidence reference required by the contract, verify its digest and media type, and, for record evidence, verify the record id and applicable lifecycle rules. Missing evidence produces `indeterminate`; a digest mismatch produces `invalid`. Check coverage consistency and any calibration, null-distribution, fit, population-separation, and method requirements.
9. **Check lifecycle and conflict.** For a decision offered as a current verdict, require it to be current under Section 4.5. Return `stale` for expiry, supersession, withdrawal, or a freshness-policy failure. Apply the contract's rules to superseded or expired observations. Apply Section 4.5's withdrawn-evidence rule to every record relied upon, including non-run evidence: a withdrawn record MUST NOT support a decisive outcome unless both the contract and the trust policy explicitly permit historical use, and never when the withdrawal retracts the relied-upon assertion. Apply Section 6.2's status-evaluation-time rule to registry entries. Evaluate the supplied current decision set for conflicts under Section 4.6 and return `conflict` where applicable. Do not let an invalid or unauthenticated record supersede another record.
10. **Verify the outcome.** Apply the contract's decision procedure to the verified observation values, claim, policy parameters, and coverage. If the contract requires deterministic recomputation, the computed outcome MUST equal `decision.outcome`; a mismatch is `invalid`. If the procedure is not recomputable, the trust policy MAY accept the outcome as an assertion by the authorized decision issuer, but the assurance is then issuer trust rather than independent verification. Verify any contract-specific consistency rules for the decision's `result.value`. Reasons never alter the outcome.
11. **Return.** Return `accepted` with the outcome and the verified record id. The relying party applies Section 8.3.

A failure while parsing one artifact or record MUST be contained to that artifact or record. It MUST NOT abort processing of unrelated records. Producer-side parser surprises map to `cannot_analyse` with a reason; consumer-side surprises map to `invalid`, `unsupported`, or `indeterminate` as appropriate.

### 8.3 Gate mapping

The default relying-party mapping is:

| Consumer result | Gate action |
|---|---|
| `accepted` + `satisfied` | `pass` |
| `accepted` + `contradicted` | `fail` |
| `accepted` + `inconclusive` | `hold` |
| `invalid`, `unsupported`, `untrusted`, `unbound`, `indeterminate`, `stale`, or `conflict` | `hold` |

`abstain` is the umbrella term for every non-pass/non-fail result. A deployment MAY choose a more conservative action, such as holding a `contradicted` result for manual review, but it MUST NOT map any non-`accepted` status or any `inconclusive` outcome to `pass`. It MUST NOT map `unsupported` to `fail` as though it were negative evidence.

## 9. Trust boundaries and signatures

### 9.1 Trust boundaries

The following boundaries are distinct:

| Boundary | What the consumer relies on it for | What it does not establish by itself |
|---|---|---|
| Artifact bytes and digest | Integrity of the bytes or representation | Authenticity, relevance, safety, or truth |
| Run issuer / verifier | An assertion that the method produced the observation | Correct execution, independent operation, or claim truth |
| Decision issuer | An assertion of the policy outcome | A valid observation, an appropriate policy, or independence from the asserter |
| Claim asserter | The source of the claim under test | That the claim is true or that the asserter signed the record |
| Registry publisher | Discovery metadata for types, schemas, and contracts | That a listed type or contract is acceptable |
| Schema/contract publisher | Validation and assessment semantics | That the semantics are sufficient for the relying party |
| Assessment-policy authority | Criteria and parameters | That the policy meets the relying party's risk requirements |
| Signature and trust root | That an authorized key signed the exact record | Observation correctness, calibration validity, subject relevance, or policy sufficiency |
| Carrier / BOM / transport | Preservation and delivery of bytes and signatures | The truth of the carried assertion |
| Consumer trust policy and expected subject | The final reliance decision and artifact binding | That the outside world is benign |

A method digest is an assertion unless the consumer reproduces the method, verifies the implementation bytes, or trusts an attestation about the build and execution. A registry entry is an assertion unless the registry is trusted. Evidence is an assertion unless its source and signatures are checked. The consumer's trust policy is the final authority.

### 9.2 Signature carriage

The envelope deliberately has no embedded `signatures` member. Signatures are carried outside the record so that multiple parties can sign the same canonical record without changing its id. A bare record is unsigned.

Two carrier profiles are defined:

1. **Direct DSSE.** The DSSE payload is the RFC 8785 canonical form of the complete record, including `id`. The payload type is `application/vnd.aibom.assessment-record+json`. Verification recomputes the canonical bytes, verifies the DSSE signature, and then performs Section 8. The trust policy maps the authenticated key or certificate identity to `issuer`.
2. **in-toto Statement v1.** The Statement's `predicateType` is the envelope URI, and its `predicate` is the complete record. The Statement `subject` SHOULD mirror every record subject that in-toto can represent. The Statement is signed with DSSE. Verification MUST check the Statement signature, the predicate record id, and the subject mapping. A subject that cannot be represented in in-toto MUST be bound by a contract-defined mapping; a digest from one representation MUST NOT be presented as another.

A registry can use the same direct-DSSE profile with payload type `application/vnd.aibom.result-registry+json`.

A record embedded by value in a signed BOM or attestation is authenticated to the extent that the outer signature covers it and the signer is authorized. A record referenced only by id is endorsed as an id by the outer signer; that does not make the outer signer the record's `issuer` and does not prove that the signer executed the assessment.

A consumer MUST ignore unauthorized additional signatures when at least one authorized signature satisfies the trust policy, unless the trust policy requires a threshold. A threshold policy MUST state which issuers and keys count and whether duplicate keys or identities are independent.

### 9.3 What a signature proves

When the cryptography, canonicalization, key validation, and trust-root checks succeed, a signature proves that the holder of the corresponding private key signed the exact record content, including its id. With a trust policy that maps that key to `issuer`, it also proves that the issuer authorized by that policy asserted the record.

A signature does not prove:

- that the observation was actually made or that the method code ran;
- that the method, calibration, null distribution, or policy is correct or appropriate;
- that the claim is true or false;
- that `claim.asserter` authored the claim, unless the claim source is separately authenticated;
- that the issuer is the subject's publisher, the candidate's publisher, or an independent third party;
- that the subject digest matches the artifact in front of the consumer, unless the consumer recomputes it or verifies a trusted binding;
- that evidence is complete, that no conflicting record exists, or that no evidence was withheld;
- that `issuedAt` is accurate, unless a trusted timestamp or transparency mechanism is used; or
- that a withdrawal or supersession exists outside the supplied record set.

A valid but unauthorized signature is a fact, not a trust decision. A signature by the subject's publisher can be useful evidence of accountability, but it is not independent corroboration.

### 9.4 Issuer, asserter, and verifier independence

The core deliberately does not infer independence from a URI. `issuer` identifies who asserts the record; `claim.asserter` identifies whose claim is under test; the run issuer identifies the verifier. These can be the same party or different parties.

A relying party that requires independence MUST express that requirement in its trust policy and obtain evidence for it. An optional extension can describe an issuer's relationship to the subject or candidate, such as `subject-publisher`, `candidate-publisher`, `both`, or `neither`. Until such an extension is trusted and verified, the consumer MUST treat independence as unknown.

### 9.5 OpenSSF Model Signing as an authenticity layer

An OpenSSF Model Signing (OMS) v1.0 bundle can authenticate a model's file manifest and signer. OMS uses a Sigstore bundle containing a DSSE-signed in-toto Statement whose `predicateType` is `https://model_signing/signature/v1.0`; the predicate's `resources` list carries the per-file digests, and the Statement `subject` carries the model's root digest. OMS supports `key`, `certificate`, and `sigstore` signing methods.

OMS is an **authenticity and integrity input**, not an assessment contract. A verified OMS bundle establishes that an authorized key signed a manifest for a set of files and that the files in front of the consumer match that manifest. It does not establish that a model descends from another model, that a licence permits a use, that a vulnerability is absent, or that any assessment claim is true. A consumer MUST NOT map a valid OMS bundle directly to `satisfied` for any claim in this specification.

An assessment contract MAY use OMS as follows:

- **Subject binding.** A subject of type `rep:oms-root` carries the OMS root digest. A contract MUST NOT compare an OMS root to a `rep:manifest` digest. Where both are carried, each is verified under its own construction. A contract that requires byte-level identity SHOULD require both the OMS root and its own manifest digest, bound by evidence that they describe the same file set.
- **Evidence.** The verified OMS bundle, verification result, and trust-policy outcome MAY be carried as `EvidenceRef` values with the bundle digest and media type. The OMS predicate is closed to its defined fields; a verdict MUST NOT be inserted into an OMS predicate. The assessment record is a separate, signed artifact.
- **Issuer relationship.** OMS authenticates a signer of the model bytes. It does not prove that the signer is the publisher, the claim asserter, or an independent assessor. A trust policy MUST NOT infer assessment independence from an OMS signature.
- **Freshness and revocation.** OMS verification does not by itself establish that the model is current, unrevoked, or the version a workload deployed. The consumer still applies the binding, lifecycle, and deployed-digest rules in this specification.

OMS MAY also establish a deployed `rep:manifest` digest for a consumer that holds no bytes, when the trust policy authorizes the signer. The consumer verifies the bundle signature, checks that the signed root digest equals the root digest the workload declares, and rebuilds the per-file digest list in the predicate into a `rep:manifest` digest under the §4.2 construction. This is subject binding, not a comparison of `rep:oms-root` with `rep:manifest`. Establishing the digest this way does not by itself make any assessment claim satisfied; the consumer still evaluates the assessment records under their contract.

A typical composition is: verify the OMS bundle, verify that the model files match its manifest, record the OMS root as a subject or evidence, and then evaluate the assessment run and decision. Failure of OMS verification makes the associated subject binding `invalid` or `untrusted`; it does not make the lineage, licence, or vulnerability claim `contradicted`.

## 10. Prior-art mapping (informative)

This specification stands alone. The following mappings explain design choices and possible carriers; they are not conformance requirements.

| Prior art | What this specification borrows | Deliberate difference |
|---|---|---|
| in-toto Statement and DSSE | Digest-bound subjects, a typed predicate, and detached signatures | The predicate is a complete assessment record with run/decision kinds, policy outcome, lifecycle, and typed results. `predicateType` identifies the envelope; `result.type` remains inside the predicate. DSSE authenticates the signer, not the assessment's truth. |
| SLSA Verification Summary Attestation | `verifier.id`, `policy.digest`, `subject.digest`, and a consumer-facing verification result | A VSA's binary result is insufficient for calibrated scores, abstention, reasons, and evidence coverage. This format has three outcomes and separates observation from policy. A VSA can be derived from an accepted decision, but the reverse is not generally possible. |
| RATS architecture | Evidence, appraisal policy, attestation result, attester, verifier, and relying party | A run is evidence; the decision is an attestation-result-like artifact; the contract and assessment policy play the appraisal role. The claim `asserter` is not the RATS attester. This specification is a record format, not a RATS protocol, and does not define nonce-based freshness. |
| OSCAL assessment results | Separation of observations from findings and the ability to retain evidence behind a finding | This format adds closed typed payloads, content-addressed records, three-valued policy outcomes, calibrated abstention, and offline registry resolution. A run maps naturally to an observation; a decision maps to a policy-scoped finding. |
| CloudEvents | The distinction among `type`, `dataschema`, and `datacontenttype` | `result.type`, `result.schema.uri`, and the media type play analogous roles, but schema references also carry version and digest, and resolution is offline. CloudEvents does not supply subject binding, policy outcome, or assessment lifecycle. |
| SARIF | A common result structure with rules, artifacts, and run information | SARIF `kind` and `level` are not a claim-relative policy verdict. A SARIF run can be carried as evidence or as a typed result; the decision remains separate. |
| Every Eval Ever-style evaluation observations | A run/result split that can carry metrics and evaluation observations | This specification adds claim and policy binding, calibrated abstention, trust policy, and content-addressed evidence. Evaluation metrics are result-type semantics, not core envelope fields. |
| OpenSSF Model Signing (OMS) v1.0 | Sigstore bundle, DSSE-signed in-toto Statement, per-file resource digests, and a model root digest | OMS authenticates a file manifest and signer. It is an authenticity input only and never an assessment verdict; the assessment record is a separate artifact. |
| [draft-templeman-scitt-measurement-capsule-01] | Declared, observed, and differential measurements, and first-class `UNCHECKABLE`, align with this specification's observation model and with `inconclusive` where a method could not look | The capsule forbids decision and gate fields. This specification's decision record is a separate, composable artifact and MUST NOT be presented as a capsule. A run can be carried as a capsule measurement; the decision remains outside the capsule. |

## 11. Security and privacy considerations

**Canonicalization and parser differentials.** Producers and consumers MUST reject duplicate JSON member names and use RFC 8785 for ids and signatures. Implementations SHOULD impose input size, nesting, schema-expansion, regular-expression, and validation-time limits. Hitting a limit is a per-record failure, not a reason to accept the record or abort unrelated work.

**Digest and representation confusion.** A digest is meaningful only with its algorithm and representation type. Consumers MUST NOT compare a manifest digest with a model-signing root, a raw-file digest, or a tensor-subset digest as though they were interchangeable. Binding records that link representations are themselves subject to verification.

**Policy substitution.** A signer can always construct a permissive policy and a matching digest. The trust policy MUST constrain acceptable policy ids, digests, or parameter bounds. Contract and registry trust MUST be established independently of the record being verified.

**Subject-role confusion.** A record can carry several subjects with different roles. A relying party MUST bind the role it asked about and apply the contract's role rules. Treating any subject as the tested subject can attach a valid assessment of one artifact to a decision about another.

**Registry rollback and freeze.** A registry revision is monotonic, but an offline consumer can be given an old snapshot. Trust policy SHOULD pin a registry id or signing key and a minimum revision or maximum snapshot age. A stale registry can omit a withdrawal or a newer contract.

**Replay and freshness.** Subject binding, expiry, supersession, conflict checks, and a maximum record age reduce replay risk. A signed `issuedAt` is not a trusted timestamp. High-assurance deployments SHOULD use trusted timestamping or a transparency mechanism and SHOULD require fresh, source-complete record sets for current verdicts.

**Evidence withholding.** Missing evidence is not negative evidence. A producer can withhold an unfavorable run and publish only a favorable one. Consumers that require completeness MUST use contract rules, source-complete record sets, transparency mechanisms, or independent corroboration. A single record cannot prove that no other record exists.

**Malicious artifacts and checkpoints.** Assessment parsers process untrusted artifacts. A malformed or malicious artifact MUST map to a contained run failure such as `cannot_analyse`, not crash the producer or abort unrelated assessments. A malicious registry, schema, contract, or record MUST map to a contained consumer failure.

**Unknown semantics.** Unknown result types, contracts, schemas, and critical extensions MUST produce `unsupported` and abstention. Unknown noncritical extensions and open-payload members are preserved but ignored. Implementations MUST NOT guess semantics from a URI's spelling or from a payload's shape.

**Privacy and information leakage.** Subject locators, evidence URIs, claim asserters, and digests can reveal repository names, customer identifiers, or assessment targets. Producers SHOULD use URNs or omit locators where disclosure is unnecessary, and SHOULD publish only evidence references that the intended audience is authorized to resolve. Digest equality can itself be sensitive because it enables correlation.

**Unbounded validation.** Large payloads, deep nesting, pathological schemas, and huge evidence sets can exhaust a consumer. Implementations SHOULD set limits before parsing and SHOULD make limit failures visible as `invalid` or `indeterminate`, not as a verdict. A limit MUST NOT cause a consumer to accept a partially validated record.

## 12. Open publication choices

The following choices do not change the processing model, but are not settled by this draft:

1. **Namespace and media-type registration.** Whether the final identifiers remain under `urn:aibom:` and `application/vnd.aibom.*`, or move to an OWASP-controlled namespace, is open. The examples use draft names.
2. **Contract language.** This draft fixes the contract reference, required declarations, resolution, and compatibility rules, but deliberately does not define a universal contract syntax. A small declarative contract language versus JSON-Schema-plus-prose contracts remains open.
3. **Mandatory signature baseline.** Direct DSSE and in-toto carriage are both specified. Whether one is the mandatory-to-implement interoperability baseline, or both are required, is open.
4. **Registry governance.** The format supports a public registry, organizational registries, and contract-only deployments. Operating authority, review policy, and federation are governance choices.
5. **Issuer-relationship metadata.** The core records `issuer`, `claim.asserter`, and the run verifier but does not standardize an issuer-independence field. This can remain an extension until a concrete core requirement is agreed.
6. **Envelope adoption of assessment-specific metadata.** The core does not require a finding array, graph edges, query records, or calibration records. This draft treats those as result types or contracts. If the wider group requires a core finding or collection kind, that is a change to the two-kind envelope and should be made before publication.

### 12.1 Migration from the current record-pack draft

The current record-pack draft is input to this specification, not a compatibility target. In particular:

- `payload` becomes `result`, with `type`, `typeVersion`, optional `schema`, and `value`;
- the current multi-kind envelope becomes the two assessment kinds, `run` and `decision`;
- `status: recorded` becomes the run status `completed`;
- `observation.run` becomes the decision's `observations` reference array, and `observation.score` remains with the cited run rather than being copied into the decision;
- `expires` becomes `lifecycle.expiresAt`, and `supersedes` moves under `lifecycle`;
- object-valued locators are superseded: `locator` and `ResourceRef.uri` are URI strings, and structured locations move to a contract-defined extension;
- policy thresholds stay in `policy.parameters`, but policy identity, version, digest, and complete effective parameters are always present; and
- a decision's method and calibration are evidence in the cited run and contract, not a substitute for the observation reference.

Existing records can be transformed into the new shape. They cannot be accepted as version 1 records without recomputing ids, resolving the new contract references, and rechecking the decision outcome.

## Appendix A. Compact examples (informative)

All ids and digests below are illustrative and have not been recomputed from the example content. URIs use the draft namespace. The examples show shape, not a test vector. Result-type and contract identifiers are the identifiers declared by the accompanying contracts; the registry tuples in A.3 use those same declared identifiers.

### A.1 A run with a calibrated observation

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:1111111111111111111111111111111111111111111111111111111111111111",
  "kind": "run",
  "issuer": "https://example.org/verifier",
  "issuedAt": "2026-12-20T09:30:00Z",
  "lifecycle": {
    "state": "active"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "https://example.org/models/x@r7"
    },
    {
      "role": "tested",
      "type": "urn:aibom:rep:tensor-subset",
      "digest": {
        "alg": "sha256",
        "value": "abababababababababababababababababababababababababababababababab"
      },
      "mediaType": "application/octet-stream"
    }
  ],
  "result": {
    "type": "urn:aibom:result:lineage-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "https://example.org/schemas/lineage-run/v1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "9999999999999999999999999999999999999999999999999999999999999999"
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
        "digest": {
          "alg": "sha256",
          "value": "6666666666666666666666666666666666666666666666666666666666666666"
        },
        "nullDistribution": {
          "uri": "urn:aibom:blob:sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
          "digest": {
            "alg": "sha256",
            "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
          },
          "mediaType": "application/json"
        },
        "fit": {
          "uri": "urn:aibom:blob:sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
          "digest": {
            "alg": "sha256",
            "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
          },
          "mediaType": "application/json"
        },
        "domain": {
          "uri": "urn:aibom:blob:sha256:9999999999999999999999999999999999999999999999999999999999999999",
          "digest": {
            "alg": "sha256",
            "value": "9999999999999999999999999999999999999999999999999999999999999999"
          },
          "mediaType": "application/json"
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
        "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
      }
    },
    "inputs": [
      {
        "role": "candidate",
        "type": "rep:manifest",
        "uri": "https://example.org/models/a@r3",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        },
        "mediaType": "application/json"
      },
      {
        "role": "candidate",
        "type": "urn:aibom:rep:tensor-subset",
        "digest": {
          "alg": "sha256",
          "value": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"
        },
        "mediaType": "application/octet-stream"
      },
      {
        "role": "reference_set",
        "type": "urn:aibom:rep:catalogue-rows",
        "uri": "https://example.org/reference-sets/r9",
        "digest": {
          "alg": "sha256",
          "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
        },
        "mediaType": "application/json"
      },
      {
        "role": "null",
        "type": "urn:aibom:rep:null-distribution",
        "uri": "urn:aibom:blob:sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        "digest": {
          "alg": "sha256",
          "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        },
        "mediaType": "application/json"
      },
      {
        "role": "fit",
        "type": "urn:aibom:rep:calibration-fit",
        "uri": "urn:aibom:blob:sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "digest": {
          "alg": "sha256",
          "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
        },
        "mediaType": "application/json"
      },
      {
        "role": "calibration_domain",
        "type": "urn:aibom:rep:calibration-domain",
        "uri": "urn:aibom:blob:sha256:9999999999999999999999999999999999999999999999999999999999999999",
        "digest": {
          "alg": "sha256",
          "value": "9999999999999999999999999999999999999999999999999999999999999999"
        },
        "mediaType": "application/json"
      }
    ],
    "coverage": {
      "examined": 224,
      "total": 224,
      "unit": "tensors"
    }
  }
}
```

### A.2 A decision that cites the run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:2222222222222222222222222222222222222222222222222222222222222222",
  "kind": "decision",
  "issuer": "https://example.org/policy-service",
  "issuedAt": "2026-12-20T10:00:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2027-12-20T10:00:00Z"
  },
  "subjects": [
    {
      "role": "tested",
      "type": "rep:manifest",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "https://example.org/models/x@r7"
    },
    {
      "role": "tested",
      "type": "urn:aibom:rep:tensor-subset",
      "digest": {
        "alg": "sha256",
        "value": "abababababababababababababababababababababababababababababababab"
      },
      "mediaType": "application/octet-stream"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:lineage:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "8888888888888888888888888888888888888888888888888888888888888888"
    },
    "mediaType": "application/json"
  },
  "result": {
    "type": "urn:aibom:result:lineage-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "https://example.org/schemas/lineage-decision/v1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "5555555555555555555555555555555555555555555555555555555555555555"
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
        "digest": {
          "alg": "sha256",
          "value": "6666666666666666666666666666666666666666666666666666666666666666"
        },
        "nullDistribution": {
          "uri": "urn:aibom:blob:sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
          "digest": {
            "alg": "sha256",
            "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
          },
          "mediaType": "application/json"
        },
        "fit": {
          "uri": "urn:aibom:blob:sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
          "digest": {
            "alg": "sha256",
            "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
          },
          "mediaType": "application/json"
        },
        "domain": {
          "uri": "urn:aibom:blob:sha256:9999999999999999999999999999999999999999999999999999999999999999",
          "digest": {
            "alg": "sha256",
            "value": "9999999999999999999999999999999999999999999999999999999999999999"
          },
          "mediaType": "application/json"
        }
      }
    }
  },
  "claim": {
    "id": "claim-1",
    "predicate": "urn:example:lineage:descendantOf",
    "asserter": "https://example.org/publisher",
    "parameters": {
      "mode": "descent",
      "declared_relation": {
        "scheme": "spdx@3.0.1",
        "term": "descendantOf"
      },
      "declared_depth": "any",
      "declared_origin": "explicit",
      "declared_completeness": "complete"
    }
  },
  "observations": [
    {
      "id": "sha256:1111111111111111111111111111111111111111111111111111111111111111",
      "uri": "urn:aibom:record:sha256:1111111111111111111111111111111111111111111111111111111111111111",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:aibom:policy:crosswalk",
    "uri": "https://example.org/aibom/policies/crosswalk/2026-12-15.1.json",
    "version": "2026-12-15.1",
    "digest": {
      "alg": "sha256",
      "value": "a6cf3e09e70cfa0d834384948611b0f4e8a8d262f6cea173e590e763b6e21f23"
    },
    "parameters": {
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
      "role": "calibration_null",
      "uri": "urn:aibom:blob:sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      },
      "mediaType": "application/json"
    },
    {
      "role": "calibration_fit",
      "uri": "urn:aibom:blob:sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
      "digest": {
        "alg": "sha256",
        "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
      },
      "mediaType": "application/json"
    },
    {
      "role": "calibration_domain",
      "uri": "urn:aibom:blob:sha256:9999999999999999999999999999999999999999999999999999999999999999",
      "digest": {
        "alg": "sha256",
        "value": "9999999999999999999999999999999999999999999999999999999999999999"
      },
      "mediaType": "application/json"
    },
    {
      "role": "transformation_witness",
      "uri": "urn:aibom:blob:sha256:1212121212121212121212121212121212121212121212121212121212121212",
      "digest": {
        "alg": "sha256",
        "value": "1212121212121212121212121212121212121212121212121212121212121212"
      },
      "mediaType": "application/vnd.aibom.transformation-witness+json"
    }
  ]
}
```

### A.3 A registry index

```json
{
  "format": "urn:aibom:result-type-registry:1",
  "version": "1.0",
  "revision": 3,
  "id": "sha256:3333333333333333333333333333333333333333333333333333333333333333",
  "entries": [
    {
      "type": "urn:aibom:result:lineage-decision:1",
      "version": "1.0",
      "kind": "decision",
      "status": "active",
      "schema": {
        "uri": "https://example.org/schemas/lineage-decision/v1",
        "version": "1.0",
        "digest": {
          "alg": "sha256",
          "value": "5555555555555555555555555555555555555555555555555555555555555555"
        }
      },
      "contracts": [
        {
          "id": "urn:aibom:contract:lineage:1",
          "version": "1.0",
          "digest": {
            "alg": "sha256",
            "value": "8888888888888888888888888888888888888888888888888888888888888888"
          },
          "mediaType": "application/json"
        }
      ]
    },
    {
      "type": "urn:aibom:result:lineage-run:1",
      "version": "1.0",
      "kind": "run",
      "status": "active",
      "schema": {
        "uri": "https://example.org/schemas/lineage-run/v1",
        "version": "1.0",
        "digest": {
          "alg": "sha256",
          "value": "9999999999999999999999999999999999999999999999999999999999999999"
        }
      },
      "contracts": [
        {
          "id": "urn:aibom:contract:lineage:1",
          "version": "1.0",
          "digest": {
            "alg": "sha256",
            "value": "8888888888888888888888888888888888888888888888888888888888888888"
          },
          "mediaType": "application/json"
        }
      ]
    }
  ]
}
```

### A.4 Consumer status for an unknown type

This is a consumer-local status object, not an assessment record:

```json
{
  "status": "unsupported",
  "abstain": true,
  "recordId": "sha256:2222222222222222222222222222222222222222222222222222222222222222",
  "reasons": [
    "unknown_result_type"
  ]
}
```

### A.5 An inconclusive decision fragment

This fragment shows a decision that could not look. The cited run has `status: "cannot_analyse"`, `reasons: ["probe_unavailable"]`, and coverage of 0 of 224 tensors. The decision is valid, but it is not negative evidence:

```json
{
  "decision": {
    "outcome": "inconclusive",
    "reasons": [
      "probe_unavailable",
      "calibration_missing"
    ],
    "coverage": {
      "examined": 0,
      "total": 224,
      "unit": "tensors"
    }
  }
}
```

## References

- [RFC2119] Bradner, S., "Key words for use in RFCs to Indicate Requirement Levels", BCP 14, RFC 2119.
- [RFC8174] Leiba, B., "Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words", BCP 14, RFC 8174.
- [RFC8259] Bray, T., "The JavaScript Object Notation (JSON) Data Interchange Format".
- [RFC8785] Rundgren, A., Jordan, B., and S. Erdtman, "JSON Canonicalization Scheme (JCS)".
- [RFC3339] Klyne, G. and C. Newman, "Date and Time on the Internet: Timestamps".
- [RFC3986] Berners-Lee, T., Fielding, R., and L. Masinter, "Uniform Resource Identifier (URI): Generic Syntax".
- [RFC6838] Freed, N., Klensin, J., and T. Hansen, "Media Type Specifications and Registration Procedures".
- [JSON-Schema-2020-12] Wright, A., Andrews, H., Hutton, B., and G. Dennis, "JSON Schema: A Media Type for Describing JSON Documents", draft 2020-12.
- [in-toto-Statement-v1] in-toto, "Statement v1".
- [DSSE] Secure Systems Lab, "Dead Simple Signing Envelope (DSSE)".
- [RATS-RFC9334] Birkholz, H., et al., "Remote ATtestation procedureS (RATS) Architecture", RFC 9334.
- [CloudEvents] Cloud Native Computing Foundation, "CloudEvents Specification".
- [OSCAL] NIST, "Open Security Controls Assessment Language (OSCAL), Assessment Results Model".
- [SLSA-VSA] SLSA, "Verification Summary Attestation".
- [SARIF] OASIS, "Static Analysis Results Interchange Format (SARIF)".
- [draft-templeman-scitt-measurement-capsule-01] Templeman, "SCITT Measurement Capsule", draft-templeman-scitt-measurement-capsule-01, https://datatracker.ietf.org/doc/html/draft-templeman-scitt-measurement-capsule-01.
- [OMS-v1.0] OpenSSF, "OpenSSF Model Signing (OMS) Specification", version 1.0, https://github.com/ossf/model-signing-spec/blob/main/spec/v1.0.md.

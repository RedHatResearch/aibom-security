# MCP Server Assessment Contract

**Envelope specification:** [AI-BOM Assessment Record v1](../assessment-record-v1.md)  
**Contract URI:** `urn:aibom:contract:mcp:1`  
**Contract version:** `1.0`  
**Status:** Draft. All `urn:aibom:` identifiers and `application/vnd.aibom.*` media types are proposed, unregistered names. The examples are test vectors whose record ids are computed; non-record placeholder digests remain illustrative.

## 1. Scope and conformance

### 1.1 Purpose

This contract governs a code-based review of a Model Context Protocol (MCP) server's declared tool inventory. It defines:

- a `run` result type that records what an audit or enumeration observed; and
- a `decision` result type that records a policy judgment about a claim over that observation.

A live observation is not always completed. A failed or refused live attempt is still a recordable observation: the run carries the attempted endpoint, transport, attempt time, operation, and failure reason, and its subject digest binds that attempt metadata. It does not fabricate a snapshot, inventory, transcript, ruleset, or other artifact that the attempt could not obtain.

The observation and the judgment are separate. A run states what was enumerated, which rules matched, and with what severity. A decision states whether a claim is `satisfied`, `contradicted`, or `inconclusive` under a pinned policy. A run never contains a policy outcome.

The contract covers two observation modes:

1. `static_package`: an immutable package, image, archive, or source tree is inspected without executing the server; and
2. `live_endpoint`: a running server is contacted, an MCP session is initialized, and `tools/list` is enumerated.

These modes are not interchangeable. A package digest binds server bytes. A live-endpoint snapshot binds one observed session at one time. Neither establishes runtime behaviour beyond the observation actually made.

### 1.2 RFC 2119 conventions

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in BCP 14 [RFC2119] [RFC8119] when, and only when, they appear in all capitals.

JSON, URI, date-time, `Digest`, `RecordId`, `Decimal`, `uint`, `Token`, and `Version` have the meanings given by the core assessment-record specification. `Digest` is `{"alg":"sha256","value":"<64 lowercase hex>"}`. `RecordId` is `sha256:<64 lowercase hex>` over the RFC 8785 canonical record body with `id` omitted.

### 1.3 Non-goals

This contract does not define:

- the rule-matching language. A ruleset supplies rule ids, effects, severities, and method-specific matchers; this contract defines the meaning of their results.
- whether a tool is safe, useful, or correctly implemented. A tool can ignore its declared schema, and a server can change its behaviour after enumeration.
- runtime tool invocation, sandboxed behaviour probes, or proof that a server executes the bytes in a package.
- a universal MCP policy language, a signature profile, or a transport protocol.
- the truth of an external report. An external report is evidence that a report existed with particular bytes, not a substitute for the run result.

A claim under this contract is about the declared tool inventory and the recorded rule findings. It is not a claim that the server cannot perform other actions.

### 1.4 Conformance

A conformant producer MUST emit records that satisfy the envelope, the result schemas named below, and every consistency rule in this contract. It MUST compute record ids, inventory digests, snapshot digests, attempt digests, and package digests as specified. It MUST NOT emit a `completed` run when the method could not obtain the required observation. A failed live attempt MUST use the attempt shape in Section 3.3 and MUST NOT invent digest-bearing inputs or evidence that do not exist.

A conformant consumer MUST implement the envelope, offline resolution, the validation rules in Section 4 and Section 7, and the deterministic procedure in Section 6. It MUST recompute the decision outcome and compare it with `decision.outcome`. It MUST NOT map an unsupported, unreachable, stale, or not-assessed observation to `satisfied` or `contradicted`.

A consumer MAY support only a subset of observation modes, method digests, rulesets, and policies. Unsupported semantics produce the consumer status `unsupported`; they do not produce a negative assessment.

## 2. Identifiers and versioning

### 2.1 Artifact identifiers

| Artifact | Identifier | Exact version in records |
|---|---|---|
| Envelope | `urn:aibom:assessment-record:1` | `envelopeVersion: "1.0"` |
| Run result type | `urn:aibom:result:mcp-run:1` | `result.typeVersion: "1.0"` |
| Decision result type | `urn:aibom:result:mcp-decision:1` | `result.typeVersion: "1.0"` |
| Assessment contract | `urn:aibom:contract:mcp:1` | `contract.version: "1.0"` |
| Run result schema | `urn:aibom:schema:mcp-server-observation:1` | `result.schema.version: "1.0"` |
| Decision result schema | `urn:aibom:schema:mcp-server-decision:1` | `result.schema.version: "1.0"` |
| Method id | `urn:aibom:method:mcp-audit` | publisher-defined `method.version` plus `method.digest` |
| Claim: no unrestricted tool | `urn:aibom:claim:mcp:no-unrestricted-tool:1` | predicate URI |
| Claim: no high-severity findings | `urn:aibom:claim:mcp:no-high-severity-findings:1` | predicate URI |
| Claim: only allowed tools | `urn:aibom:claim:mcp:only-allowed-tools:1` | predicate URI |

The result types are registered for one kind only: the observation type for `run`, the decision type for `decision`. A type registered for one kind MUST NOT appear in the other.

`contract` is REQUIRED on every decision and, under this contract, on every run. The run and decision contract references MUST have the same `id`, `version`, and `digest`. `contract.digest` is the digest of the complete contract bytes. `contract.mediaType` is `text/markdown` for this document.

`result.schema` is REQUIRED on both record kinds. The schema digest is the digest of the exact schema document bytes. A record that omits the schema, names an unavailable schema, or names a schema digest not allowed by the contract or trust policy is handled under Section 9.

### 2.2 Representation types

| Type | Meaning |
|---|---|
| `rep:mcp-package` | Digest of the exact bytes of one immutable package artifact. `mediaType` identifies the artifact form. |
| `rep:mcp-package-manifest` | Digest of a canonical source-tree manifest, defined in Section 3.2. |
| `rep:mcp-endpoint-snapshot` | Digest of the canonical completed live-observation snapshot, defined in Section 3.3. |
| `rep:mcp-endpoint-attempt` | Digest of the canonical terminal failed-attempt object, defined in Section 3.3. Used when a live endpoint did not yield a completed observation. |
| `rep:mcp-ruleset` | Digest of the exact ruleset document bytes. Used on `run.inputs`, not as a subject type. |

### 2.3 Version axes and compatibility

The envelope, result types, result schemas, contract, rulesets, and policies version independently. Records pin exact versions; resolution never means "latest".

Within major version 1:

- a result-type minor version MUST NOT change field meanings, score units, severity ordering, digest computations, or the meaning of null or absent values. New payload information MUST be optional.
- a schema minor version MUST accept every payload accepted by the earlier schema of the same major. It MUST NOT add a required property, tighten a constraint, or remove an allowed property from a closed object.
- a contract minor version MUST leave every previously conforming record conforming with the same outcome for the same inputs. Adding required evidence, changing a predicate, changing the decision procedure, changing severity ordering, changing a digest computation, or changing a scope key requires major version 2.
- a ruleset version is publisher-defined. The digest, not the version string, is authoritative. The same `id` and `version` with different digests is a metadata mismatch and MUST be treated as `invalid` when both artifacts are available.

A consumer that does not support an exact version returns `unsupported`. It MUST NOT substitute another version.

### 2.4 Schema, payload, and reason declarations

`result.schema` is REQUIRED on both record kinds. This contract has no schema-less mode. The allowed schema digest for a `(kind, result.type, result.typeVersion)` tuple is the digest bound to that tuple by the registry entry or trusted contract-set entry used for offline resolution; a record MUST NOT select a different schema. A well-formed schema digest that is not allowed for the tuple is `unsupported`. Schema bytes that are unavailable are `unsupported`; schema bytes whose digest, `$id`, version, or dialect is inconsistent are `invalid`. The trust policy MAY further restrict the allowed digests.

Run and decision result payloads are closed, as are the `server`, `tool`, `finding`, `summary`, `snapshot`, `attempt`, decision, claim-parameter, and policy-parameter objects. The open positions are `server.capabilities`, the complete ruleset document, descriptor objects in inventory evidence, and envelope `extensions`. There is no general payload extension point in version 1.0. Unknown members in closed positions are `invalid`; unknown members in open positions are preserved and ignored for outcome logic unless this contract gives them meaning.

Reason vocabularies are open. The known run and decision codes are listed in Section 10. An unknown reason MUST be carried as written and MUST NOT change an outcome. A consumer that requires a closed vocabulary MAY apply strict reason checking as a separate trust-policy decision; that rejection does not rewrite the record's outcome.

Envelope extensions follow the core `critical`/`value` rules. There are no critical payload extensions in version 1.0.

## 3. Subjects, observation modes, and binding

### 3.1 Subject shape

Every run and decision under this contract MUST have exactly one `subjects` entry:

```text
Subject = {
  "role":      "tested",
  "kind":      "mcp-server",
  "type":      "rep:mcp-package" | "rep:mcp-package-manifest"
                | "rep:mcp-endpoint-snapshot" | "rep:mcp-endpoint-attempt",
  "digest":    Digest,
  "locator":   URI,          // REQUIRED for live endpoint; OPTIONAL otherwise
  "mediaType": string        // REQUIRED for rep:mcp-package; otherwise OPTIONAL
}
```

The decision subject MUST equal the run subject in `role`, `kind`, `type`, and `digest`. A mismatch is `unbound` or `invalid` under the core rules.

A locator is a join key only. It never substitutes for the digest. A decision is bound to the artifact the relying party asked about only when that party's expected digest and representation type match, or when a separately verified binding record establishes the match.

### 3.2 Immutable package subjects

`rep:mcp-package` identifies one immutable artifact by the digest of its exact bytes. The producer and consumer MUST agree on the byte definition from `mediaType`:

| `mediaType` | Bytes covered |
|---|---|
| `application/gzip` | The exact tarball bytes, as used by npm and many Python package distributions. |
| `application/zip` | The exact ZIP archive bytes. |
| `application/vnd.oci.image.manifest.v1+json` | The exact OCI image manifest bytes. Config and layer descriptors are bound transitively by their digests in that manifest. |
| `application/vnd.oci.image.index.v1+json` | The exact OCI image index bytes, with manifests bound transitively. |
| `application/octet-stream` | The exact artifact bytes, when no more specific media type exists. |

A directory or source tree MUST use `rep:mcp-package-manifest` instead of an ad hoc archive digest. Its digest is SHA-256 over the RFC 8785 canonical JSON of:

```json
[
  {"path": "relative/path/one", "sha256": "<64 lowercase hex>"},
  {"path": "relative/path/two", "sha256": "<64 lowercase hex>"}
]
```

Paths are POSIX-style relative paths from the package root, sorted by ascending UTF-8 byte order. Paths MUST be unique and MUST NOT contain `.` or `..` segments. Each `sha256` is the digest of the file's raw bytes. The manifest covers regular files only. A symbolic link, device, socket, or other special entry MUST cause the method to use `rep:mcp-package` or to fail with `unsupported_file_type`; it MUST NOT be silently omitted.

A package subject binds the bytes named by the digest. It does not by itself prove that those bytes were executed, that a running endpoint uses them, or that runtime-fetched dependencies are included. If a package resolves dependencies at install or run time, the method MUST either include the resolved artifacts in a manifest or report incomplete coverage with `external_dependencies_unresolved`.

### 3.3 Live endpoint subjects

A live endpoint has no immutable server-byte digest available to the observer. Its subject digest therefore binds either a completed observation snapshot or a terminal attempt record, not the server implementation.

#### 3.3.1 Completed live observations

For a `completed` `live_endpoint` run, `result.value.snapshot` MUST be present and have exactly this shape:

```text
Snapshot = {
  "endpoint":         URI,      // the observed endpoint
  "transport":        Token,    // stdio, streamable_http, sse, or a method-defined token
  "observedAt":       DateTime, // within run.startedAt..run.endedAt
  "inventoryDigest":  Digest,   // equals result.value.inventoryDigest
  "transcriptDigest": Digest    // equals the transcript evidence digest
}
```

The subject digest is SHA-256 over the RFC 8785 canonical JSON of the complete `Snapshot` object. `snapshot.endpoint` MUST equal `result.value.server.uri` and the subject `locator`. `snapshot.transport` MUST equal `result.value.server.transport`.

Consequences:

- Two sessions with different inventories, protocol metadata, transcripts, or observation times have different subject digests.
- A consumer can verify that a run result matches the snapshot subject by recomputing the canonical snapshot digest. A mismatch is `invalid`.
- The snapshot does not identify the server's code, image, package, host, or TLS endpoint identity. A relying party that expects a package digest MUST treat an endpoint-only decision as `unbound` unless a separately verified binding record links the endpoint observation to that package.
- A server can present different inventories to different clients, credentials, or times. A snapshot supports claims only about the session it records.

A run MAY include `package_binding` evidence, such as a deployment attestation. That evidence is contextual unless the consumer's trust policy verifies it and accepts it as a binding. It MUST NOT be treated as proof merely because it is present.

#### 3.3.2 Failed or refused live attempts

A `cannot_analyse` or `out_of_scope` `live_endpoint` run MUST use a `rep:mcp-endpoint-attempt` subject and MUST contain `result.value.attempt` with exactly this shape:

```text
Attempt = {
  "endpoint":      URI,       // the attempted endpoint
  "transport":     Token,     // transport used or selected for the attempt
  "attemptedAt":   DateTime,  // within run.startedAt..run.endedAt
  "method":        Token,     // connect, initialize, tools/list, or a method-defined operation
  "failureReason": Token      // the run reason that prevented a completed observation
}
```

The subject digest is SHA-256 over the RFC 8785 canonical JSON of the complete `Attempt` object. The following consistency rules apply:

- `attempt.endpoint` MUST equal `result.value.server.uri` and the subject `locator`;
- `attempt.transport` MUST equal `result.value.server.transport`;
- `attempt.failureReason` MUST equal the first entry of `run.reasons`, which is the primary reason for the non-`completed` status; and
- `attempt` records the terminal attempt when the method retried. A producer MUST NOT fabricate a successful `initialize`, `tools/list`, inventory, snapshot, or transcript for that attempt.

A failed attempt is located by its endpoint and bound to the attempt metadata; it is not a snapshot of a session. A relying party that needs a completed session observation MUST NOT treat an attempt as one. For the contract decision path, a decision citing the failed run is valid and its only possible outcome is `inconclusive` under Section 6. Outside that path, the consumer returns `unbound` or `indeterminate` as applicable, never a completed inventory.

### 3.4 Observation mode declaration

`result.value.observationMode` MUST be `static_package` or `live_endpoint`.

- `static_package` runs MUST use a `rep:mcp-package` or `rep:mcp-package-manifest` subject and MUST include a `package` input with the same `type` and `digest` as the subject.
- A `completed` `live_endpoint` run MUST use a `rep:mcp-endpoint-snapshot` subject, MUST include the snapshot and transcript evidence, and MUST NOT include a `package` input. A package reference on a live run would falsely suggest byte binding.
- A `cannot_analyse` or `out_of_scope` `live_endpoint` run MUST use a `rep:mcp-endpoint-attempt` subject, MUST include `result.value.attempt`, and MUST NOT include a snapshot, inventory evidence, or a `package` input. Transcript evidence is OPTIONAL for a failed attempt.
- `server.transport` MUST be `package` for `static_package`. For `live_endpoint` it MUST be the transport used or selected for the session or attempt.

## 4. Run record

### 4.1 Envelope requirements

A run MUST contain:

- `contract` as specified in Section 2.1;
- exactly one subject as specified in Section 3;
- `result.type` `urn:aibom:result:mcp-run:1`, `result.typeVersion` `1.0`, and the pinned schema;
- `run.status`, `run.method`, `run.startedAt`, `run.endedAt`, and `run.coverage`;
- for every `completed` run, `run.inputs` containing exactly one `ruleset` reference, plus the `package` reference required for `static_package`;
- for a non-`completed` run, `run.inputs` only when Section 4.6 permits a known ruleset or a `static_package` subject requires its `package` reference; a live failed attempt with no obtained input omits `run.inputs`;
- top-level `evidence` satisfying Section 7, which is absent for a failed live attempt unless a permitted transcript or other evidence was actually captured; and
- `lifecycle`.

`run.startedAt` MUST NOT be later than `run.endedAt`. `run.issuedAt` SHOULD be at or after `run.endedAt`. Timestamps are issuer assertions unless a trusted timestamp mechanism is used.

`run.method.id` MUST be `urn:aibom:method:mcp-audit`. `method.version` and `method.digest` are REQUIRED. The contract permits any method version and implementation digest that the consumer's trust policy authorizes for this contract and observation mode. `method.digest` identifies the implementation artifact or method-defined implementation manifest; it does not prove which code ran.

The `ruleset` input MUST have `role: "ruleset"`, `type: "rep:mcp-ruleset"`, `mediaType: "application/json"`, and the digest of the exact ruleset bytes. `result.value.ruleset.digest` MUST equal this input digest.

### 4.2 Observation result value

The run `result.value` has the following logical shape. Objects are closed unless stated otherwise.

```text
McpObservationValue = {
  "observationMode": "static_package" | "live_endpoint",
  "server":          Server,
  "tools":           [Tool, ...],
  "findings":        [Finding, ...],
  "ruleset":         RulesetRef,          // REQUIRED for completed; OPTIONAL otherwise, see 4.6
  "enumeration":     Enumeration,
  "inventoryDigest": Digest,              // REQUIRED for completed; absent otherwise
  "snapshot":        Snapshot,            // REQUIRED for completed live_endpoint; absent otherwise
  "attempt":         Attempt,             // REQUIRED for non-completed live_endpoint; absent otherwise
  "score":           Score,
  "summary":         Summary
}

Server = {
  "uri":             URI,
  "protocolVersion": string | null,
  "implementation":  {"name": string, "version": string} | null, // OPTIONAL
  "transport":       Token,
  "capabilities":    object                 // OPTIONAL, open MCP capability object
}

Tool = {
  "name":              string,
  "descriptorDigest":  Digest,             // REQUIRED when assessment is assessed
  "assessment":        "assessed" | "not_assessed",
  "notAssessedReason": Token               // REQUIRED iff assessment is not_assessed
}

Finding = {
  "tool":     string,
  "rule":     string,
  "severity": "info" | "low" | "medium" | "high" | "critical",
  "effect":   "restrict" | "observe",
  "message":  string                       // OPTIONAL, at most 4096 characters
}

RulesetRef = {
  "id":        URI,
  "version":   string,
  "digest":    Digest,
  "uri":       URI,                        // OPTIONAL locator
  "mediaType": "application/json"
}

Enumeration = {
  "complete": boolean,
  "reason":   Token                         // REQUIRED when complete is false
}

Score = {
  "value": Decimal | null,
  "unit":  "findings"
}

Summary = {
  "toolsEnumerated":    uint,
  "toolsAssessed":      uint,
  "unrestrictedTools":  uint,
  "findingsTotal":      uint,
  "findingsBySeverity": {
    "info":     uint,
    "low":      uint,
    "medium":   uint,
    "high":     uint,
    "critical": uint
  }
}
```

`server.uri` is the endpoint URI for a live observation and the package identifier URI for a static observation. For a live run, it MUST equal the subject locator. For a static run it MAY be a package URL or purl; it is an identifier, not a byte binding.

`server.protocolVersion` is the negotiated MCP version for a completed live run and MUST be non-null. For a static run it is the version declared by the package, or null when no version is declared. For a failed live attempt it is null unless a version was negotiated before the failure. `server.capabilities` is the MCP capability object from initialization or package metadata. It is open because MCP capabilities evolve; for a completed run it is covered by the inventory digest.

`tools` MUST be sorted by `name` in ascending UTF-8 byte order and names MUST be unique. A `completed` run with duplicate names is invalid; a method that observes duplicate names MUST instead emit `cannot_analyse` under Section 4.3. `findings` MUST be sorted by `tool`, then `rule`, in ascending UTF-8 byte order, and `(tool, rule)` pairs MUST be unique.

### 4.3 Tool descriptors and inventory evidence

A tool descriptor is the complete JSON object returned for that tool by `tools/list`, including `name`, `description`, `inputSchema`, `annotations`, and any vendor members. For a static package it is the method-defined extraction of the declared tool object, including any source metadata the method adds.

`descriptorDigest` is SHA-256 over the RFC 8785 canonical JSON of the complete descriptor object. This binds descriptions and schemas as well as names, so a changed description or input schema changes the digest.

Every completed run MUST include `inventory` evidence. Its exact bytes MUST be the RFC 8785 canonical JSON of:

```text
InventoryEvidence = {
  "server":      Server,
  "descriptors": [object | null, ...]
}
```

`inventoryDigest` is SHA-256 over those exact bytes and MUST equal the `inventory` evidence digest. The following consistency rules apply:

- `result.value.server` MUST equal `InventoryEvidence.server`.
- `descriptors` MUST have the same length and order as `tools`.
- For an `assessed` tool, the descriptor at the same index MUST be an object, its `name` MUST equal the tool name, and its canonical digest MUST equal `descriptorDigest`.
- For a `not_assessed` tool, the descriptor MAY be null. If it is an object, `descriptorDigest` MUST be present and match it. If it is null, `descriptorDigest` MUST be absent.
- An `assessed` tool MUST have a `descriptorDigest`. A `not_assessed` tool MUST have a `notAssessedReason` and MUST NOT have findings.

A malformed descriptor is a per-tool failure, not a reason to abort the whole run. The method SHOULD mark that tool `not_assessed`, continue with the remaining tools, and record `descriptor_invalid` or `descriptor_too_large`. An unrecoverable `tools/list` response or an invalid inventory structure prevents a complete inventory.

Duplicate tool names are not a per-tool failure and have one deterministic handling: the run MUST be `cannot_analyse` with `duplicate_tool_name` as the first entry of `run.reasons`, with `tools` and `findings` empty and no inventory evidence. The method MUST NOT choose one descriptor, drop a duplicate, or emit a completed partial run containing a subset of the duplicate entries. A live run in this state uses the failed-attempt shape in Section 3.3.2. This rule applies even when the duplicate descriptors are byte-identical.

### 4.4 Rulesets and findings

The ruleset is a separate content-addressed artifact. Its bytes MUST be a JSON object containing at least:

```text
Ruleset = {
  "id":      URI,
  "version": string,
  "rules":   [
    {
      "id":       string,
      "effect":   "restrict" | "observe",
      "severity": "info" | "low" | "medium" | "high" | "critical",
      ...
    }
  ]
}
```

Rule ids MUST be unique. Additional members, including the method-specific matcher, are allowed and are covered by the ruleset digest. `result.value.ruleset.id` and `version` MUST match the referenced ruleset document.

The severity order is:

```text
info < low < medium < high < critical
```

`effect: "restrict"` means that a match is a restriction on the tool for the `no_unrestricted_tool` predicate. `effect: "observe"` means that the match is a finding but does not restrict the tool. Both effects can produce findings for `no_high_severity_findings`.

Every finding MUST satisfy:

- `tool` names an `assessed` tool in `tools`;
- `rule` names a rule in the pinned ruleset;
- `severity` and `effect` equal the values the ruleset assigns to that rule; and
- `message`, when present, is a human-readable explanation and has no outcome semantics.

A finding that does not satisfy these conditions makes the record `invalid`. A method that cannot evaluate a rule for a tool MUST mark the tool `not_assessed` with `rule_evaluation_error`, rather than inventing a finding or silently treating the tool as clean.

### 4.5 Score, summary, and coverage

The run score is policy-neutral:

- `score.unit` MUST be `findings`.
- For a `completed` run, `score.value` MUST be the decimal string equal to `summary.findingsTotal`.
- For `cannot_analyse` or `out_of_scope`, `score.value` MUST be null.

`summary` is derived from `tools` and `findings`:

- `toolsEnumerated` is the number of entries in `tools`;
- `toolsAssessed` is the number with `assessment: "assessed"`;
- `unrestrictedTools` is the number of assessed tools that have no finding with `effect: "restrict"`, without regard to policy exemptions;
- `findingsTotal` is the number of findings; and
- `findingsBySeverity` counts all findings by severity.

`run.coverage` is REQUIRED and has `unit: "tools"`:

- `examined` MUST equal `summary.toolsAssessed`.
- `total` MUST equal `summary.toolsEnumerated` when `enumeration.complete` is true.
- `total` MUST be null when `enumeration.complete` is false.
- For a non-`completed` run, `examined` MUST be 0 and `total` MUST be null.

For a completed run with a complete empty inventory, coverage is `{"examined": 0, "total": 0, "unit": "tools"}`. An empty inventory is distinguishable from an unreachable server, which has `examined: 0` and `total: null`.

### 4.6 Run status and failure containment

| `run.status` | MCP meaning |
|---|---|
| `completed` | The method obtained an inventory and evaluated the ruleset. The inventory may be partial, and the score may be zero. |
| `cannot_analyse` | The method could not obtain a usable observation: connection failure, authentication failure, handshake failure, unsupported protocol version, ruleset unavailable, or enumeration failure. |
| `out_of_scope` | The subject is outside this contract's domain: it is not an MCP server, or an MCP server does not expose the tools capability. |

`cannot_analyse` and `out_of_scope` runs MUST carry at least one `run.reasons` entry. For these statuses:

- `tools` and `findings` MUST be empty;
- `summary` counts MUST all be zero;
- `score.value` MUST be null;
- `inventoryDigest`, `snapshot`, and `inventory` evidence MUST be absent;
- `enumeration.complete` MUST be false, with `enumeration.reason` present;
- `ruleset` MAY be present only when the requested ruleset identity is known and its bytes were actually obtained; a failed live attempt that did not obtain ruleset bytes MUST omit it; and
- `run.inputs` MUST NOT contain an invented digest. A live failed attempt omits `run.inputs` unless a permitted ruleset or other input was obtained before the failure; a `static_package` run retains its `package` input and MAY include a known ruleset.

`server.uri` and `server.transport` remain populated so that the failed observation is still located. `server.protocolVersion` MAY be null.

For a failed `live_endpoint` run, the subject MUST be `rep:mcp-endpoint-attempt`, `result.value.attempt` MUST be present, and `attempt.failureReason` MUST equal the first `run.reasons` entry. The `attempt.method` token identifies the operation that failed. `run.reasons` MUST include the failure reason first, followed by any additional distinct reasons. Transcript evidence is OPTIONAL and, when present, MUST contain the actual partial exchange; it MUST NOT substitute for a missing completed snapshot.

For a `completed` run with a partial inventory, `enumeration.complete` MUST be false, `enumeration.reason` MUST be present, `coverage.total` MUST be null, and `run.reasons` MUST include `enumeration_incomplete` or a more specific reason. Pagination loops, page limits, repeated cursors, and transport truncation MUST produce this state rather than a false complete inventory. Duplicate tool names are never a partial-inventory state; they follow the `cannot_analyse` rule in Section 4.3.

A malformed artifact or one malicious tool descriptor MUST be contained to that tool or record. It MUST NOT crash the producer or abort unrelated assessments.

## 5. Claims and policy

### 5.1 Claim predicates

`claim.predicate` MUST be one of the three predicate URIs in Section 2.1. The predicate names used below are the final semantic tokens.

#### 5.1.1 `no_unrestricted_tool`

The claim is: every assessed, non-exempt tool in the observed inventory has at least one finding with `effect: "restrict"` from a rule that is not exempt.

- `claim.parameters` MUST be absent or `{}`.
- `policy.parameters.failOn` MUST be absent.
- `allowedTools` names tools exempt from the restriction requirement.
- `allowedRules` names rules whose matches do not count as restrictions.

A tool with no findings, only `observe` findings, or only restrictions from exempt rules is unrestricted. This predicate says nothing about whether a restriction is adequate; it says only that the pinned ruleset restricted the tool.

#### 5.1.2 `no_high_severity_findings`

The claim is: no finding at or above the claim's severity floor applies to a non-exempt tool or comes from a non-exempt rule.

- `claim.parameters` MUST be present and contain exactly `severity`, whose value is one of `info`, `low`, `medium`, `high`, or `critical`. `severity` is REQUIRED even when the intended floor is `high`; there is no contract-fixed or consumer-supplied default.
- `policy.parameters.failOn` is REQUIRED and MUST equal `claim.parameters.severity` by exact token equality. A mismatch, an absent `failOn`, or an absent claim `severity` is `invalid`. The claim bytes therefore fully determine the severity floor, and a scope containing the claim parameters distinguishes every effective floor.
- `allowedTools` names tools whose findings are exempt.
- `allowedRules` names rules whose findings are exempt.

#### 5.1.3 `only_allowed_tools`

The claim is: every tool name in the observed inventory appears in `policy.parameters.allowedTools`.

- `claim.parameters` MUST be absent or `{}`.
- `policy.parameters.allowedTools` is REQUIRED and MAY be empty.
- `policy.parameters.failOn` and `allowedRules` MUST be absent.

Tool names are known even when a descriptor is not assessed, so an observed disallowed name is decisive. Descriptor coverage still applies to a satisfied outcome under Section 6.

### 5.2 Policy parameters

`policy.parameters` is a closed object. The following members are defined; members not applicable to the selected predicate MUST be absent, except that `allowedTools` and `allowedRules` are optional exemptions where stated.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `ruleset` | `{"id": URI, "version": string, "digest": Digest}` | REQUIRED | The only ruleset under which the observation may be judged. |
| `failOn` | severity token | predicate-dependent; REQUIRED for `no_high_severity_findings` and equal to `claim.parameters.severity` | Findings at or above this severity violate `no_high_severity_findings`. |
| `allowedTools` | `[string, ...]` | `[]` | Exact, case-sensitive tool-name exemptions, or the allowlist for `only_allowed_tools`. |
| `allowedRules` | `[string, ...]` | `[]` | Exact rule-id exemptions. |
| `minAssessedCoverage` | `Decimal` in `(0,1]` | `"1"` | Minimum `examined / total` required for a satisfied outcome. |
| `maxObservationAgeSeconds` | `uint` | absent | Maximum permitted `decision.issuedAt - run.endedAt`. REQUIRED for a live endpoint decision. |
| `requireCurrentRun` | boolean | `true` | Whether a superseded or expired run blocks a decisive outcome for a static package. |
| `allowPartialInventory` | boolean | `false` | Whether a satisfied outcome may rest on an incomplete enumeration. |
| `requireNonEmptyInventory` | boolean | `false` | Whether a complete empty inventory is `inconclusive` instead of vacuously satisfied. |
| `requireExternalReport` | boolean | `false` | Whether at least one `external_report` evidence item must resolve and verify. |
| `allowedProtocolVersions` | `[string, ...]` | absent | If present, the observed `server.protocolVersion` MUST be a member. |

`allowedTools` and `allowedRules` entries MUST be unique. `allowedRules` entries MUST name rules in the pinned ruleset; an unknown entry produces `allowed_rule_unknown` under Section 6. `allowedTools` entries need not be present in the inventory.

`policy.parameters` MUST contain every parameter that can affect the outcome, including materialized defaults. The policy digest covers the complete effective parameters. A consumer MUST NOT supply hidden defaults. For `no_high_severity_findings`, both `claim.parameters.severity` and `policy.parameters.failOn` MUST be present and equal; neither may be derived from an omitted value.

## 6. Decision record and deterministic outcome procedure

### 6.1 Decision envelope

A decision MUST contain:

- `contract`, equal to the cited run's contract reference;
- exactly one subject, equal to the cited run's subject;
- `result.type` `urn:aibom:result:mcp-decision:1`, `result.typeVersion` `1.0`, and the pinned schema;
- `claim`, `observations`, `policy`, and `decision`;
- exactly one entry in `observations`, referring to a `run` record; and
- `decision.coverage`, equal to the cited run's `run.coverage`.

This contract defines no aggregation across runs. A decision with zero or more than one observation is `invalid`. A producer that needs to compare several runs MUST issue separate decisions or a new major contract with an aggregation rule.

A decision MUST NOT copy a run's score as though it were an independent observation. The measured evidence remains in the run. `result.value` contains only the derived readback defined below, and every repeated value MUST match the cited run.

### 6.2 Decision result value

```text
McpDecisionValue = {
  "predicate":          "no_unrestricted_tool" | "no_high_severity_findings" | "only_allowed_tools",
  "rulesetDigest":     Digest,
  "evaluatedTools":    uint,
  "exemptTools":       uint,
  "notAssessedTools":  [string, ...],
  "violatingTools":    [string, ...],
  "violatingFindings": [Finding, ...],
  "suppressedFindings": uint,
  "coverage":          Coverage,
  "score":             {
    "value": Decimal | null,
    "unit":  "unrestricted_tools" | "findings_at_or_above" | "disallowed_tools"
  }
}
```

`rulesetDigest` MUST equal `policy.parameters.ruleset.digest`. `coverage` MUST equal the cited run's coverage. Arrays of tool names MUST be sorted and unique.

The score unit is determined by the predicate:

| Predicate | Score unit | Value when contradicted | Value when satisfied or coverage-inconclusive |
|---|---|---|---|
| `no_unrestricted_tool` | `unrestricted_tools` | Number of unrestricted, non-exempt assessed tools | `"0"` |
| `no_high_severity_findings` | `findings_at_or_above` | Number of non-exempt findings at or above `failOn` | `"0"` |
| `only_allowed_tools` | `disallowed_tools` | Number of enumerated tools outside `allowedTools` | `"0"` |

When the outcome is `inconclusive` because of run status, ruleset mismatch, lifecycle, freshness, protocol version, or an unknown allowed rule, `score.value` MUST be null, `evaluatedTools`, `exemptTools`, and `suppressedFindings` MUST be zero, and the violation arrays MUST be empty.

### 6.3 Deterministic procedure

A consumer MUST apply the following procedure after the core checks for envelope validity, identity, signature, subject binding, result-type and contract resolution, schema validation, policy authorization, evidence resolution, and lifecycle. Let `R` be the cited run, `V` be `R.result.value`, and `P` be `policy.parameters`.

Whenever a step below assigns an outcome, the procedure stops and later steps are not evaluated. In particular, a non-`completed` run never reaches the ruleset, protocol, or violation-computation steps; its missing snapshot, inventory, or ruleset is not an error.

**Step 1: run status.**

- If `R.run.status` is `cannot_analyse`, the outcome is `inconclusive`. `decision.reasons` MUST be `["run_not_completed"]` followed by the distinct entries of `R.run.reasons`, preserving their run order. A failed live-attempt run is valid evidence for this outcome; it is not an excuse to emit `invalid` merely because no snapshot or inventory exists.
- If `R.run.status` is `out_of_scope`, the outcome is `inconclusive`. `decision.reasons` MUST be `["not_assessed"]` followed by the distinct entries of `R.run.reasons`.
- Otherwise continue.

**Step 2: ruleset applicability.**

If `V.ruleset.id`, `version`, or `digest` differs from `P.ruleset`, the outcome is `inconclusive` with reason `ruleset_mismatch`. Findings produced under another ruleset MUST NOT be reinterpreted under the policy's ruleset.

**Step 3: lifecycle and freshness.**

- If `R.lifecycle.state` is `withdrawn`, the outcome is `inconclusive` with reason `run_withdrawn`.
- For `live_endpoint`, `P.maxObservationAgeSeconds` MUST be present. If it is absent, the outcome is `inconclusive` with reason `freshness_requirement_missing`. The run MUST also be current at `decision.issuedAt`; otherwise the outcome is `inconclusive` with reason `stale_observation`.
- For `static_package`, if `P.requireCurrentRun` is true and the run is not current at `decision.issuedAt`, the outcome is `inconclusive` with reason `stale_observation`. If `requireCurrentRun` is false, an expired or superseded run remains admissible, but a withdrawn run does not.
- If `P.maxObservationAgeSeconds` is present and `decision.issuedAt - R.run.endedAt` exceeds it, the outcome is `inconclusive` with reason `stale_observation`.

`decision.issuedAt` MUST NOT be earlier than `R.run.endedAt`; such a decision is `invalid`. Expiry and supersession affect currency, not historical existence.

**Step 4: protocol and policy vocabulary.**

- If `P.allowedProtocolVersions` is present and `V.server.protocolVersion` is null or not a member, the outcome is `inconclusive` with reason `protocol_version_not_allowed`.
- If any `P.allowedRules` entry is absent from the pinned ruleset, the outcome is `inconclusive` with reason `allowed_rule_unknown`.

**Step 5: compute observed violations.**

For `no_unrestricted_tool`:

1. Let `candidates` be assessed tools whose names are not in `P.allowedTools`.
2. A candidate is restricted when it has at least one finding with `effect: "restrict"` whose rule is not in `P.allowedRules`.
3. If any candidate is unrestricted, the outcome is `contradicted` with reason `unrestricted_tool_present`. `violatingTools` contains those tool names. `evaluatedTools` is the number of candidates. `score.value` is the number of unrestricted candidates.
4. Otherwise continue with `evaluatedTools` equal to the number of candidates.

For `no_high_severity_findings`:

1. Let `violating` be findings whose severity is greater than or equal to `P.failOn`, whose tool is not in `P.allowedTools`, and whose rule is not in `P.allowedRules`.
2. If `violating` is non-empty, the outcome is `contradicted` with reason `finding_at_or_above_fail_on`. `violatingFindings` contains exactly those findings, and `violatingTools` contains their distinct tool names. `score.value` is the number of violating findings.
3. Otherwise continue. `evaluatedTools` is the number of assessed tools whose names are not in `P.allowedTools`.

For `only_allowed_tools`:

1. Let `disallowed` be tools whose names are not in `P.allowedTools`, regardless of descriptor assessment.
2. If `disallowed` is non-empty, the outcome is `contradicted` with reason `tool_not_allowed`. `violatingTools` contains those names. `score.value` is their number.
3. Otherwise continue. `evaluatedTools` is the number of tools.

For all predicates, `exemptTools` is the number of inventoried tools named in `allowedTools`, except that it is zero for `only_allowed_tools`. `suppressedFindings` is the number of findings excluded by `allowedTools` or `allowedRules` for the predicate, and zero for `only_allowed_tools`. `notAssessedTools` contains the names of all tools with `assessment: "not_assessed"`.

A known violation is decisive even when coverage is incomplete: an observed unrestricted tool, disallowed tool, or policy-relevant finding refutes the corresponding claim for the observed population. The procedure MUST NOT hide a violation behind an incomplete inventory.

**Step 6: completeness and coverage.**

If no violation was found:

1. If `V.enumeration.complete` is false and `P.allowPartialInventory` is not true, the outcome is `inconclusive` with reason `inventory_incomplete`.
2. If `V.enumeration.complete` is false and `V.tools` is empty, the outcome is `inconclusive` with reason `inventory_incomplete`, even when `allowPartialInventory` is true. A partial empty listing is not an empty server.
3. If `R.run.coverage.total` is non-null and greater than zero, and `examined / total` is less than `P.minAssessedCoverage` using exact decimal arithmetic, the outcome is `inconclusive` with reason `coverage_insufficient`.
4. If `R.run.coverage.total` is null and `P.allowPartialInventory` is true, the ratio check is skipped.
5. If `V.tools` is empty and `V.enumeration.complete` is true:
   - if `P.requireNonEmptyInventory` is true, the outcome is `inconclusive` with reason `empty_tool_inventory`;
   - otherwise the outcome is `satisfied` with reason `empty_tool_inventory`.
6. If `evaluatedTools` is zero and `V.tools` is non-empty, the outcome is `satisfied` with reason `no_tools_in_scope`. This covers a policy that exempts every assessed tool.
7. Otherwise the outcome is `satisfied` with the predicate's success reason: `all_tools_restricted`, `no_findings_at_or_above_fail_on`, or `all_tools_allowed`.

For every satisfied or coverage-inconclusive result, `score.value` is `"0"`. For every contradicted result, the violation arrays and counts are populated as specified in Step 5.

**Step 7: readback and comparison.**

The consumer MUST verify that `decision.result.value` equals the values computed above, that `decision.coverage` equals `R.run.coverage`, and that `decision.outcome` equals the computed outcome. A mismatch is `invalid`. Reasons never change the outcome.

The procedure is deterministically recomputable offline from the record, the cited run, the pinned ruleset and policy, and the resolved evidence. A consumer MUST NOT accept a decision outcome as an unexplained issuer assertion when this contract is in force.

## 7. Evidence and binding requirements

### 7.1 Evidence roles

Top-level `evidence` uses the core `EvidenceRef` shape. This contract defines the following roles:

| Role | Required when | Digest and media type | Purpose |
|---|---|---|---|
| `inventory` | Every `completed` run | `inventoryDigest`; `application/json` | Canonical `InventoryEvidence` object containing the server metadata and full tool descriptors. MUST be absent for a non-`completed` run. |
| `transcript` | Every `completed` `live_endpoint` run; OPTIONAL for a failed live attempt | SHA-256 of the exact transcript bytes; `application/json` or `application/x-ndjson` | Raw or structured record of `initialize`, `tools/list`, pagination, and errors. For a completed run, `snapshot.transcriptDigest` MUST equal this digest. For a failed attempt it contains the actual partial exchange and has no snapshot digest to match. |
| `attempt` | Not an evidence role in version 1.0 | The `Attempt` object is carried in `result.value`; its canonical digest is the subject digest. | No separate attempt evidence artifact is defined or required. |
| `external_report` | When `policy.parameters.requireExternalReport` is true; otherwise OPTIONAL | SHA-256 of the exact report bytes; for example `application/sarif+json`, `application/json`, or `text/html` | A SARIF, JSON, HTML, or other external report. |
| `package_binding` | OPTIONAL for `live_endpoint` | Core rules; assessment-record evidence uses `recordId` | A deployment or build attestation that may bind an endpoint observation to a package under the consumer's trust policy. |

For non-record evidence, `recordId` MUST be absent. For assessment-record evidence, `recordId` is REQUIRED and MUST agree with the digest and any record URN.

Evidence URIs are locators or URNs. Verification is offline. A consumer MUST NOT dereference an HTTP, HTTPS, FTP, or other network URI while verifying. Missing required evidence produces `indeterminate`; a digest mismatch produces `invalid`.

### 7.2 External reports

An external report is supplementary. It MUST NOT replace `result.value.tools`, `findings`, `score`, `summary`, or `coverage`, and its contents MUST NOT change the outcome computed in Section 6.

When `requireExternalReport` is true:

- at least one `external_report` MUST be present and resolve;
- its digest and media type MUST verify;
- any authentication or currentness requirement imposed by the trust policy MUST be satisfied; and
- absence or unavailability produces `indeterminate`, while a digest or metadata mismatch produces `invalid`.

A conflict between a report's prose and the run result is not resolved by preferring the report. The consumer's trust policy MAY reject the record or require review, but the contract's deterministic outcome remains the one computed from the run.

### 7.3 Binding summary

| Question | `static_package` | `live_endpoint` |
|---|---|---|
| What does the subject digest bind? | The exact package bytes, image manifest, or canonical source manifest. | For a completed run, the canonical snapshot of one session, including inventory, transcript digest, endpoint, transport, and time. For a failed attempt, the canonical attempt object, including endpoint, transport, attempt time, operation, and failure reason. |
| What does it not bind? | Runtime-fetched dependencies, execution, or a deployed endpoint. | Server code, package, host, behaviour outside the session or attempt, or a completed inventory for a failed attempt. |
| What must the relying party supply? | The expected package digest and representation type, or a verified binding. | For a completed run, the expected snapshot digest or the run from which it can be verified. For a failed attempt, the expected attempt digest or the run from which it can be verified. Any required endpoint-to-package binding must be supplied separately. |
| Can a package claim be satisfied by an endpoint-only record? | Not applicable. | No. The consumer returns `unbound` unless a separate verified binding exists. |

## 8. Lifecycle, supersession, and conflict

### 8.1 Lifecycle and link validity

The core lifecycle rules apply. In addition:

- A `live_endpoint` run and any decision that cites it MUST have `lifecycle.expiresAt`. The decision's `expiresAt` MUST NOT be later than the run's `expiresAt` when the run has one. This applies to failed-attempt runs as well as completed snapshots.
- A `static_package` run or decision MAY omit `expiresAt`. A policy that requires fresh ruleset evaluation SHOULD set an expiry or `maxObservationAgeSeconds`.
- A withdrawn run MUST NOT support a decisive outcome. A withdrawn decision is a retraction and its outcome MUST be ignored.
- Supersession is permanent. An expired, superseded, or withdrawn superseder does not revive the record it replaced.
- A decision offered as a current verdict MUST itself be current. A superseded decision can remain historical evidence only when the contract and trust policy allow it.

Every `supersedes` entry is a lifecycle link. The link is valid only when the referenced record is supplied, is structurally valid and authenticated as required by the core, and has the same issuer, `kind`, and supersession scope as the superseding record. A `lifecycle.state = "withdrawn"` record MUST have at least one valid `supersedes` entry; its subject, result, claim, policy, and other scope-bearing content MUST reproduce the referenced record except for issuance metadata and changes required by the envelope. A self-reference, an unknown target, a duplicate entry, a cross-issuer target, or a cross-scope target is `invalid` and MUST NOT affect currentness. A withdrawal does not turn the referenced record into negative evidence.

A run or decision is current at time T only when all core conditions hold: `issuedAt` is not beyond permitted clock skew; state is `active`; T precedes `expiresAt` when present; no valid same-issuer, same-kind, same-scope record lists it in `supersedes`; and trust-policy freshness requirements are met. For a live-endpoint decision, those freshness requirements include `maxObservationAgeSeconds` under Section 6.3. A record whose currentness fails is `stale`, not a different outcome.

### 8.2 Supersession scope

Scope equality is computed over the RFC 8785 canonical JSON of the objects below. The scope is not stored in the record.

A scope key is a contract-defined projection. Individual outcome-relevant members read back from `result.value`, such as the run's `observationMode` and the decision conflict's `rulesetDigest`, are permitted. The wholesale `result.value` object, `decision.outcome`, the record `id`, `issuedAt`, timestamps, coverage, and lifecycle state are excluded. A projected member does not make the whole payload part of the scope.

**Run supersession scope:**

```text
{
  "issuer": issuer,
  "contract": {"id": contract.id, "digest": contract.digest},
  "result": {"type": result.type, "typeVersion": result.typeVersion},
  "subject": {"role": role, "kind": kind, "type": type, "digest": digest},
  "observationMode": observationMode,
  "method": {"id": method.id, "version": method.version, "digest": method.digest},
  "inputs": sort_by_role_type_digest([{"role": role, "type": type, "digest": digest}, ...])
}
```

`run.status`, timestamps, coverage, the wholesale `result.value`, and lifecycle state are excluded. The `observationMode` member is a projection of `result.value.observationMode`, not the whole result. The ruleset is included through `inputs` when present. A corrected run can supersede an earlier run of the same observation and method; a different endpoint snapshot or failed-attempt digest is a different scope.

**Decision supersession scope:**

```text
{
  "issuer": issuer,
  "contract": {"id": contract.id, "digest": contract.digest},
  "claim": {"predicate": claim.predicate, "parameters": claim.parameters},
  "policy": {"id": policy.id, "digest": policy.digest},
  "subject": {"role": role, "kind": kind, "type": type, "digest": digest}
}
```

The cited run id, decision result, outcome, timestamps, and lifecycle state are excluded. A corrected decision can therefore supersede an earlier decision that cites a different run of the same package and ruleset. For a live endpoint, a different snapshot or failed-attempt digest is a different scope.

A superseding record MUST have the same issuer, kind, and scope, and each lifecycle link MUST satisfy Section 8.1. A record cannot supersede another issuer's record.

### 8.3 Conflict scope

Conflict is cross-issuer and applies to decisions only. There is no run conflict scope in version 1.0: two runs are observations and do not conflict, even when their findings differ. Two current, authenticated decisions conflict when they have the same conflict scope and opposite decisive outcomes. `inconclusive` never conflicts.

The conflict scope is:

```text
{
  "contract": {"id": contract.id, "digest": contract.digest},
  "claim": {"predicate": claim.predicate, "parameters": claim.parameters},
  "policy": {"id": policy.id, "digest": policy.digest},
  "subject": {"role": role, "kind": kind, "type": type, "digest": digest},
  "rulesetDigest": rulesetDigest
}
```

Issuer, method id, method version, method digest, run id, outcome, timestamps, and lifecycle state are excluded. The `rulesetDigest` member is a projection of `decision.result.value.rulesetDigest`. Independent implementations assessing the same immutable package under the same contract, claim, policy, and ruleset therefore conflict when one says `satisfied` and the other says `contradicted`. For a live endpoint, conflict requires the same snapshot digest; a failed-attempt decision is `inconclusive` and therefore never conflicts. Observations at different times do not conflict merely because the endpoint changed.

A consumer MUST return `conflict` and abstain for every member of a conflicting set. It MUST NOT choose the newest, highest-scoring, or locally preferred decision. The issuers resolve the conflict by supersession or withdrawal, or the trust policy designates an authoritative issuer.

## 9. Unknowns, consumer statuses, and gate mapping

### 9.1 Unknown handling

| Condition | Consumer handling |
|---|---|
| Unknown envelope major, or minor above the supported minor | `unsupported` |
| Unknown result type, result-type version, or type/kind mismatch | `unsupported`; never a negative assessment |
| Unknown contract id or version, or unavailable contract bytes | `unsupported` |
| Contract digest, id, version, or media-type mismatch | `invalid` |
| Explicit result schema unavailable | `unsupported` |
| Schema bytes, `$id`, version, or digest inconsistent | `invalid` |
| Unknown member in a closed result, server, tool, finding, summary, snapshot, attempt, decision, claim-parameter, or policy-parameter object | `invalid` |
| Unknown severity, effect, observation mode, or tool assessment token | `invalid` |
| Unknown reason token | Carried as written and ignored for outcome logic; strict reason mode MAY reject it |
| Unknown critical envelope extension | `unsupported` |
| Unknown noncritical envelope extension | Preserved and ignored |
| Missing run or required evidence | `indeterminate` |
| Digest mismatch in subject, evidence, ruleset, policy, snapshot, or failed-attempt object | `invalid` |
| Subject does not match the relying party's expected artifact | `unbound` |
| Unauthorized issuer, method, ruleset, policy, registry, or contract | `untrusted` |
| Decision outcome or derived readback differs from Section 6 | `invalid` |

The schema, openness, extension, and reason-vocabulary declarations are in Section 2.4.

### 9.2 Processing statuses and gate mapping

`unsupported`, `invalid`, `untrusted`, `unbound`, `indeterminate`, `stale`, and `conflict` are consumer processing statuses. They MUST NOT be written into a record as a new `decision.outcome`. `inconclusive` is a valid outcome asserted under this contract; it is not a processing failure.

The default relying-party mapping is:

| Consumer result | Gate action |
|---|---|
| `accepted` + `satisfied` | `pass` |
| `accepted` + `contradicted` | `fail` |
| `accepted` + `inconclusive` | `hold` |
| `invalid`, `unsupported`, `untrusted`, `unbound`, `indeterminate`, `stale`, or `conflict` | `hold` |

An unreachable server, an unavailable ruleset, an unknown result type, and a not-assessed tool MUST NOT be converted into `contradicted`. Missing evidence is not negative evidence.

## 10. Reason codes

The following codes are defined by this contract. The lists are open for forward compatibility; producers SHOULD use the most specific code available.

### 10.1 Run reasons

| Code | Meaning |
|---|---|
| `endpoint_unreachable` | No transport connection could be established to the attempted endpoint. |
| `transport_error` | The connection failed or dropped during the session. |
| `authentication_required` | The endpoint required credentials that were not available. |
| `handshake_failed` | MCP initialization failed or returned an invalid response. |
| `protocol_version_unsupported` | No mutually supported MCP protocol version could be negotiated. |
| `tools_capability_absent` | The server did not advertise the tools capability. |
| `not_mcp_server` | The subject is outside the MCP domain. |
| `enumeration_failed` | `tools/list` failed after a successful handshake. |
| `enumeration_incomplete` | Pagination, a limit, or truncation prevented a complete inventory. |
| `duplicate_tool_name` | The inventory contained duplicate tool names. The run is `cannot_analyse`, not a completed partial inventory. |
| `descriptor_invalid` | A tool descriptor could not be parsed or validated. |
| `descriptor_too_large` | A descriptor exceeded a method limit. |
| `descriptor_unavailable` | No descriptor bytes were available for a listed tool. |
| `ruleset_unavailable` | The pinned ruleset bytes could not be obtained. |
| `ruleset_invalid` | The ruleset did not satisfy Section 4.4. |
| `rule_evaluation_error` | A rule could not be evaluated for a tool. |
| `external_dependencies_unresolved` | A static package's runtime-resolved dependencies were not available. |
| `unsupported_file_type` | A source manifest encountered a symbolic link or special file. |
| `transcript_unavailable` | Required transcript evidence could not be captured. |
| `timeout` | The operation exceeded its deadline. |
| `method_error` | The method failed for an internal reason. |
| `empty_inventory` | A complete inventory contained zero tools. |
| `not_assessed` | Generic not-assessed state when no more specific code applies. |

### 10.2 Decision reasons

| Code | Outcome use |
|---|---|
| `run_not_completed` | `inconclusive`; the cited run is `cannot_analyse`. |
| `not_assessed` | `inconclusive`; the cited run is `out_of_scope`. |
| `ruleset_mismatch` | `inconclusive`; the run used a different ruleset. |
| `run_withdrawn` | `inconclusive`; the cited run is withdrawn. |
| `stale_observation` | `inconclusive`; the run is expired, superseded, or older than policy permits. |
| `freshness_requirement_missing` | `inconclusive`; a live decision lacks `maxObservationAgeSeconds`. |
| `protocol_version_not_allowed` | `inconclusive`; the observed protocol version is outside policy. |
| `allowed_rule_unknown` | `inconclusive`; `allowedRules` names a rule absent from the ruleset. |
| `unrestricted_tool_present` | `contradicted`; at least one non-exempt assessed tool is unrestricted. |
| `finding_at_or_above_fail_on` | `contradicted`; at least one non-exempt finding meets `failOn`. |
| `tool_not_allowed` | `contradicted`; at least one enumerated tool is outside `allowedTools`. |
| `inventory_incomplete` | `inconclusive`; a complete inventory was not obtained. |
| `coverage_insufficient` | `inconclusive`; assessed coverage is below `minAssessedCoverage`. |
| `empty_tool_inventory` | `satisfied` when empty inventories are allowed, otherwise `inconclusive`. |
| `no_tools_in_scope` | `satisfied`; policy exemptions leave no assessed tool to evaluate. |
| `all_tools_restricted` | `satisfied`; every evaluated tool has a non-exempt restriction. |
| `no_findings_at_or_above_fail_on` | `satisfied`; no non-exempt finding meets `failOn`. |
| `all_tools_allowed` | `satisfied`; every enumerated tool is in `allowedTools`. |

## 11. Security and privacy considerations

- **Declared inventory is not behaviour.** A server can lie in `tools/list`, change after enumeration, or perform actions outside its schemas. This contract supports claims about declared tools and recorded findings only.
- **Description and schema poisoning.** Tool descriptions and input schemas are part of `descriptorDigest`. A consumer that evaluates only names can miss a changed description or schema.
- **Endpoint substitution and replay.** DNS, TLS, URLs, and server names are locators. Snapshot and attempt digests, `observedAt`, `attemptedAt`, expiry, `maxObservationAgeSeconds`, and the relying party's expected subject digest reduce replay risk. They do not prove that the endpoint is operated by a particular party.
- **Package/endpoint confusion.** A package digest MUST NOT be presented as an endpoint digest, and an endpoint snapshot MUST NOT be presented as proof of package contents. A verified binding record is required to join them.
- **Runtime dependency substitution.** A package that fetches code at install or run time is not fully bound by its package digest. Such a run MUST report incomplete coverage unless the resolved artifacts are included.
- **Policy and ruleset substitution.** A signer can construct a permissive policy or ruleset and a matching digest. The trust policy MUST authorize policy identities, digests, parameter bounds, and ruleset digests independently of the record.
- **Parser differentials and denial of service.** Producers and consumers MUST reject duplicate JSON members, bound input size, nesting, pagination, schema expansion, and validation time, and contain failures per tool or record. Hitting a limit MUST NOT produce a satisfied outcome.
- **Evidence withholding.** A single run cannot prove that no other inventory or report exists. Consumers that require completeness MUST use source-complete record sets, transparency mechanisms, or independent corroboration.
- **Privacy.** Endpoint URIs, tool names, descriptors, transcripts, and external reports can reveal customer identifiers, internal hostnames, prompts, or secrets. Producers SHOULD use URN locators where disclosure is unnecessary, redact transcript content before publication, and publish only evidence the intended audience may resolve. Digest equality itself can enable correlation.
- **Signatures.** A valid signature proves that an authorized key signed the record. It does not prove that the enumeration occurred, that the method ran, that the inventory was complete, or that the claim is true.

## 12. Examples

Record ids below are computed test vectors: SHA-256 over the RFC 8785 canonical JSON of the complete record with only `id` removed, encoded as `sha256:<hex>`. Non-record digests remain illustrative placeholders, except in Section 12.4: the failed-attempt subject digest is the SHA-256 of the RFC 8785 canonical `Attempt` object shown there, and the decision references the failed run's computed id. Section 12.1 observes a live endpoint and finds one high-severity issue; Section 12.2 applies `no_high_severity_findings` with explicit claim severity and `failOn: "high"` and is `contradicted`. Section 12.3 is a static package fragment. Section 12.4 shows an unreachable endpoint: a valid `cannot_analyse` run and its `inconclusive` decision, with no snapshot, inventory, transcript, or ruleset input.

### 12.1 Complete run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:f39880a4f447d0489c7a718bd9b2fb661b7332d3159b325313594064c4fecc0f",
  "kind": "run",
  "issuer": "https://example.org/mcp-verifier",
  "issuedAt": "2026-12-20T09:00:10Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2026-12-21T09:00:10Z"
  },
  "subjects": [
    {
      "role": "tested",
      "kind": "mcp-server",
      "type": "rep:mcp-endpoint-snapshot",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "https://mcp.example.org/mcp",
      "mediaType": "application/json"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:mcp:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:mcp-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:mcp-server-observation:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "9999999999999999999999999999999999999999999999999999999999999999"
      }
    },
    "value": {
      "observationMode": "live_endpoint",
      "server": {
        "uri": "https://mcp.example.org/mcp",
        "protocolVersion": "2025-06-18",
        "implementation": {
          "name": "example-files",
          "version": "1.4.0"
        },
        "transport": "streamable_http",
        "capabilities": {
          "tools": {
            "listChanged": false
          }
        }
      },
      "tools": [
        {
          "name": "fs_read",
          "descriptorDigest": {
            "alg": "sha256",
            "value": "abababababababababababababababababababababababababababababababab"
          },
          "assessment": "assessed"
        },
        {
          "name": "fs_write",
          "descriptorDigest": {
            "alg": "sha256",
            "value": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"
          },
          "assessment": "assessed"
        }
      ],
      "findings": [
        {
          "tool": "fs_read",
          "rule": "mcp-tool-001",
          "severity": "low",
          "effect": "restrict",
          "message": "Filesystem read is scoped to a configured root."
        },
        {
          "tool": "fs_write",
          "rule": "mcp-tool-002",
          "severity": "high",
          "effect": "restrict",
          "message": "Filesystem write accepts caller-selected paths."
        }
      ],
      "ruleset": {
        "id": "urn:example:ruleset:mcp-baseline",
        "version": "2026-12-01",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        },
        "uri": "https://example.org/rulesets/mcp-baseline-2026-12-01.json",
        "mediaType": "application/json"
      },
      "enumeration": {
        "complete": true
      },
      "inventoryDigest": {
        "alg": "sha256",
        "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
      },
      "snapshot": {
        "endpoint": "https://mcp.example.org/mcp",
        "transport": "streamable_http",
        "observedAt": "2026-12-20T09:00:05Z",
        "inventoryDigest": {
          "alg": "sha256",
          "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
        },
        "transcriptDigest": {
          "alg": "sha256",
          "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        }
      },
      "score": {
        "value": "2",
        "unit": "findings"
      },
      "summary": {
        "toolsEnumerated": 2,
        "toolsAssessed": 2,
        "unrestrictedTools": 0,
        "findingsTotal": 2,
        "findingsBySeverity": {
          "info": 0,
          "low": 1,
          "medium": 0,
          "high": 1,
          "critical": 0
        }
      }
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:aibom:method:mcp-audit",
      "version": "1.2.0",
      "digest": {
        "alg": "sha256",
        "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
      },
      "uri": "https://example.org/methods/mcp-audit-1.2.0"
    },
    "inputs": [
      {
        "role": "ruleset",
        "type": "rep:mcp-ruleset",
        "uri": "https://example.org/rulesets/mcp-baseline-2026-12-01.json",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        },
        "mediaType": "application/json"
      }
    ],
    "startedAt": "2026-12-20T09:00:00Z",
    "endedAt": "2026-12-20T09:00:05Z",
    "coverage": {
      "examined": 2,
      "total": 2,
      "unit": "tools"
    }
  },
  "evidence": [
    {
      "role": "inventory",
      "uri": "urn:aibom:blob:sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "digest": {
        "alg": "sha256",
        "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
      },
      "mediaType": "application/json"
    },
    {
      "role": "transcript",
      "uri": "urn:aibom:blob:sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      },
      "mediaType": "application/x-ndjson"
    },
    {
      "role": "external_report",
      "uri": "https://example.org/reports/mcp-files-2026-12-20.sarif",
      "digest": {
        "alg": "sha256",
        "value": "6666666666666666666666666666666666666666666666666666666666666666"
      },
      "mediaType": "application/sarif+json"
    }
  ]
}
```

### 12.2 Complete decision

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:d9ca0337365002befd30cc0619a5ede862e2865ba362f0511fc31cc06e5bd78c",
  "kind": "decision",
  "issuer": "https://example.org/policy-service",
  "issuedAt": "2026-12-20T09:05:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2026-12-21T09:00:00Z"
  },
  "subjects": [
    {
      "role": "tested",
      "kind": "mcp-server",
      "type": "rep:mcp-endpoint-snapshot",
      "digest": {
        "alg": "sha256",
        "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      },
      "locator": "https://mcp.example.org/mcp",
      "mediaType": "application/json"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:mcp:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:mcp-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:mcp-server-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "8888888888888888888888888888888888888888888888888888888888888888"
      }
    },
    "value": {
      "predicate": "no_high_severity_findings",
      "rulesetDigest": {
        "alg": "sha256",
        "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
      },
      "evaluatedTools": 2,
      "exemptTools": 0,
      "notAssessedTools": [],
      "violatingTools": [
        "fs_write"
      ],
      "violatingFindings": [
        {
          "tool": "fs_write",
          "rule": "mcp-tool-002",
          "severity": "high",
          "effect": "restrict",
          "message": "Filesystem write accepts caller-selected paths."
        }
      ],
      "suppressedFindings": 0,
      "coverage": {
        "examined": 2,
        "total": 2,
        "unit": "tools"
      },
      "score": {
        "value": "1",
        "unit": "findings_at_or_above"
      }
    }
  },
  "claim": {
    "id": "claim-mcp-files-001",
    "predicate": "urn:aibom:claim:mcp:no-high-severity-findings:1",
    "asserter": "https://example.org/publisher",
    "parameters": {
      "severity": "high"
    }
  },
  "observations": [
    {
      "id": "sha256:f39880a4f447d0489c7a718bd9b2fb661b7332d3159b325313594064c4fecc0f",
      "uri": "urn:aibom:record:sha256:f39880a4f447d0489c7a718bd9b2fb661b7332d3159b325313594064c4fecc0f",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:aibom:policy:mcp-review:1",
    "uri": "https://example.org/policies/mcp-review-1.0.json",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "7777777777777777777777777777777777777777777777777777777777777777"
    },
    "parameters": {
      "ruleset": {
        "id": "urn:example:ruleset:mcp-baseline",
        "version": "2026-12-01",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        }
      },
      "failOn": "high",
      "allowedTools": [],
      "allowedRules": [],
      "minAssessedCoverage": "1",
      "maxObservationAgeSeconds": 86400,
      "requireCurrentRun": true,
      "allowPartialInventory": false,
      "requireNonEmptyInventory": false,
      "requireExternalReport": false,
      "allowedProtocolVersions": [
        "2025-06-18"
      ]
    }
  },
  "decision": {
    "outcome": "contradicted",
    "reasons": [
      "finding_at_or_above_fail_on"
    ],
    "coverage": {
      "examined": 2,
      "total": 2,
      "unit": "tools"
    }
  }
}
```

### 12.3 Immutable package subject variant

The following fragments show the normative differences for a static package run. They are fragments, not a complete record.

```json
{
  "subjects": [
    {
      "role": "tested",
      "kind": "mcp-server",
      "type": "rep:mcp-package",
      "digest": {
        "alg": "sha256",
        "value": "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
      },
      "locator": "pkg:npm/@example/files@1.4.0",
      "mediaType": "application/gzip"
    }
  ],
  "run": {
    "inputs": [
      {
        "role": "package",
        "type": "rep:mcp-package",
        "uri": "https://registry.example.org/@example/files/-/files-1.4.0.tgz",
        "digest": {
          "alg": "sha256",
          "value": "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
        },
        "mediaType": "application/gzip"
      },
      {
        "role": "ruleset",
        "type": "rep:mcp-ruleset",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        },
        "mediaType": "application/json"
      }
    ]
  },
  "result": {
    "value": {
      "observationMode": "static_package",
      "server": {
        "uri": "pkg:npm/@example/files@1.4.0",
        "protocolVersion": null,
        "implementation": {
          "name": "example-files",
          "version": "1.4.0"
        },
        "transport": "package"
      }
    }
  }
}
```

A static run has no `snapshot` and no `transcript` requirement. It still requires `inventory` evidence, `inventoryDigest`, `score`, `summary`, `coverage`, and the `ruleset` input. Its subject binds the package bytes, not a running endpoint.

### 12.4 Failed live attempt and its decision

The attempted endpoint was unreachable. The `attempt` object is the only source of the subject digest:

```json
{
  "endpoint": "https://mcp.example.org/mcp",
  "transport": "streamable_http",
  "attemptedAt": "2026-12-20T09:01:04Z",
  "method": "connect",
  "failureReason": "endpoint_unreachable"
}
```

Its RFC 8785 SHA-256 digest is `dab8f8dccc7de1068a244d8f5036ba003338c9fa858496e57975d82f7b57a2ad`. The run contains no `run.inputs`, `evidence`, `snapshot`, `inventoryDigest`, or inventory evidence. The decision cites the run id and computes `inconclusive` with `run_not_completed` followed by `endpoint_unreachable`.

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:a1d44a1b92bcf5a80b4114691328e613c4c398593bcdf7492860a85472d7601b",
  "kind": "run",
  "issuer": "https://example.org/mcp-verifier",
  "issuedAt": "2026-12-20T09:01:10Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2026-12-21T09:01:10Z"
  },
  "subjects": [
    {
      "role": "tested",
      "kind": "mcp-server",
      "type": "rep:mcp-endpoint-attempt",
      "digest": {
        "alg": "sha256",
        "value": "dab8f8dccc7de1068a244d8f5036ba003338c9fa858496e57975d82f7b57a2ad"
      },
      "locator": "https://mcp.example.org/mcp",
      "mediaType": "application/json"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:mcp:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:mcp-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:mcp-server-observation:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "9999999999999999999999999999999999999999999999999999999999999999"
      }
    },
    "value": {
      "observationMode": "live_endpoint",
      "server": {
        "uri": "https://mcp.example.org/mcp",
        "protocolVersion": null,
        "transport": "streamable_http"
      },
      "tools": [],
      "findings": [],
      "enumeration": {
        "complete": false,
        "reason": "endpoint_unreachable"
      },
      "attempt": {
        "endpoint": "https://mcp.example.org/mcp",
        "transport": "streamable_http",
        "attemptedAt": "2026-12-20T09:01:04Z",
        "method": "connect",
        "failureReason": "endpoint_unreachable"
      },
      "score": {
        "value": null,
        "unit": "findings"
      },
      "summary": {
        "toolsEnumerated": 0,
        "toolsAssessed": 0,
        "unrestrictedTools": 0,
        "findingsTotal": 0,
        "findingsBySeverity": {
          "info": 0,
          "low": 0,
          "medium": 0,
          "high": 0,
          "critical": 0
        }
      }
    }
  },
  "run": {
    "status": "cannot_analyse",
    "reasons": [
      "endpoint_unreachable"
    ],
    "method": {
      "id": "urn:aibom:method:mcp-audit",
      "version": "1.2.0",
      "digest": {
        "alg": "sha256",
        "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
      },
      "uri": "https://example.org/methods/mcp-audit-1.2.0"
    },
    "startedAt": "2026-12-20T09:01:00Z",
    "endedAt": "2026-12-20T09:01:04Z",
    "coverage": {
      "examined": 0,
      "total": null,
      "unit": "tools"
    }
  }
}
```

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:134f946a4d5f40efb6f4c9c074608c03ce373777bc66fcf8959d10fe20b6fedc",
  "kind": "decision",
  "issuer": "https://example.org/policy-service",
  "issuedAt": "2026-12-20T09:05:00Z",
  "lifecycle": {
    "state": "active",
    "expiresAt": "2026-12-21T09:00:00Z"
  },
  "subjects": [
    {
      "role": "tested",
      "kind": "mcp-server",
      "type": "rep:mcp-endpoint-attempt",
      "digest": {
        "alg": "sha256",
        "value": "dab8f8dccc7de1068a244d8f5036ba003338c9fa858496e57975d82f7b57a2ad"
      },
      "locator": "https://mcp.example.org/mcp",
      "mediaType": "application/json"
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:mcp:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:mcp-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:mcp-server-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "8888888888888888888888888888888888888888888888888888888888888888"
      }
    },
    "value": {
      "predicate": "no_high_severity_findings",
      "rulesetDigest": {
        "alg": "sha256",
        "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
      },
      "evaluatedTools": 0,
      "exemptTools": 0,
      "notAssessedTools": [],
      "violatingTools": [],
      "violatingFindings": [],
      "suppressedFindings": 0,
      "coverage": {
        "examined": 0,
        "total": null,
        "unit": "tools"
      },
      "score": {
        "value": null,
        "unit": "findings_at_or_above"
      }
    }
  },
  "claim": {
    "id": "claim-mcp-unreachable-001",
    "predicate": "urn:aibom:claim:mcp:no-high-severity-findings:1",
    "asserter": "https://example.org/publisher",
    "parameters": {
      "severity": "high"
    }
  },
  "observations": [
    {
      "id": "sha256:a1d44a1b92bcf5a80b4114691328e613c4c398593bcdf7492860a85472d7601b",
      "uri": "urn:aibom:record:sha256:a1d44a1b92bcf5a80b4114691328e613c4c398593bcdf7492860a85472d7601b",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:aibom:policy:mcp-review:1",
    "uri": "https://example.org/policies/mcp-review-1.0.json",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "7777777777777777777777777777777777777777777777777777777777777777"
    },
    "parameters": {
      "ruleset": {
        "id": "urn:example:ruleset:mcp-baseline",
        "version": "2026-12-01",
        "digest": {
          "alg": "sha256",
          "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        }
      },
      "failOn": "high",
      "allowedTools": [],
      "allowedRules": [],
      "minAssessedCoverage": "1",
      "maxObservationAgeSeconds": 86400,
      "requireCurrentRun": true,
      "allowPartialInventory": false,
      "requireNonEmptyInventory": false,
      "requireExternalReport": false,
      "allowedProtocolVersions": [
        "2025-06-18"
      ]
    }
  },
  "decision": {
    "outcome": "inconclusive",
    "reasons": [
      "run_not_completed",
      "endpoint_unreachable"
    ],
    "coverage": {
      "examined": 0,
      "total": null,
      "unit": "tools"
    }
  }
}
```

## Appendix A. Candidate implementations (non-normative)

The following are candidate method implementations only. They are not required, endorsed, or assumed to exist with the stated properties:

- an MCP client that performs `initialize`, follows `tools/list` pagination, and records the raw exchange as the transcript;
- a static analyzer for Node.js or Python MCP server packages that extracts declared tool descriptors and records source references;
- a wrapper that emits SARIF or JSON as `external_report` while keeping the contract's run result authoritative;
- a sandboxed launcher that starts a package and then performs a live enumeration. Such a run is still `live_endpoint`; the launch record can be supplied as `package_binding` evidence if the trust policy accepts it.

## Appendix B. Open publication choices

1. Whether the identifiers remain under `urn:aibom:` and the media types under `application/vnd.aibom.*`, or move to a standards-body namespace.
2. Whether the normative contract should be accompanied by a machine-readable JSON Schema bundle for the observation, decision, ruleset, and policy parameter objects, and what those schema digests should be.
3. Whether a later major version should permit multiple cited runs and define aggregation, or keep exactly one observation per decision.
4. Whether the five-level severity vocabulary should remain fixed, or a ruleset should be able to declare its own ordered vocabulary.
5. Whether `allowedTools` exemptions should be name-only, as in this draft, or require a `descriptorDigest` so that a changed tool is not silently exempt.
6. Whether `transcript` should be mandatory for every live run, or optional with a redacted-inventory alternative for privacy-sensitive deployments.
7. Whether static package review and live endpoint review should remain one contract or become two contracts with a shared decision vocabulary.
8. Whether an empty complete inventory should be a vacuous pass by default, or `requireNonEmptyInventory` should default to true for high-assurance deployments.
9. Whether cross-issuer conflict is appropriate for immutable package decisions, or conflict should be issuer-scoped with an explicit authoritative-issuer rule.
10. Whether `external_report` should be mandatory for a baseline high-assurance profile, and which report media types and signature requirements should apply.
11. Whether later versions should add sandboxed tool-invocation probes, and how those observations should be bound without implying package identity.
12. The exact MCP protocol versions and transport tokens that a baseline policy should allow.

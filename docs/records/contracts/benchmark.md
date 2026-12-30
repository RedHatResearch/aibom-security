# Benchmark assessment contract

**Envelope specification:** [AI-BOM Assessment Record v1](../assessment-record-v1.md)

This document is the normative benchmark assessment contract for that envelope; the envelope owns generic record structure, resolution, trust, and lifecycle mechanics.

**Status:** Draft for review under issue #78. This is not a standard and implies no endorsement by a standards body. All `urn:aibom:` identifiers, schema URIs, and media types are proposed names.

**Contract identifier:** `urn:aibom:contract:benchmark:1`  
**Contract version:** `1.0`  
**Envelope:** `urn:aibom:assessment-record:1`, `envelopeVersion` `1.0`  
**Record media type:** `application/vnd.aibom.assessment-record+json`

## 1. Purpose and scope

This contract governs benchmark assessments of a model or other system under test. A benchmark assessment has two separable parts:

1. a **run** records that an identified harness and evaluation method executed a pinned benchmark revision against a digest-bound subject and produced typed metric observations; and
2. a **decision** applies an identified claim and assessment policy to one or more cited runs and records a policy outcome.

A run is evidence about what was executed and observed. A decision is a judgment relative to a claim and policy. Neither establishes by itself that a model is generally capable, safe, or better than another model.

This contract defines:

- the benchmark run and decision result types and their payload semantics;
- required subject, method, harness, configuration, dataset, and benchmark bindings;
- metric values, units, directions, sample counts, coverage, and optional uncertainty;
- claim predicates `metric_at_least`, `metric_at_most`, and `no_regression_beyond`;
- assessment-policy parameters and a deterministic outcome procedure; and
- supersession scope, conflict scope, lifecycle, versioning, and unknown-feature handling.

This contract does not define a benchmark, a metric implementation, a universal score scale, a policy language, a trust root, or a certification scheme. It does not make a threshold appropriate. A consumer's trust policy MUST authorize the contract, policy identity or digest, issuers, and any parameter bounds.

Candidate tools and formats, including HELM, Inspect AI, Every Eval Ever (EEE), and lm-evaluation-harness, are **non-normative examples**. Naming them does not require, endorse, or certify any tool.

## 2. Conventions and terminology

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**, **SHOULD NOT**, **RECOMMENDED**, **NOT RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in BCP 14 [RFC2119] [RFC8174] when, and only when, they appear in all capitals.

The primitive forms are those of the core envelope:

| Form | Meaning |
|---|---|
| `URI` | RFC 3986 absolute URI. A URN is not implicitly dereferenceable. |
| `Version` | `MAJOR.MINOR`, for example `"1.0"`. |
| `Digest` | `{"alg": Token, "value": Hex}`. Version 1 requires `sha256` and 64 lowercase hexadecimal characters. |
| `RecordId` | `ALG + ":" + HEX`, for example `sha256:` followed by 64 lowercase hexadecimal characters. |
| `Token` | `^[a-z][a-z0-9_.-]*$`. |
| `Decimal` | A JSON string matching `^-?(0\|[1-9][0-9]*)(\.[0-9]+)?$`. It is not a JSON number and cannot express NaN or infinity. |
| `uint` | A JSON integer from 0 through 2^53-1. |
| `DateTime` | RFC 3339 date-time with an explicit offset. |

Fractional measurements and thresholds MUST use `Decimal`. Coverage counts MUST use `uint`. Semantic equality MUST NOT depend on binary floating-point behavior.

Decimal comparison and equality are distinct:

- every threshold, margin, coverage, uncertainty-bound, and ordering comparison uses exact numeric decimal comparison, so `"0.70"` and `"0.7"` compare equal;
- every readback equality uses exact string equality. A repeated Decimal MUST reproduce the source string exactly; `"3.1"` and `"3.10"` are not equal readbacks even though they are numerically equal; and
- a computed `delta` uses exact decimal arithmetic and MUST be serialized in canonical decimal form: no leading zeroes in the integer part except the single zero in `"0"`, no trailing zeroes in the fractional part, and `"0"` for zero. A decision's `delta` readback MUST equal that canonical string exactly.

The same rules apply to policy thresholds, `minimumCoverage`, baseline values, and deltas. No comparison or equality may use binary floating point, an epsilon, rounding, or a lexical ordering of Decimal strings.

A **locator** helps find bytes. An **identifier** or **digest** identifies semantics or bytes. A locator never substitutes for a digest when subject or evidence binding is required.

An **observation** is the run's method, inputs, status, coverage, and typed result. An **outcome** is the decision's `satisfied`, `contradicted`, or `inconclusive` judgment. A score is an observation, not an acceptance decision.

## 3. Artifact identifiers

Result type, result schema, assessment contract, registry, and assessment policy are distinct artifacts. They MUST NOT be collapsed into one version number.

| Artifact | Identifier | Version | Record kind |
|---|---|---|---|
| Envelope | `urn:aibom:assessment-record:1` | `1.0` | both |
| Run result type | `urn:aibom:result:benchmark-run:1` | `1.0` | `run` |
| Decision result type | `urn:aibom:result:benchmark-decision:1` | `1.0` | `decision` |
| Run result schema | `urn:aibom:schema:benchmark-run:1` | `1.0` | validates run `result.value` only |
| Decision result schema | `urn:aibom:schema:benchmark-decision:1` | `1.0` | validates decision `result.value` only |
| Assessment contract | `urn:aibom:contract:benchmark:1` | `1.0` | both |
| `metric_at_least` predicate | `urn:aibom:benchmark:predicate:metric_at_least:1` | predicate semantics version 1 | `decision` |
| `metric_at_most` predicate | `urn:aibom:benchmark:predicate:metric_at_most:1` | predicate semantics version 1 | `decision` |
| `no_regression_beyond` predicate | `urn:aibom:benchmark:predicate:no_regression_beyond:1` | predicate semantics version 1 | `decision` |

The final major component of each result-type, schema, and contract URI MUST agree with the major component of its exact version. Resolution is by exact version, never "latest".

A result type registered for `run` MUST NOT appear in a `decision`, and a decision result type MUST NOT appear in a `run`.

This contract permits no schema-less mode. A conformant record MUST carry `result.schema`, and the schema URI, version, and digest MUST be authorized by the trusted contract or registry entry. The schema MUST be JSON Schema draft 2020-12, its `$id` MUST equal `schema.uri`, and `schema.digest` MUST cover the exact schema-document bytes. A schema validates only `result.value`, not the envelope.

A registry is optional when the consumer possesses the trusted contract. A registry entry supplies discovery information; it does not supply missing contract semantics or make a contract trusted.

For the core contract-declaration requirements, this contract declares:

- the run and decision result types and versions in the table above, with no schema-less mode and only the schema digests authorized by the trusted contract or registry entry;
- closed result payloads as specified in Section 15.3, with the open positions enumerated there and no arbitrary vendor-extension member in `result.value`;
- open reason-code vocabularies under Section 11.1;
- a deterministically recomputable decision procedure under Section 10; and
- the run and decision supersession scopes in Sections 13.2 and 13.3 and the decision conflict scope in Section 13.4.

## 4. Envelope requirements

### 4.1 Run

A benchmark run MUST contain:

- `envelope`, `envelopeVersion`, `id`, `kind: "run"`, `issuer`, `issuedAt`, `lifecycle`, `subjects`, `result`, and `run`;
- exactly one subject with role `tested`, as defined in Section 5;
- a `result` of type `urn:aibom:result:benchmark-run:1`, `typeVersion` `1.0`, an authorized `schema`, and a `value` satisfying Section 6; and
- a `run` member with `status`, `method`, required `inputs`, `coverage`, and, when required, `reasons`.

A run MUST NOT contain `claim`, `observations`, `policy`, or `decision`. It carries no policy outcome.

`contract` is OPTIONAL on a run under the core envelope. A run SHOULD carry this contract reference. If present, it MUST identify this contract by id, version, and digest. A run that omits it MUST NOT support a decision merely because this decision contract exists or because the run appears to satisfy this contract's payload rules. A contract-less run can support a decision only when all of the following hold:

1. the consumer's trust policy permits contract-less observations;
2. the selected registry or trusted contract set establishes the run's result type, exact result-type version, and schema; and
3. this decision contract accepts that result type, exact version, and schema.

Because this contract permits no schema-less mode, a contract-less run MUST still carry an authorized `result.schema`. If those conditions cannot be established, the consumer returns `unsupported`; a missing required contract, a digest mismatch, or an id/version mismatch follows the core resolution rules. The decision contract MUST NOT unilaterally supply the missing run semantics.

### 4.2 Decision

A benchmark decision MUST contain:

- `envelope`, `envelopeVersion`, `id`, `kind: "decision"`, `issuer`, `issuedAt`, `lifecycle`, `subjects`, `contract`, `result`, `claim`, `observations`, `policy`, and `decision`;
- exactly one subject with role `tested`, matching the assessed subject;
- `contract` identifying this contract by id, version, and digest;
- a `result` of type `urn:aibom:result:benchmark-decision:1`, `typeVersion` `1.0`, an authorized `schema`, and a `value` satisfying Section 7;
- a claim satisfying Section 8;
- one or more observation references satisfying Section 9; and
- a policy satisfying Section 9 and a `decision` member satisfying Section 10.

A decision MUST NOT contain a `run` member.

The decision issuer MAY differ from the run issuer. A consumer MUST authenticate and authorize each issuer according to its trust policy. A signature on a decision does not prove that the decision issuer executed the benchmark.

## 5. Subject and artifact binding

### 5.1 Tested subject

A benchmark record MUST have exactly one subject with:

```text
role    = "tested"
digest  = Digest, REQUIRED
type    = representation type, REQUIRED
locator = URI, OPTIONAL
```

The representation type states what the digest covers, for example `rep:manifest`, a deployment-manifest type, or another contract-authorized type. Digests of different representation types MUST NOT be compared as though they were equal. A locator-only subject is not bound.

The run payload's `subject` member is a readback of this subject:

```text
SubjectBinding = {
  "type":     string,       // REQUIRED, equals tested subject type
  "digest":   Digest,       // REQUIRED, equals tested subject digest
  "revision": string|null,  // OPTIONAL, nonempty immutable revision, or null
  "locator":  URI           // OPTIONAL, equals tested subject locator when both present
}
```

`revision` identifies the source revision, such as a Hub commit, dataset-style snapshot identifier, or deployment version. A mutable branch or tag MAY be recorded only when the digest supplies the byte binding. The revision is an asserted identifier, not proof of the bytes. The digest, not the revision, is the subject binding.

The core `Subject` has no revision member, so a subject-binding revision has no envelope-level readback. Within a run, `result.value.subject.revision` is an asserted source revision for the tested subject. Within a decision, `result.value.binding.subject.revision`, and a baseline `subject.revision`, are readbacks of the corresponding cited run's `result.value.subject.revision`. An absent revision and an explicit `null` both mean that no revision is asserted and are equivalent for readback and equality. Two non-null revisions MUST be exactly string-equal. A readback that changes a non-null revision, or that adds one when the cited run has none, is `invalid`. `type`, `digest`, and `locator` retain their envelope readback rules; `locator` is compared only when both are present.

For a hosted or closed model with no accessible weights, the subject SHOULD use a deployment-manifest representation that commits to the provider, model identifier, deployment version, and relevant endpoint configuration. Such a record assesses only that tested deployment. It MUST NOT be presented as a weight-level assessment.

Additional subjects MAY be present only with roles other than `tested`. They MUST NOT be used as the tested subject by the decision procedure.

### 5.2 Required run inputs

`run.inputs` MUST contain at least the following roles. Each entry is a `ResourceRef` with `role`, `type`, `digest`, optional `uri`, and optional `mediaType`.

| Role | Required representation | Binding |
|---|---|---|
| `benchmark_definition` | `rep:benchmark-definition` | Exact task definitions, prompts or task templates, splits, and metric definitions used for the run. Digest MUST equal `result.value.benchmark.digest`. |
| `harness_config` | `rep:eval-config` | Effective harness configuration, including generation, sampling, seed, few-shot, and scorer options. Digest MUST equal `result.value.configuration.digest`. |
| `dataset` | `rep:dataset-snapshot` | Exact evaluated dataset content and split. Digest MUST equal `result.value.dataset.digest`. |
| `method` | `rep:method-manifest` | Evaluation protocol and scorer/aggregation manifest. Digest MUST equal `result.value.method.digest`. |

Additional inputs, such as a prompt template, tokenizer, sandbox image, or imported external result, MAY be present. Every artifact that can affect an outcome MUST be digest-bound. An artifact that cannot be identified MUST NOT be an outcome-determining input.

The `uri` member of a `ResourceRef` is a locator only. Verification MUST use the digest and locally provisioned bytes, not a runtime network fetch.

### 5.3 Harness and method identity

`run.method` identifies the code that executed. This contract calls that code the **harness**:

```text
run.method = {
  "id":        URI,       // REQUIRED
  "version":   string,    // REQUIRED, nonempty
  "digest":    Digest,    // REQUIRED, implementation artifact or manifest
  "uri":       URI,       // OPTIONAL locator
  "mediaType": string     // OPTIONAL
}
```

`result.value.harness` MUST equal `run.method` on `id`, `version`, and `digest`. The optional harness `revision` is a source revision and does not replace the digest.

`result.value.method` identifies the evaluation protocol semantics, including task adaptation, prompt construction, scorer, and aggregation:

```text
MethodBinding = {
  "id":      URI,      // REQUIRED
  "version": string,   // REQUIRED, nonempty
  "digest":  Digest    // REQUIRED
}
```

Harness identity and method identity are related but not interchangeable. Two harness builds can implement one method, and one harness can run several methods. A method version is publisher-defined; there is no global ordering of method versions.

## 6. Run result payload

### 6.1 Shape

The run `result.value` has the following logical shape. Objects are closed unless this contract explicitly permits open values.

```text
BenchmarkRunValue = {
  "benchmark":      BenchmarkBinding,       // REQUIRED
  "subject":        SubjectBinding,         // REQUIRED
  "harness":        HarnessBinding,         // REQUIRED
  "method":         MethodBinding,          // REQUIRED
  "dataset":        DatasetBinding,         // REQUIRED
  "configuration":  ConfigurationBinding,   // REQUIRED
  "metrics":        [Metric, ...],          // REQUIRED, nonempty when completed
  "sampleCounts":   SampleCounts,           // REQUIRED
  "externalResults": [ExternalResult, ...]  // OPTIONAL
}

BenchmarkBinding = {
  "id":       URI,      // REQUIRED, benchmark family
  "version":  string,   // REQUIRED, nonempty benchmark release
  "revision": string,   // REQUIRED, nonempty exact content revision
  "digest":   Digest    // REQUIRED, exact benchmark-definition bytes
}

HarnessBinding = {
  "id":       URI,      // REQUIRED
  "version":  string,   // REQUIRED, nonempty
  "revision": string,   // OPTIONAL, nonempty source revision
  "digest":   Digest    // REQUIRED
}

DatasetBinding = {
  "id":       URI,      // REQUIRED
  "revision": string,   // REQUIRED, nonempty
  "split":    string,   // REQUIRED, nonempty
  "digest":   Digest    // REQUIRED
}

ConfigurationBinding = {
  "digest":   Digest    // REQUIRED, effective harness configuration
}
```

`benchmark.version` and `benchmark.revision` are different axes. A version names a release; a revision identifies exact content. Neither replaces `benchmark.digest`.

`dataset.split` is part of the evaluated population. A run over `validation` and a run over `test` are different observations even when the dataset digest is the same.

### 6.2 Metrics

```text
Metric = {
  "name":        Token,                 // REQUIRED, benchmark-scoped metric name
  "slice":       string,                // REQUIRED, nonempty; "overall" for the whole benchmark
  "aggregation": Token,                 // REQUIRED, e.g. mean, median, exact_match, macro_f1, auroc
  "value":       Decimal | null,        // REQUIRED
  "unit":        Token,                 // REQUIRED
  "direction":   "higher_is_better" | "lower_is_better" | "informational",
  "sampleCount": uint,                  // REQUIRED
  "uncertainty": Uncertainty            // OPTIONAL
}
```

The tuple `(name, slice, aggregation)` MUST be unique within a run. A metric name is scoped by the benchmark id, version, revision, and definition digest. The same name in another benchmark or harness does not establish the same metric semantics.

`value` is the observed metric value or `null`. A null value means that no usable value exists. It does not mean zero, failure, or `contradicted`.

`unit` is an opaque identifier for comparison purposes. This contract defines equality and forbids implicit conversion; it does not define every domain unit. In particular:

- `fraction` and `percent` are different units and MUST NOT be converted implicitly;
- `count`, `ms`, `seconds`, `tokens_per_second`, and `log10_lr` have their ordinary meanings when used;
- an unfamiliar unit is permitted only when the pinned benchmark definition and method define its semantics; and
- a decision MUST use the same unit as the selected metric and baseline. A unit mismatch is not resolved by guessing a conversion.

`direction` states whether larger values are better, smaller values are better, or the metric is informational. Only `higher_is_better` and `lower_is_better` metrics can support a decisive benchmark decision.

`sampleCount` is the number of valid sample-level observations contributing to the metric. It MUST be less than or equal to `sampleCounts.scored`. A non-null value requires `sampleCount` of at least 1. A null value MAY have `sampleCount` 0.

`metrics` MUST contain at least one entry when `run.status` is `completed`. It MAY be empty when the run is `cannot_analyse` or `out_of_scope`.

### 6.3 Sample counts and coverage

```text
SampleCounts = {
  "total":     uint | null,  // REQUIRED, selected population; null if unknown
  "attempted": uint,         // REQUIRED, presented for evaluation
  "scored":    uint,         // REQUIRED, produced at least one valid metric observation
  "failed":    uint,         // REQUIRED, attempted but yielded no usable observation
  "skipped":   uint | null   // REQUIRED when total is known; otherwise null
}
```

The following invariants MUST hold:

- `attempted = scored + failed`;
- when `total` is non-null, `skipped` is non-null and `total = attempted + skipped`;
- when `total` is null, `skipped` MUST be null;
- `run.coverage.examined` MUST equal `sampleCounts.scored`;
- `run.coverage.total` MUST equal `sampleCounts.total`; and
- `run.coverage.unit` MUST be `samples`.

`skipped` counts selected samples that were not attempted. `failed` counts attempted samples that produced no usable observation because of an execution, subject, or scorer failure. A refusal or an incorrect answer is a scored result, not a skipped sample.

A decisive decision requires a known, non-zero `total`, sufficient `scored` samples, and the policy's minimum coverage. Partial coverage is not silently treated as full coverage.

### 6.4 Uncertainty

```text
Uncertainty = {
  "method":        Token,     // REQUIRED, e.g. bootstrap_percentile, analytical, external
  "level":         Decimal,   // CONDITIONAL, interval level as a fraction, e.g. "0.95"
  "lower":         Decimal,   // CONDITIONAL
  "upper":         Decimal,   // CONDITIONAL
  "standardError": Decimal,   // OPTIONAL, nonnegative
  "resamples":     uint,      // OPTIONAL
  "seed":          string     // OPTIONAL
}
```

Uncertainty is reported when available. Absence means "not reported", not zero uncertainty.

A metric whose `value` is `null` MUST NOT carry an `uncertainty` member. No uncertainty member is defined for a null metric: `method`, `level`, `lower`, `upper`, `standardError`, `resamples`, and `seed` all require a non-null metric value. A null value MUST NOT be replaced with zero to make an interval or inequality well-formed; the run's reasons explain the missing value.

For a non-null value, if `lower` or `upper` is present, both MUST be present, `level` MUST be present and strictly between 0 and 1, and `lower <= value <= upper` MUST hold using exact numeric decimal comparison. Bounds use the metric's unit. `standardError`, when present, MUST be nonnegative. `resamples` and `seed` describe a resampling procedure; they do not make the interval trustworthy by themselves.

In version 1, uncertainty is informational. It MUST NOT change the deterministic outcome, and a consumer MUST NOT claim a confidence level, statistical significance, or superiority from overlapping or non-overlapping intervals unless a future contract version defines such a procedure.

### 6.5 Run status and reasons

`run.status` has three values:

| Status | Meaning |
|---|---|
| `completed` | The method finished and produced the typed result. A metric value can still be null. |
| `cannot_analyse` | Evaluation was attempted but an error, unavailable input, timeout, or parser failure prevented a usable observation. |
| `out_of_scope` | The subject or benchmark is outside this contract's or method's domain, so no applicable evaluation was performed. |

`cannot_analyse` and `out_of_scope` runs MUST carry at least one `run.reasons` entry. `completed` runs MAY carry reasons, including reasons that explain a null metric or partial coverage.

`startedAt` and `endedAt`, when both present, MUST be ordered. Timestamps are issuer assertions unless a trusted timestamping mechanism is used.

### 6.6 External result references

`externalResults` optionally identifies native artifacts from HELM, Inspect, EEE, or another system:

```text
ExternalResult = {
  "format":        Token | URI,  // REQUIRED: "helm", "inspect", "eee", or a format URI
  "role":          "native_output" | "imported_source" | "published_reference",
  "uri":           URI,          // REQUIRED locator or URN
  "digest":        Digest,       // REQUIRED exact artifact bytes
  "mediaType":     string,       // REQUIRED
  "nativeRunId":   string,       // OPTIONAL native run/evaluation identifier
  "schemaVersion": string,       // OPTIONAL native schema version
  "metricMappings": [MetricMapping, ...] // OPTIONAL
}

MetricMapping = {
  "metric":     MetricSelector, // REQUIRED, selector from Section 8
  "nativeName": string,         // REQUIRED
  "pointer":    string          // OPTIONAL, non-executed locator within the artifact
}
```

- `native_output` is an artifact produced by the harness that executed the run.
- `imported_source` is an artifact the method read to produce the run's metrics. Its digest MUST also appear in `run.inputs` with role `external_result`.
- `published_reference` is contextual evidence. It MUST NOT be the sole basis of a metric value, a baseline, or a decisive comparison.

The format tokens `helm`, `inspect`, and `eee` identify native formats; they are not claims about registered media types. `mediaType` MUST describe the actual artifact. A pointer is documentation, not an instruction to execute content.

An external reference supplies bytes only after digest verification. It does not prove that the external run used the same subject, dataset, harness configuration, or metric implementation.

## 7. Decision result payload

The decision `result.value` carries contract-specific decision detail and derived readback. The authoritative judgment remains `decision.outcome`.

```text
BenchmarkDecisionValue = {
  "state":         "evaluated" | "inconclusive" | "error" | "not_evaluated",
  "binding":       DecisionBinding,       // REQUIRED
  "metric":        MetricSelector,        // REQUIRED
  "score":         Score,                 // REQUIRED
  "baselineScore": Score,                 // CONDITIONAL, required for no_regression_beyond
  "delta":         Decimal | null         // CONDITIONAL, required for no_regression_beyond
}

DecisionBinding = {
  "subject":            SubjectBinding,     // REQUIRED
  "benchmark":          BenchmarkBinding,  // REQUIRED
  "harness":            HarnessBinding,    // REQUIRED
  "method":             MethodBinding,     // REQUIRED
  "dataset":            DatasetBinding,    // REQUIRED
  "configurationDigest": Digest            // REQUIRED
}

MetricSelector = {
  "name":        Token,   // REQUIRED
  "slice":       string,  // REQUIRED
  "aggregation": Token    // REQUIRED
}

Score = {
  "value": Decimal | null, // REQUIRED
  "unit":  Token           // REQUIRED
}
```

`binding` is a readback of the subject run's corresponding values. Every member MUST equal the cited subject run. A mismatch is `invalid`; the readback MUST NOT substitute for resolving the run.

`score` is a readback of the selected metric in the subject run. It is not an independent observation. `score.value` and `score.unit` MUST equal the selected metric's value and unit, using exact string equality for the Decimal readback. If the metric is absent, `score.value` MUST be null and `score.unit` MUST equal the policy unit.

When Section 10.2 stops the procedure because the subject run is not `completed`, `score.value` MUST be null and `score.unit` MUST equal the policy unit. For `no_regression_beyond`, `baselineScore.value` and `delta` MUST also be null, and `baselineScore.unit` MUST equal the policy unit. A run-status mapping is terminal: metric selection, coverage, and baseline steps MUST NOT replace its outcome, state, or reasons.

For `no_regression_beyond`, `baselineScore` MUST equal the selected baseline metric readback, and `delta` MUST be:

- `score - baselineScore` when direction is `higher_is_better`;
- `baselineScore - score` when direction is `lower_is_better`; and
- null when either input is null.

A positive `delta` favors the tested subject. For `metric_at_least` and `metric_at_most`, `baselineScore` and `delta` MUST be absent.

`decision.coverage`, if present, MUST equal the subject run's coverage exactly. It is a readback, not an aggregation across baseline and subject runs. A consumer MUST still resolve the cited runs.

### 7.1 Decision state

`state` preserves distinctions that the core outcome does not carry:

| State | Required meaning |
|---|---|
| `evaluated` | A usable score and all required evidence were available. The outcome is `satisfied` or `contradicted`. |
| `inconclusive` | Evaluation produced evidence, but the policy cannot justify either decisive outcome, for example because coverage is insufficient or a baseline is incompatible. |
| `error` | Evaluation was attempted but an execution, input, harness, or scorer error prevented a usable result. |
| `not_evaluated` | No applicable evaluation was performed, for example because the subject is out of scope or the benchmark does not define the requested metric. |

`evaluated` MUST accompany `satisfied` or `contradicted`. `inconclusive`, `error`, and `not_evaluated` MUST accompany `inconclusive`. `error` and `not_evaluated` are result states, not core outcomes, and MUST NOT be written as `decision.outcome`.

## 8. Claim predicates

`claim.predicate` is a URI. `claim.parameters` MUST contain the complete metric selector and no hidden defaults:

```text
ClaimParameters = {
  "metric": MetricSelector  // REQUIRED
}
```

The threshold, direction, baseline, and coverage requirements belong to `policy.parameters`, not to the claim. This separation allows one run to be judged under different acceptance policies.

### 8.1 `metric_at_least`

The claim is that the selected metric value is greater than or equal to the policy threshold. `baseline` MUST be absent from the policy.

### 8.2 `metric_at_most`

The claim is that the selected metric value is less than or equal to the policy threshold. `baseline` MUST be absent from the policy.

### 8.3 `no_regression_beyond`

The claim is that the selected metric is not worse than the baseline metric by more than the policy's allowed degradation margin. `baseline` is REQUIRED.

The threshold is a nonnegative degradation margin, not a required improvement. A threshold of `"0"` means that the subject must be at least as good as the baseline. Equality with the baseline is not a regression.

### 8.4 Claim source

`claim.asserter` and `claim.source` MAY identify who made the claim and where it appears, for example a model card or BOM. A signature on the decision does not authenticate the asserter's authorship. If the source must authenticate the claim, the source itself MUST be signed or otherwise verified under the trust policy.

## 9. Observations and assessment policy

### 9.1 Observation references

`observations` contains `RecordRef` values with `id`, `mediaType`, and optional `uri`. Every referenced record MUST be a benchmark run of the required type.

For all version 1 predicates, `observations[0]` is the **subject run**. A version 1 decision MUST cite exactly the runs its predicate uses:

- `metric_at_least` and `metric_at_most` MUST cite exactly one run, the subject run;
- `no_regression_beyond` MUST cite exactly two distinct runs, the subject run and the baseline run identified by `policy.parameters.baseline.run`.

Additional observation runs are not permitted in version 1. A decision that references an unavailable run remains readable, but a must-understand consumer returns `indeterminate` rather than accepting its outcome.

### 9.2 Policy shape

```text
Policy = {
  "id":         URI,       // REQUIRED
  "uri":        URI,       // OPTIONAL policy-document locator
  "version":    string,    // REQUIRED, nonempty
  "digest":     Digest,    // REQUIRED
  "parameters": object,    // REQUIRED, complete effective parameters
  "mediaType":  string     // OPTIONAL
}
```

`policy.parameters` MUST contain every outcome-affecting parameter, including materialized defaults. There are no hidden defaults.

If `policy.uri` is absent, the policy is self-contained and its digest is computed over the RFC 8785 canonical JSON of exactly `{"id": ..., "version": ..., "parameters": ...}` with the actual values substituted. If `policy.uri` is present, the digest covers the exact policy-document bytes. Internal digest consistency does not make a policy trusted or appropriate.

### 9.3 Common parameters

All three predicates require:

```text
CommonPolicyParameters = {
  "threshold":          Decimal,  // REQUIRED
  "direction":          "higher_is_better" | "lower_is_better",
  "unit":               Token,    // REQUIRED
  "minimumCoverage":    Decimal,  // REQUIRED, fraction in [0,1]
  "minimumSampleCount": uint      // REQUIRED
}
```

- `direction` MUST equal the selected metric's direction. An `informational` metric cannot support a decisive outcome.
- `unit` MUST equal the selected metric's unit and, for `no_regression_beyond`, the baseline unit.
- `minimumCoverage` is the minimum required value of `examined / total`, expressed as a fraction such as `"0.995"`. It MUST be between 0 and 1 inclusive.
- `minimumSampleCount` is the minimum required `coverage.examined`.

For `metric_at_least` and `metric_at_most`, `threshold` can be any Decimal. For `no_regression_beyond`, `threshold` MUST be nonnegative.

### 9.4 Baseline parameter

`no_regression_beyond` additionally requires:

```text
Baseline = {
  "run":     RecordRef,       // REQUIRED, baseline run
  "subject": SubjectBinding,  // REQUIRED, baseline's tested subject
  "metric":  MetricSelector,  // REQUIRED
  "value":   Decimal | null,  // REQUIRED, readback of baseline metric
  "unit":    Token            // REQUIRED
}
```

The baseline run MUST be present in `observations` and MUST differ from the subject run id. `baseline.subject`, `baseline.metric`, `baseline.value`, and `baseline.unit` MUST match the baseline run's tested subject and selected metric. A mismatch is `invalid` when the baseline run is available.

A baseline is a pinned observation, not a free-floating published number. Version 1 does not permit a literal baseline without a run. A published score can be recorded as `published_reference` evidence, but it MUST NOT be the sole baseline for a decisive `no_regression_beyond` decision.

### 9.5 Policy independence

Thresholds and margins MUST be fixed before the evaluated scores are used to justify them, or derived from an independent baseline and a documented rule. A run MUST NOT be used to choose the threshold that makes that same run pass. A policy digest proves only which parameters were used; it does not prove that they were fixed in advance or are reasonable.

## 10. Deterministic decision procedure

A conformant decision issuer MUST apply this procedure, and a must-understand consumer MUST be able to recompute it. The procedure uses exact decimal arithmetic. It MUST NOT use binary floating point, rounding, an epsilon, or an unstated tie-breaker.

### 10.1 Establish the record and evidence

1. Validate the envelope, record id, contract reference, result types, schemas, claim, policy, and subject binding. If these checks fail, the consumer returns the applicable processing status; it MUST NOT reinterpret the outcome.
2. Resolve `observations[0]` as the subject run. Verify its id, kind, result type, schema, contract compatibility, and issuer trust. If it cannot be resolved, the consumer returns `indeterminate`.
3. Verify that the decision's `binding` equals the subject run's subject, benchmark, harness, method, dataset, and configuration. A mismatch is `invalid`.
4. Verify the required input roles and digest equalities in Section 5.2. A missing required input or a digest mismatch is `invalid`.
5. Verify `result.value.harness` against `run.method`, and verify the subject run's coverage invariants. A violation is `invalid`.

### 10.2 Check subject run status

Check the subject run's status before selecting a metric. Metric presence, value, unit, direction, and coverage are evaluated for decision eligibility only when the subject run is `completed`. The structural validation in Section 10.1 still applies to every run status.

- If `run.status` is `completed`, continue to Section 10.3.
- If `run.status` is `cannot_analyse`, the outcome MUST be `inconclusive`, the state MUST be `error`, and `decision.reasons` MUST include `run_cannot_analyse` and every entry in the run's `run.reasons`. The procedure stops here.
- If `run.status` is `out_of_scope`, the outcome MUST be `inconclusive`, the state MUST be `not_evaluated`, and `decision.reasons` MUST include `run_out_of_scope` and every entry in the run's `run.reasons`. The procedure stops here.

A run with either non-`completed` status MAY have an empty `metrics` array, but that absence is not a metric-selection result and MUST NOT change the mapping above. The decision result uses the null readbacks required by Section 7.

### 10.3 Select the metric

This step applies only to a `completed` subject run. Select the metric whose `(name, slice, aggregation)` exactly equals the claim's metric selector.

- If no metric matches, the outcome MUST be `inconclusive`, with reason `metric_unavailable` or `metric_undefined`, and the state MUST be `not_evaluated` when the benchmark does not define the metric, `error` when a scorer failed, or `inconclusive` otherwise.
- If more than one metric matches, the run is `invalid`.
- If the metric value is null, the outcome MUST be `inconclusive`. The state is `error` when the run reasons identify an execution or scorer failure, `not_evaluated` when the metric is not applicable, and `inconclusive` otherwise.
- If the metric unit differs from `policy.parameters.unit`, the outcome MUST be `inconclusive` with reason `unit_mismatch`.
- If the metric direction is `informational` or differs from `policy.parameters.direction`, the outcome MUST be `inconclusive` with reason `direction_mismatch`.

A `score` readback that differs from the selected metric is `invalid`.

### 10.4 Check coverage

This step applies only to a `completed` subject run. For a decisive outcome, all of the following MUST hold:

- `coverage.total` is non-null and greater than zero;
- `coverage.examined` is greater than or equal to `minimumSampleCount`; and
- `coverage.examined / coverage.total` is greater than or equal to `minimumCoverage`.

The coverage comparison MUST be exact. An implementation MAY compute `examined >= ceil(minimumCoverage * total)`, where `ceil` returns the least integer greater than or equal to the exact decimal product.

If coverage is insufficient, the outcome MUST be `inconclusive`, state `inconclusive`, with `coverage_below_minimum` or `sample_count_below_minimum`. A null metric value MUST NOT be converted into a numeric zero to satisfy coverage.

### 10.5 Resolve the baseline for `no_regression_beyond`

Before comparing values, the baseline run MUST satisfy all of the following:

1. It resolves, has the required type, and has `run.status = "completed"`.
2. Its tested subject and selected metric match `policy.parameters.baseline`.
3. Its coverage satisfies the same `minimumCoverage` and `minimumSampleCount`.
4. It is compatible with the subject run under Section 12. At minimum, benchmark id, version, revision, and definition digest; dataset id, revision, split, and digest; harness id, version, and digest; method id, version, and digest; configuration digest; metric selector; metric unit; and metric direction MUST be equal.
5. Its metric value is non-null and equals `baseline.value`.

If the baseline run is unavailable or not completed, the outcome MUST be `inconclusive`, with state `error` when the baseline could not be evaluated, `not_evaluated` when it was out of scope, and `inconclusive` otherwise. If it is incompatible, the outcome MUST be `inconclusive`, state `inconclusive`, with `baseline_incompatible` or a more specific reason such as `cross_harness_comparison`.

A baseline that cannot be resolved in the consumer's record set produces `indeterminate` at the consumer layer. It MUST NOT be treated as a zero baseline or as evidence of regression.

### 10.6 Compute the outcome

Only when all applicable preconditions hold, compute the outcome as follows.

For `metric_at_least`:

```text
satisfied     iff score >= threshold
contradicted  iff score <  threshold
```

For `metric_at_most`:

```text
satisfied     iff score <= threshold
contradicted  iff score >  threshold
```

For `no_regression_beyond` with `higher_is_better`:

```text
satisfied     iff score >= baseline - threshold
contradicted  iff score <  baseline - threshold
```

For `no_regression_beyond` with `lower_is_better`:

```text
satisfied     iff score <= baseline + threshold
contradicted  iff score >  baseline + threshold
```

The endpoints are inclusive. A score exactly at the allowed boundary is `satisfied`. There is no unstated abstention band in version 1. `inconclusive` arises from missing, inapplicable, or insufficient evidence, not from an arbitrary epsilon around the threshold.

A conformant decision MUST set `state` to `evaluated` for either decisive outcome. A consumer that recomputes a different outcome from a valid record MUST treat the record as `invalid` with reason `outcome_mismatch`.

## 11. Reasons and processing statuses

### 11.1 Reason-code rules

Reason vocabularies are open. A reason explains a run status or decision outcome. A reason MUST NOT change the outcome. An unknown reason in an open vocabulary MUST be carried as written and ignored for decision logic. A consumer MAY apply a separate strict reason-vocabulary policy, but that policy MUST NOT reinterpret the outcome.

### 11.2 Run reasons

The following run reason codes are defined. The list is not closed.

| Reason | Typical status | Meaning |
|---|---|---|
| `benchmark_unavailable` | `cannot_analyse` | Benchmark definition or revision could not be obtained or verified. |
| `dataset_unavailable` | `cannot_analyse` | Dataset bytes or split were unavailable or failed digest verification. |
| `subject_unavailable` | `cannot_analyse` | The tested model or deployment could not be loaded or called. |
| `configuration_invalid` | `cannot_analyse` | Effective configuration was invalid or internally inconsistent. |
| `harness_error` | `cannot_analyse` | The harness failed before producing a result. |
| `scorer_error` | `cannot_analyse` or `completed` | Scoring failed for all or part of the population. |
| `timeout` | `cannot_analyse` | Execution exceeded its declared time budget. |
| `resource_exhausted` | `cannot_analyse` | Memory, storage, accelerator, or another required resource was exhausted. |
| `parse_error` | `cannot_analyse` | A native result or artifact could not be parsed safely. |
| `sandbox_error` | `cannot_analyse` | A required execution sandbox failed. |
| `external_result_unavailable` | `cannot_analyse` | A required imported native result was unavailable or failed verification. |
| `all_samples_failed` | `completed` | The method completed, but no sample yielded a usable observation. |
| `metric_not_produced` | `completed` | The method completed without producing the requested metric. |
| `metric_undefined` | `completed` | The metric is undefined for this benchmark, split, or population, for example an AUROC with one class. |
| `partial_coverage` | `completed` | Some selected samples were skipped or failed. |
| `subject_out_of_scope` | `out_of_scope` | The subject is outside the method's declared domain. |
| `benchmark_not_applicable` | `out_of_scope` | The benchmark does not apply to the subject or claimed capability. |
| `unsupported_modality` | `out_of_scope` | The subject or benchmark uses an unsupported modality. |
| `unsupported_language` | `out_of_scope` | The subject or benchmark uses an unsupported language. |

### 11.3 Decision reasons

The following decision reason codes are defined. The list is not closed.

| Reason | State | Meaning |
|---|---|---|
| `run_cannot_analyse` | `error` | The cited subject run could not produce a usable observation. |
| `run_out_of_scope` | `not_evaluated` | The cited subject run was out of scope. |
| `metric_unavailable` | `inconclusive` or `error` | The selected metric is absent or has no usable value. |
| `metric_undefined` | `not_evaluated` | The benchmark or population does not define the metric. |
| `coverage_below_minimum` | `inconclusive` | Coverage is below `minimumCoverage`. |
| `sample_count_below_minimum` | `inconclusive` | Scored samples are below `minimumSampleCount`. |
| `unit_mismatch` | `inconclusive` | Metric, baseline, and policy units are not identical. |
| `direction_mismatch` | `inconclusive` | Metric direction is informational or differs from policy direction. |
| `baseline_unavailable` | `error` or `inconclusive` | The baseline run or its metric is unavailable. |
| `baseline_coverage_below_minimum` | `inconclusive` | Baseline coverage does not meet the policy minimum. |
| `baseline_incompatible` | `inconclusive` | Baseline and subject observations are not comparable under this contract. |
| `cross_harness_comparison` | `inconclusive` | The comparison would require treating different harness/method configurations as equivalent. |
| `benchmark_mismatch` | `inconclusive` | Benchmark identity, revision, or definition differs. |
| `dataset_mismatch` | `inconclusive` | Dataset identity, revision, split, or digest differs. |
| `method_mismatch` | `inconclusive` | Evaluation protocol or configuration differs. |

An `inconclusive` decision MUST carry at least one reason. A decisive decision MAY carry reasons, but they do not alter the outcome.

### 11.4 Consumer statuses are not outcomes

`unsupported`, `invalid`, `indeterminate`, `untrusted`, `unbound`, `stale`, and `conflict` are consumer processing statuses. They MUST NOT be written as `decision.outcome` or `result.value.state`.

Examples include `unknown_result_type`, `unknown_result_type_version`, `unknown_contract`, `schema_digest_mismatch`, `policy_digest_mismatch`, `outcome_mismatch`, `run_unresolved`, `subject_binding_mismatch`, and `decision_conflict`. A consumer MUST NOT convert these statuses into `contradicted`, `satisfied`, or a newly minted `inconclusive` decision.

The default relying-party mapping is:

| Consumer result | Gate action |
|---|---|
| accepted `satisfied` | pass |
| accepted `contradicted` | fail |
| accepted `inconclusive` | hold / abstain |
| `unsupported`, `invalid`, `indeterminate`, `untrusted`, `unbound`, `stale`, or `conflict` | hold / abstain |

`error`, `not_evaluated`, missing evidence, and unsupported semantics MUST NOT be mapped to fail.

## 12. Comparability and external results

### 12.1 Strict version 1 rule

A decisive comparison under this contract requires the same:

- benchmark id, version, revision, and definition digest;
- dataset id, revision, split, and digest;
- harness id, version, and implementation digest;
- method id, version, and digest;
- effective configuration digest; and
- metric selector, unit, and direction.

Version 1 provides no harness-equivalence mechanism. A comparison that requires treating different harnesses, methods, configurations, benchmark revisions, datasets, or metric implementations as equivalent MUST produce `inconclusive` with `baseline_incompatible`, `cross_harness_comparison`, `benchmark_mismatch`, `dataset_mismatch`, or `method_mismatch` as applicable. A policy MUST NOT override this rule by asserting that two scores are comparable.

This rule applies to baseline comparisons and to any attempted comparison with a published score. It does not prevent a run from recording metrics produced by different harnesses; it prevents those metrics from supporting a decisive comparative claim under this contract.

### 12.2 Native-format references

The following are informative examples of what a native reference should identify. The native formats remain owned by their respective projects.

| Format | Useful native identity and artifact | Comparability cautions |
|---|---|---|
| HELM | Suite and run path, `run_spec.json`, `scenario_state.json`, `stats.json`, or a suite archive; scenario, adaptation method, instructions, and metric configuration. | Scenario and adapter instructions, in-context example selection, tokenizer, perturbations, and metric implementation can change a score with the same scenario name. |
| Inspect AI | `.eval` log or JSON export, eval id, task and task version, model identifier and revision, scorer, epochs, seed, and sandbox/tool configuration. | Task version, solver, scorer, sandbox, tool availability, retries, and epoch aggregation can change the result. |
| EEE | Schema-valid result instance or dataset revision, native evaluation id, EEE schema version, converter identity, and source-run reference. | A community aggregation can contain results from different harnesses and configurations. EEE normalization does not by itself establish comparability. |

For every format, the record MUST identify the exact artifact by digest and SHOULD identify the native run id and schema or converter version. A digest proves byte integrity only. It does not prove relevance, correctness, or independence.

An unknown external format MAY be carried as uninterpreted evidence. It MUST NOT establish a baseline or comparability. If the run's method requires the consumer to parse that format, an unsupported format produces `unsupported` at the consumer layer.

## 13. Scope keys

Scope keys are computed, not asserted. They are RFC 8785 canonical JSON values. Arrays MUST be sorted by their canonical JSON bytes and duplicates removed. For compact comparison, an implementation MAY hash the canonical scope with SHA-256 and compare the resulting `sha256:` identifier.

Scope members are contract-defined projections of record members. A projection selects named members from `result.value`, `decision.result.value`, `claim.parameters`, `policy.parameters`, `run`, or another record member. A scope MUST NOT include:

- the wholesale `result.value` object, as opposed to named members projected from it;
- `decision.outcome`;
- the record id; or
- timestamps and lifecycle state, including `issuedAt`, `lifecycle.state`, `expiresAt`, and `supersedes`.

Metric values and coverage are also excluded. A projection MUST state which members it selects and how absent or null values are represented. A scope MUST NOT include an entire `result.value` merely by wrapping it in another object.

### 13.1 Binding projection

For scope purposes, project a run's binding to:

```text
ScopeBinding = {
  "subject":     {"type": ..., "digest": ...},
  "benchmark":   {"id": ..., "version": ..., "revision": ..., "digest": ...},
  "harness":     {"id": ..., "version": ..., "digest": ...},
  "method":      {"id": ..., "version": ..., "digest": ...},
  "dataset":     {"id": ..., "revision": ..., "split": ..., "digest": ...},
  "configurationDigest": Digest
}
```

Source locators and optional source revisions are excluded. Benchmark and dataset revisions are included because they identify evaluated content. `SubjectBinding.revision` is excluded, but the subject digest is the binding. The method digest is required: two method manifests with the same method id and version are different observation conditions.

For example, the decision supersession scope's `binding` is the following projection of `decision.result.value.binding`, not a copy of the whole decision result:

```json
{
  "subject": {"type": "rep:manifest", "digest": {"alg": "sha256", "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
  "benchmark": {"id": "urn:example:benchmark:mmlu", "version": "1.0", "revision": "2026-11-01", "digest": {"alg": "sha256", "value": "1212121212121212121212121212121212121212121212121212121212121212"}},
  "harness": {"id": "urn:example:harness:inspect", "version": "0.4.12", "digest": {"alg": "sha256", "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"}},
  "method": {"id": "urn:example:method:mmlu-five-shot-exact-match", "version": "1.0", "digest": {"alg": "sha256", "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"}},
  "dataset": {"id": "urn:example:dataset:mmlu", "revision": "2026-11-01", "split": "test", "digest": {"alg": "sha256", "value": "3434343434343434343434343434343434343434343434343434343434343434"}},
  "configurationDigest": {"alg": "sha256", "value": "5656565656565656565656565656565656565656565656565656565656565656"}
}
```

Optional source locators and revisions are absent from this projection rather than encoded as null.

### 13.2 Run supersession scope

A benchmark run's supersession scope is:

```text
{
  "scopeType": "urn:aibom:benchmark:run-supersession-scope:1",
  "issuer": run.issuer,
  "resultType": {"type": run.result.type, "typeVersion": run.result.typeVersion},
  "contract": run.contract or null,
  "subjects": sorted [{role, type, digest}],
  "binding": ScopeBinding,
  "inputs": sorted [{role, type, digest}]
}
```

A rerun with the same scope is a new observation, not an automatic replacement. Replacement requires an explicit `supersedes` link.

### 13.3 Decision supersession scope

A benchmark decision's supersession scope is:

```text
{
  "scopeType": "urn:aibom:benchmark:decision-supersession-scope:1",
  "issuer": decision.issuer,
  "contract": {id, version, digest},
  "claim": {predicate, parameters},
  "policy": {id, version, digest},
  "subjects": sorted [{role, type, digest}],
  "binding": ScopeBinding projected from decision.result.value.binding
}
```

A corrected decision can supersede an earlier decision that cites a different run when the scope is unchanged. A different subject, claim, policy, benchmark, harness, method id, method version, method digest, dataset, or configuration starts a different series.

### 13.4 Decision conflict scope

A benchmark decision's conflict scope is:

```text
{
  "scopeType": "urn:aibom:benchmark:decision-conflict-scope:1",
  "decision": DecisionSupersessionScope,
  "subjectRun": RunSupersessionScope,
  "baselineRun": RunSupersessionScope | null
}
```

The run scopes identify observation conditions, not run instances. Run ids, timestamps, metric values, coverage, and outcomes are excluded. Independent reruns of the same method and inputs therefore share a conflict scope.

Version 1 conflict detection is issuer-scoped because the decision scope contains `issuer`. A trust policy MAY designate an authoritative issuer across issuers, but that is an external trust rule, not a license to pick a preferred outcome.

### 13.5 Run conflict scope

A run carries no `decision.outcome`, so version 1 defines no run conflict scope. Runs with the same run supersession scope are independent observations, not conflicting assertions, and MUST NOT be reduced to a single current run by scope. Their decisions are compared under Section 13.4, which incorporates the subject and baseline run scopes.

## 14. Lifecycle and conflict

### 14.1 Currentness

A record is current at time T only when it is active, unexpired, not superseded, not withdrawn, within the consumer's freshness policy, and its `issuedAt` is not in the future beyond the consumer's permitted clock skew. `expiresAt`, when present, MUST be later than `issuedAt`. Trust-policy freshness requirements apply to both the decision and the cited runs.

A current decision offered as a current verdict MUST itself be current and MUST cite a current subject run. A baseline run MAY be expired or superseded when the policy pins it as historical evidence and the trust policy permits historical baselines. A withdrawn run MUST NOT support a decisive outcome.

Expiry and supersession affect currency, not historical existence. A superseded run can remain valid historical evidence.

### 14.2 Supersession and withdrawal

A superseding record MUST have the same issuer, kind, and supersession scope as its target, using the run scope in Section 13.2 for a run and the decision scope in Section 13.3 for a decision. Only a structurally valid, authenticated record can supersede or withdraw a target. A `supersedes` link whose issuer, kind, or scope differs is not a lifecycle link for that target and MUST be ignored for currentness. Supersession is permanent: expiry, supersession, or withdrawal of the superseding record does not revive the target.

A withdrawal is a new record from the same issuer with `lifecycle.state = "withdrawn"`, `supersedes` containing the target id, and the same kind and scope. A withdrawn record is a retraction, not a negative assessment. A consumer MUST ignore any outcome in a withdrawn decision.

A run withdrawal prevents that run from supporting a decisive outcome. It does not prove that the measured model failed.

### 14.3 Conflict

Two current, authenticated decisions conflict when they have the same conflict scope and opposite decisive outcomes. An `inconclusive` decision does not conflict with another outcome.

A consumer MUST return `conflict` and abstain for each member of a conflicting set. It MUST NOT choose the newest, highest-scoring, or locally preferred decision. The issuer resolves the conflict by supersession or withdrawal, or the trust policy designates an authoritative issuer.

Examples:

- `satisfied` and `contradicted` from independent reruns of the same subject, benchmark, harness, method, dataset, configuration, claim, and policy conflict.
- Different thresholds or policy digests are different scopes and do not conflict.
- Different benchmark revisions, harness digests, datasets, or subjects are different scopes and do not conflict.
- An `inconclusive` rerun does not conflict with a decisive decision, although it may be relevant to a human reviewer.

A consumer sees only the supplied record set. A snapshot cannot reveal a later withdrawal or a conflicting record held elsewhere. A trust policy that requires source freshness MUST provision a complete, fresh record set before verification.

## 15. Versioning and compatibility

### 15.1 Independent axes

The envelope, result type, result schema, contract, assessment policy, benchmark, and native external formats version independently. A benchmark revision change does not by itself change the envelope version. A policy version change does not change the result-type version.

Records pin exact versions. A consumer that does not support an exact version returns `unsupported` rather than substituting a newer or older artifact.

### 15.2 Compatible minor changes

Within major version 1:

- a new envelope member MUST be optional;
- a new result-payload member MUST be optional, and a consumer that does not support it returns `unsupported` for a record that requires its semantics;
- a new reason code, metric name, aggregation token, or external-format token does not require a new envelope major;
- a new claim predicate SHOULD use a new predicate URI and MUST NOT change the meaning of an existing predicate; and
- a schema or contract minor version MUST NOT change the meaning of an existing field or the outcome procedure.

A change to a field's meaning, a required subject or input role, the outcome procedure, scope-key composition, or the core meaning of an outcome requires a new major identifier.

### 15.3 Closed payloads and extensions

This contract uses closed, high-assurance result payloads. Unknown members in objects defined by this contract are `invalid`. All outcome-determining members are required.

The open positions are the metric name, slice, aggregation, unit, and reason-code values; these are scoped by the pinned benchmark and contract rather than treated as unknown object members. `result.value` has no arbitrary vendor-extension member.

Vendor or experimental envelope extensions MUST use the core `extensions` member. An unknown critical extension produces `unsupported`; an unknown noncritical extension is preserved and ignored for assessment logic. An extension MUST NOT change core outcome semantics, the record-id algorithm, or this contract's decision procedure.

## 16. Unknown-feature handling

A consumer MUST NOT guess semantics from a URI's spelling or a payload's shape.

| Condition | Required handling |
|---|---|
| Unknown envelope major or unsupported minor | `unsupported`; abstain. |
| Unknown result type or result-type version | `unsupported` with `unknown_result_type` or `unknown_result_type_version`; abstain. |
| Result type registered for the other kind | `unsupported` with `result_type_kind_mismatch`; abstain. |
| Unknown or unauthorized contract id, version, or digest | `unsupported` or `untrusted`; abstain. |
| Unknown or unauthorized schema digest | `unsupported`; do not substitute another schema. |
| Unknown claim predicate | `unsupported`; abstain. |
| Unknown metric name in a run | Preserve as a benchmark-scoped metric. A decision that selects it and cannot find a usable value is `inconclusive`, not negative. |
| Unknown unit token | Allowed only when the pinned benchmark and method define it. Otherwise `inconclusive` with `unit_mismatch` or `metric_undefined`; never guess a conversion. |
| Unknown reason code | Carry as written and ignore for decision logic. |
| Unknown external format | Preserve as uninterpreted evidence; do not use it for baseline or comparability. If parsing is required, `unsupported`. |
| Unknown critical extension | `unsupported`; abstain. |
| Unknown noncritical extension | Preserve and ignore for assessment logic. |
| Unknown digest algorithm | `unsupported`; do not treat the digest as valid. |
| Missing run or required evidence | `indeterminate` at the consumer layer; abstain. |
| Malformed record, schema failure, id mismatch, or readback mismatch | `invalid`; abstain. |

Unknown semantics produce `unsupported`. Missing evidence produces `indeterminate`. Neither is a negative assessment. An `inconclusive` outcome can only be asserted by a valid decision under a known contract.

## 17. Consumer verification and trust

Before relying on a decision outcome, a consumer MUST:

1. parse UTF-8 JSON safely, reject duplicate members and trailing content, and enforce local resource limits;
2. validate the envelope, result schemas, contract, and record id;
3. verify signatures and map authenticated keys to issuers under its trust policy;
4. bind the tested subject digest and representation to the artifact in front of it;
5. authorize the contract, policy identity or digest, and policy parameter bounds;
6. resolve the cited runs and required evidence from local stores, verifying every digest;
7. verify run bindings, coverage invariants, and decision readback;
8. check expiry, currentness, withdrawal, supersession, and conflict;
9. recompute the deterministic outcome; and
10. only then apply the gate mapping in Section 11.4.

Verification is offline. `result.type`, schema URIs, contract ids, policy URIs, evidence URIs, subject locators, and external-result URIs MUST NOT be dereferenced during verification. Provisioning MAY retrieve artifacts, but it MUST verify their digests before adding them to a local store.

A signature proves that an authorized key signed the exact record content. It does not prove that the benchmark ran, that the score is correct, that the threshold is appropriate, or that the issuer is independent of the model publisher.

A consumer that requires independence MUST express that requirement in its trust policy and obtain evidence for it. A subject publisher's signature is accountability evidence, not independent corroboration.

Parser failures in untrusted checkpoints, native logs, or external artifacts MUST be contained to the affected record. A producer-side parser surprise maps to `cannot_analyse` with a reason. It MUST NOT abort unrelated assessments.

## 18. Security and interpretation limits

- **Policy substitution.** A signer can choose a permissive threshold and a matching digest. Trust policy MUST constrain acceptable policy ids, digests, or parameter bounds.
- **Threshold provenance.** A threshold derived from the evaluated run is circular. High-assurance use SHOULD require a policy timestamp or independent evidence that the policy predates the observation.
- **Evidence withholding.** One favorable run does not prove that no unfavorable run exists. Completeness requirements need source-complete record sets, transparency, or independent corroboration.
- **Replay and freshness.** Subject binding, expiry, supersession, conflict checks, and freshness limits reduce replay risk. `issuedAt` is not a trusted timestamp.
- **Representation confusion.** A manifest digest, model-signing root, raw-file digest, deployment digest, and tensor-subset digest are not interchangeable.
- **Cross-harness comparison.** Equal metric names and values do not establish equal evaluation conditions. Section 12 is a semantic restriction, not a formatting suggestion.
- **Uncertainty.** An interval is only as meaningful as its method and sampling assumptions. Version 1 does not turn it into a pass/fail rule.
- **Hosted models.** A deployment binding does not establish weight identity. Provider-side changes can alter behavior without a new caller-visible revision; the digest and revision must be interpreted accordingly.
- **Privacy.** Locators, native run ids, and digests can reveal repository names, customers, or evaluation targets. Producers SHOULD omit unnecessary locators and publish only evidence that the intended audience may resolve.
- **Resource exhaustion.** Implementations SHOULD bound input size, nesting, schema expansion, native-log parsing, and validation time. Hitting a limit is a per-record failure, not a reason to accept a partial result or abort unrelated work.

## 19. Examples

The following examples are informative, not normative requirements. The complete `id`-bearing examples in Sections 19.1 and 19.2 are real test vectors: each top-level `id` was computed over its example with only the top-level `id` member removed, using RFC 8785 canonical JSON, SHA-256, and the `sha256:` prefix. Section 19.2 references the Section 19.1 run by that verified id. Other digests and identifiers in these examples, including the schema, contract, policy, subject, input, harness, method, and baseline digests, remain illustrative placeholders and do not resolve to published artifacts.

### 19.1 Complete benchmark run

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:47b93ec5d2f15f01696acc93bfc15577ba6b03ba40130ac4509b581a92da91a7",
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
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:benchmark:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:benchmark-run:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:benchmark-run:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      }
    },
    "value": {
      "benchmark": {
        "id": "urn:example:benchmark:mmlu",
        "version": "1.0",
        "revision": "2026-11-01",
        "digest": {
          "alg": "sha256",
          "value": "1212121212121212121212121212121212121212121212121212121212121212"
        }
      },
      "subject": {
        "type": "rep:manifest",
        "digest": {
          "alg": "sha256",
          "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        },
        "revision": "r7",
        "locator": "https://example.org/models/x@r7"
      },
      "harness": {
        "id": "urn:example:harness:inspect",
        "version": "0.4.12",
        "revision": "2f1c9a7",
        "digest": {
          "alg": "sha256",
          "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
        }
      },
      "method": {
        "id": "urn:example:method:mmlu-five-shot-exact-match",
        "version": "1.0",
        "digest": {
          "alg": "sha256",
          "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
        }
      },
      "dataset": {
        "id": "urn:example:dataset:mmlu",
        "revision": "2026-11-01",
        "split": "test",
        "digest": {
          "alg": "sha256",
          "value": "3434343434343434343434343434343434343434343434343434343434343434"
        }
      },
      "configuration": {
        "digest": {
          "alg": "sha256",
          "value": "5656565656565656565656565656565656565656565656565656565656565656"
        }
      },
      "metrics": [
        {
          "name": "accuracy",
          "slice": "overall",
          "aggregation": "mean",
          "value": "0.71",
          "unit": "fraction",
          "direction": "higher_is_better",
          "sampleCount": 14042,
          "uncertainty": {
            "method": "bootstrap_percentile",
            "level": "0.95",
            "lower": "0.701",
            "upper": "0.719",
            "resamples": 1000,
            "seed": "20261220"
          }
        },
        {
          "name": "answer_rate",
          "slice": "overall",
          "aggregation": "mean",
          "value": "0.998",
          "unit": "fraction",
          "direction": "informational",
          "sampleCount": 14042
        }
      ],
      "sampleCounts": {
        "total": 14042,
        "attempted": 14042,
        "scored": 14042,
        "failed": 0,
        "skipped": 0
      },
      "externalResults": [
        {
          "format": "inspect",
          "role": "native_output",
          "uri": "https://example.org/artifacts/eval_01Jexample.eval",
          "digest": {
            "alg": "sha256",
            "value": "7878787878787878787878787878787878787878787878787878787878787878"
          },
          "mediaType": "application/octet-stream",
          "nativeRunId": "eval_01Jexample",
          "metricMappings": [
            {
              "metric": {
                "name": "accuracy",
                "slice": "overall",
                "aggregation": "mean"
              },
              "nativeName": "accuracy"
            }
          ]
        }
      ]
    }
  },
  "run": {
    "status": "completed",
    "method": {
      "id": "urn:example:harness:inspect",
      "version": "0.4.12",
      "digest": {
        "alg": "sha256",
        "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
      }
    },
    "inputs": [
      {
        "role": "benchmark_definition",
        "type": "rep:benchmark-definition",
        "uri": "https://example.org/benchmarks/mmlu/2026-11-01/definition.json",
        "digest": {
          "alg": "sha256",
          "value": "1212121212121212121212121212121212121212121212121212121212121212"
        },
        "mediaType": "application/json"
      },
      {
        "role": "harness_config",
        "type": "rep:eval-config",
        "uri": "https://example.org/runs/eval_01Jexample/config.json",
        "digest": {
          "alg": "sha256",
          "value": "5656565656565656565656565656565656565656565656565656565656565656"
        },
        "mediaType": "application/json"
      },
      {
        "role": "dataset",
        "type": "rep:dataset-snapshot",
        "uri": "https://example.org/datasets/mmlu/2026-11-01/test",
        "digest": {
          "alg": "sha256",
          "value": "3434343434343434343434343434343434343434343434343434343434343434"
        },
        "mediaType": "application/json"
      },
      {
        "role": "method",
        "type": "rep:method-manifest",
        "uri": "https://example.org/methods/mmlu-five-shot-exact-match/1.0.json",
        "digest": {
          "alg": "sha256",
          "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
        },
        "mediaType": "application/json"
      }
    ],
    "startedAt": "2026-12-20T09:00:00Z",
    "endedAt": "2026-12-20T09:28:41Z",
    "coverage": {
      "examined": 14042,
      "total": 14042,
      "unit": "samples"
    }
  }
}
```

### 19.2 Complete decision using `metric_at_least`

This decision applies a 0.70 acceptance threshold to the run above. The threshold is illustrative, not a recommended MMLU threshold.

```json
{
  "envelope": "urn:aibom:assessment-record:1",
  "envelopeVersion": "1.0",
  "id": "sha256:11c9ad4dabfcaaca257c01e15c89b1076f4eb24405157835ad50abe526ca4a87",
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
    }
  ],
  "contract": {
    "id": "urn:aibom:contract:benchmark:1",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    },
    "mediaType": "text/markdown"
  },
  "result": {
    "type": "urn:aibom:result:benchmark-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:benchmark-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "abababababababababababababababababababababababababababababababab"
      }
    },
    "value": {
      "state": "evaluated",
      "binding": {
        "subject": {
          "type": "rep:manifest",
          "digest": {
            "alg": "sha256",
            "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
          },
          "revision": "r7",
          "locator": "https://example.org/models/x@r7"
        },
        "benchmark": {
          "id": "urn:example:benchmark:mmlu",
          "version": "1.0",
          "revision": "2026-11-01",
          "digest": {
            "alg": "sha256",
            "value": "1212121212121212121212121212121212121212121212121212121212121212"
          }
        },
        "harness": {
          "id": "urn:example:harness:inspect",
          "version": "0.4.12",
          "revision": "2f1c9a7",
          "digest": {
            "alg": "sha256",
            "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
          }
        },
        "method": {
          "id": "urn:example:method:mmlu-five-shot-exact-match",
          "version": "1.0",
          "digest": {
            "alg": "sha256",
            "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
          }
        },
        "dataset": {
          "id": "urn:example:dataset:mmlu",
          "revision": "2026-11-01",
          "split": "test",
          "digest": {
            "alg": "sha256",
            "value": "3434343434343434343434343434343434343434343434343434343434343434"
          }
        },
        "configurationDigest": {
          "alg": "sha256",
          "value": "5656565656565656565656565656565656565656565656565656565656565656"
        }
      },
      "metric": {
        "name": "accuracy",
        "slice": "overall",
        "aggregation": "mean"
      },
      "score": {
        "value": "0.71",
        "unit": "fraction"
      }
    }
  },
  "claim": {
    "id": "claim-mmlu-accuracy-floor",
    "predicate": "urn:aibom:benchmark:predicate:metric_at_least:1",
    "asserter": "https://example.org/publisher",
    "parameters": {
      "metric": {
        "name": "accuracy",
        "slice": "overall",
        "aggregation": "mean"
      }
    }
  },
  "observations": [
    {
      "id": "sha256:47b93ec5d2f15f01696acc93bfc15577ba6b03ba40130ac4509b581a92da91a7",
      "uri": "urn:aibom:record:sha256:47b93ec5d2f15f01696acc93bfc15577ba6b03ba40130ac4509b581a92da91a7",
      "mediaType": "application/vnd.aibom.assessment-record+json"
    }
  ],
  "policy": {
    "id": "urn:example:policy:mmlu-accuracy-floor",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "9999999999999999999999999999999999999999999999999999999999999999"
    },
    "parameters": {
      "threshold": "0.70",
      "direction": "higher_is_better",
      "unit": "fraction",
      "minimumCoverage": "0.995",
      "minimumSampleCount": 10000
    }
  },
  "decision": {
    "outcome": "satisfied",
    "coverage": {
      "examined": 14042,
      "total": 14042,
      "unit": "samples"
    }
  }
}
```

The score `0.71` is at least `0.70`; coverage is `14042/14042`, which meets `0.995`; and `14042` meets `minimumSampleCount`. The outcome is therefore `satisfied`. Under a different policy threshold, the same run could be `contradicted`.

### 19.3 `no_regression_beyond` policy and result fragment

Assume the subject run above is compared with baseline run `sha256:3333...`, whose accuracy is `0.70` under the same benchmark, dataset, harness, method, and configuration. The decision's `observations` would contain the subject run first and the baseline run second. The relevant claim, policy, and result details are:

```json
{
  "claim": {
    "id": "claim-mmlu-no-regression",
    "predicate": "urn:aibom:benchmark:predicate:no_regression_beyond:1",
    "parameters": {
      "metric": {
        "name": "accuracy",
        "slice": "overall",
        "aggregation": "mean"
      }
    }
  },
  "policy": {
    "id": "urn:example:policy:mmlu-no-regression",
    "version": "1.0",
    "digest": {
      "alg": "sha256",
      "value": "9999999999999999999999999999999999999999999999999999999999999999"
    },
    "parameters": {
      "threshold": "0.02",
      "direction": "higher_is_better",
      "unit": "fraction",
      "minimumCoverage": "0.995",
      "minimumSampleCount": 10000,
      "baseline": {
        "run": {
          "id": "sha256:3333333333333333333333333333333333333333333333333333333333333333",
          "mediaType": "application/vnd.aibom.assessment-record+json"
        },
        "subject": {
          "type": "rep:manifest",
          "digest": {
            "alg": "sha256",
            "value": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
          },
          "revision": "r6"
        },
        "metric": {
          "name": "accuracy",
          "slice": "overall",
          "aggregation": "mean"
        },
        "value": "0.70",
        "unit": "fraction"
      }
    }
  },
  "result": {
    "type": "urn:aibom:result:benchmark-decision:1",
    "typeVersion": "1.0",
    "schema": {
      "uri": "urn:aibom:schema:benchmark-decision:1",
      "version": "1.0",
      "digest": {
        "alg": "sha256",
        "value": "abababababababababababababababababababababababababababababababab"
      }
    },
    "value": {
      "state": "evaluated",
      "binding": {
        "subject": {
          "type": "rep:manifest",
          "digest": {
            "alg": "sha256",
            "value": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
          },
          "revision": "r7"
        },
        "benchmark": {
          "id": "urn:example:benchmark:mmlu",
          "version": "1.0",
          "revision": "2026-11-01",
          "digest": {
            "alg": "sha256",
            "value": "1212121212121212121212121212121212121212121212121212121212121212"
          }
        },
        "harness": {
          "id": "urn:example:harness:inspect",
          "version": "0.4.12",
          "digest": {
            "alg": "sha256",
            "value": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
          }
        },
        "method": {
          "id": "urn:example:method:mmlu-five-shot-exact-match",
          "version": "1.0",
          "digest": {
            "alg": "sha256",
            "value": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
          }
        },
        "dataset": {
          "id": "urn:example:dataset:mmlu",
          "revision": "2026-11-01",
          "split": "test",
          "digest": {
            "alg": "sha256",
            "value": "3434343434343434343434343434343434343434343434343434343434343434"
          }
        },
        "configurationDigest": {
          "alg": "sha256",
          "value": "5656565656565656565656565656565656565656565656565656565656565656"
        }
      },
      "metric": {
        "name": "accuracy",
        "slice": "overall",
        "aggregation": "mean"
      },
      "score": {
        "value": "0.71",
        "unit": "fraction"
      },
      "baselineScore": {
        "value": "0.70",
        "unit": "fraction"
      },
      "delta": "0.01"
    }
  },
  "decision": {
    "outcome": "satisfied"
  }
}
```

The allowed degradation is `0.02`. For a higher-is-better metric, the subject satisfies the claim when `score >= baseline - threshold`, here `0.71 >= 0.70 - 0.02 = 0.68`. A score of `0.67` would be `contradicted`; a missing or incompatible baseline would be `inconclusive`, not a pass or fail.

## References

- [RFC2119] Bradner, S., "Key words for use in RFCs to Indicate Requirement Levels", BCP 14, RFC 2119.
- [RFC8174] Leiba, B., "Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words", BCP 14, RFC 8174.
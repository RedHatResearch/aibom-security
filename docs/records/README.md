# Evidence records for AI BOM checks

> [!IMPORTANT]
> Status: draft. `provenancebench/records/` holds the machine pack: schemas, fixtures, and the check script. The schemas define validation. Names under `urn:aibom:` are unregistered, nothing is certified, and field names can change.

## What a record is for

One envelope carries every AIBOM record. The envelope is check-agnostic: it knows subjects, digests,
a claim, a policy, an observation and an outcome. It carries no model or tensor semantics and no
check-specific rule. A check declares its domain in `payload.type`, and a profile schema validates
`payload.value`.

Lineage is the first profile written against this envelope. A CVE scan, an MCP tool review, a skills review and a benchmark run use the same envelope with their own profiles.

## Three layers

A record separates the observation, the evaluation and the acceptance of a check.

### Observation

What the check did. A `run` names its inputs and its tool and carries a statistic. A decision points at that run with `observation.run` and repeats the measured value in `observation.score`. Coverage says how much of the population was examined.

### Evaluation

What was asserted and how it was tested. `claim` carries the predicate under test. `payload.value` carries the profile's native result, such as the assessed relation, the calibration and the tool version. A run states a measurement. A decision applies a claim to it.

### Acceptance

The judgment. `policy` names the criterion and `outcome` states what the check concluded against it.

The outcome is relative to the claim and to the policy. The same score can satisfy one policy and sit in the abstention band of another. Case 1 and case 4 below score 3.1 and 0.0 under one band; a different `acceptAt` would move either one. The claim scopes the outcome the same way. "This model descends from that one at some depth" and "this model is the direct parent's child" are different assertions about the same pair of artifacts, and a positive test for one is not a positive test for the other.

Pass, fail and hold are the consumer view. They are one mapping: `satisfied` reads pass, `contradicted` reads fail, and every hold reason reads hold. The record itself keeps `satisfied`, `contradicted` or `inconclusive` plus the reason the gate stopped.

## Core fields

| Field | Meaning |
|---|---|
| `v` | Format version, `urn:aibom:record:2` |
| `id` | RFC 8785 canonical sha256 over the body without `id` |
| `kind` | `run`, `finding`, `decision`, `edge`, `query`, `calibration` or `manifest` |
| `status` | `recorded`, `cannot_analyse`, `out_of_scope` or `withdrawn` |
| `issuer` | The asserting party, as a URI. The record names it; the record does not prove it |
| `issuedAt`, `expires` | Assertion time; optional end of currency |
| `supersedes` | Record ids this record replaces. A superseded record is history, not current |
| `subjects` | Artifacts the record is about. `kind` and `role` are open tokens; `type` is profile-defined, such as `rep:manifest`. A subject binds by `digest` or by `locator`; only a digest binds bytes |
| `inputs` | References to artifacts the check read or compared. Roles are open; the lineage profile uses `candidate`, `reference_set`, `null` and `fit` |
| `payload` | `{type, value}`. `type` selects the profile schema; `value` is the profile's native result |
| `claim` | `{predicate, id?, parameters?}` |
| `observation` | `{run?, score? {value, unit}, coverage?, result?}` |
| `policy` | `{id, uri, version, digest, parameters?}` |
| `outcome` | `satisfied`, `contradicted` or `inconclusive` |
| `reasons` | Open machine codes. They explain a status or an inconclusive outcome; they never change the outcome |
| `evidence` | Record ids cited as evidence. A missing or withdrawn citation holds the decision |
| `coverage` | `{examined, total, unit}` summary. The run stays authoritative |

A decision requires `claim`, `outcome`, `policy` and `observation`. A run requires `inputs` and a `tool` in `payload.value`. The rest is optional at the core.

The gate readback prints each case with its verdict, the resolved run id and the run's
`examined/total`. When the run cannot resolve, it prints `run=unknown` and `coverage=unknown`, so a
consumer sees an evidence gap instead of reading it as a negative result.

A decision whose `payload.type` no schema dispatches holds `unregistered_profile`. The record stays readable: the envelope validates and the payload does not. A consumer may validate the profile itself, or accept the record by policy. A profile is how a check gets domain rules; the envelope never guesses them, and adding one is a schema file plus a registry entry rather than a core change.

## Lineage profile

`payload.type` is `urn:aibom:lineage:1` for a decision and `urn:aibom:lineage-run:1` for its run. The
profile defines these fields, and the gate reads them:

| Field | Meaning |
|---|---|
| `claim.id` | `A1`, `A2`, `A3a`, `A3b` or `A4`: the claim the record assessed |
| `claim.parameters.declared_relation` | `{scheme, term, qualifier?}`. The term is kept verbatim, case preserved |
| `claim.parameters.declared_depth` | `direct`, `any` or `unknown` |
| `claim.parameters.declared_origin` | `explicit` or `inferred` |
| `claim.parameters.declared_completeness` | `complete`, `incomplete` or `unknown` |
| `payload.value.relation` | The assessed relation in the canonical lowercase vocabulary |
| `payload.value.tool` | `{id, version, codeDigest}` of the code that scored |
| `payload.value.calibration` | `status`, `nullDistribution`, `fit`, and a `digest` when the status is `valid` |
| `observation.score` | The measured value and its unit |
| `policy.parameters` | `acceptAt`, `rejectAt` and `unit`: the abstention band in the score unit. The profile documents this field and the gate enforces it |
| `subjects[role=tested]` | One `rep:manifest` digest, plus a `rep:tensor-subset` digest when the outcome is decisive |
| `inputs` | Candidates, exactly one `urn:aibom:rep:catalogue-rows` reference set, and optional null and fit refs |

A recorded lineage decision also requires a tested manifest and at least one candidate. A decisive outcome additionally requires the tested tensor and a candidate tensor. Case 3 carries no tensor, and its run abstains, so the gate stops before the outcome.

The same record is tied to the crosswalk policy. The declared depth must equal the depth the row's
term implies, and the assessed relation must agree with the claim. See the crosswalk policy below.

## Consumer contract

A consumer does five things the record cannot do for itself.

1. Verify the signature against a trust root. DSSE binds a key to the statement. `issuer` names the party that asserts the record, and the trust-root check decides whether that key speaks for that issuer.
2. Bind the subject digest. Recompute the tested `rep:manifest` digest and compare it with `subjects[role=tested]`. A locator helps find a copy; it does not bind one.
3. Check the policy digest and version against the policy you hold. A substituted or stale policy makes the outcome meaningless.
4. Read the outcome, then read the reason the gate gave for a hold.
5. Check `expires`, then currentness: unexpired, un-superseded, un-withdrawn.

A decisive record that is not bound holds. The binding steps are not optional, and an unbound record
is not evidence about the artifact in front of you.

### Strict reason mode

`reasons` stays open in the record: any token is carried as written, and a record's `reasons` never
change the gate's pass, fail or hold. A consumer that wants to reject unknown codes applies a strict
check against the published vocabulary, such as the known codes in the lineage profile, and rejects a
record carrying a code outside it. That rejection is a consumer policy option: it runs beside the
verdict, it does not reinterpret the outcome, and a consumer that does not apply it reads the same
record without the rejection. The gate applies no strict check and never changes its verdict on a
record's reason.

## What the gate does

The gate models the consumer side in `check.py`. It validates the record against the core schema and
the selected profile and reseals `id`. It resolves the run and the cited evidence and applies the
profile rules. For a lineage decision those rules are the pinned crosswalk, the abstention band, the
depth and direction rules, the calibration resolution, the tensor requirement and the run binding.
It then checks binding, issuer, expiry, currentness and conflict, and reads the outcome last. A
decisive decision with no deployed digest holds `unbound`, and so does one whose deployed digest is
not one of its subject digests.

The gate does not authenticate signatures and holds no trust root. `issuer` is a URI it compares between a decision and its run. The trust-root check in step 1 of the consumer contract happens outside the pack. The shipped DSSE envelope carries a placeholder signature; the check reports it as not authenticated.

Hold reasons are open tokens. Common ones are `schema_invalid`, `id_mismatch`, `unregistered_profile`, `policy_digest_mismatch`, `policy_version_mismatch`, `relation_unmapped`, `relation_ambiguous`, `relation_inconsistent`, `directness_unverifiable`, `direction_unverifiable`, `composite_unassessable`, `not_assessable`, `inconclusive`, `run_unresolved`, `evidence_unresolved`, `evidence_withdrawn`, `decision_expired`, `decision_superseded`, `decision_withdrawn`, `decision_conflict` and `unbound`. A decision with status `cannot_analyse` or
`out_of_scope` holds as `status_<status>`, and a cited record with such a status holds as
`evidence_<status>`.

## Cases

| Case | Record | Outcome | Gate read | Why |
|---|---|---|---|---|
| 1, declared training descent at any depth | [case-1.json](case-1.json) with [run-1.json](run-1.json) | `satisfied` | pass (`satisfied`) | score 3.1 against a band of 2 to -2, with the tested manifest and tensor present and the calibration resolving |
| 2, incompatible candidate | [case-2.json](case-2.json) with [run-2.json](run-2.json) | `contradicted` | fail (`contradicted`) | score -2.7 from an exhaustive negative under an equivalent any-depth row |
| 3, insufficient evidence | [case-3.json](case-3.json) with [run-3.json](run-3.json) | `inconclusive` | hold at the run check (`cannot_analyse`) at 0/224 | the run abstains, so the gate stops before the outcome; the decision also names a missing probe, calibration and tensor |
| 4, score inside the band | `provenancebench/records/fixtures/cases/case-4.json` | `inconclusive` | hold (`score_in_abstention_band`) at 224/224 | score 0.0 lies strictly between `rejectAt` -2 and `acceptAt` 2 |

The band endpoints are inclusive. A score equal to `acceptAt` satisfies, a score equal to `rejectAt`
contradicts, and the abstention band is the open interval between them. The check exercises both
endpoints and a score just below `acceptAt`.

Case 4 is the in-band case: the check looked at everything, produced a number, and the policy says
that number decides nothing.

A decisive case is read with the tested manifest supplied as the deployed digest. Without that input
the gate holds `unbound` before the outcome.

## Profiles and subject kinds

The profile schemas live in `provenancebench/records/schema/profiles/`. Lineage covers a decision
and its run.

| Profile | Payload type | Record | Subjects |
|---|---|---|---|
| Lineage decision | `urn:aibom:lineage:1` | `decision` | models |
| Lineage run | `urn:aibom:lineage-run:1` | `run` | models |
| CVE | `urn:aibom:cve:1` | `decision` | packages, infrastructure |
| MCP | `urn:aibom:mcp:1` | `decision` | MCP servers |
| Skills | `urn:aibom:skills:1` | `decision` | skills |
| Benchmark | `urn:aibom:benchmark:1` | `decision` | models, harnesses, datasets |
| Licence | `urn:aibom:licence:1` | `decision` | models (base, candidate) |

`urn:aibom:licence:1` compares the licence of a base model with the licence a derivative declares.
The predicate is `licence_permits_derivative` or `licence_consistent`. The policy declares the sets
that make a zero impossible (`permissive`, `restrictive`), and the gate applies those sets; it names
no licence itself. The score is a violation count: 0 is satisfied, at least 1 is contradicted, and
null is inconclusive. A licence string for one component is BOM metadata and needs no record.

The subject kinds documented in the core schema are `model`, `dataset`, `prompt`, `tool`, `mcp-server`, `harness`, `package`, `infrastructure`, `access-policy` and `skill`. The kind is an open token, so a new kind is a new token rather than a schema change. Roles are open too. `tested`, `candidate`, `reference_set`, `null` and `fit` are the lineage profile's roles and are not required by the core.

## Digest shape

Every digest set has one algorithm key and one value: `{"sha256": "..."}`. `sha256` is the only algorithm today; a second algorithm is a schema change. The representation is a sibling `type` string: `rep:manifest`, `rep:packaging`, `rep:copy`, `rep:tensor-subset`, `rep:family`, `urn:aibom:rep:catalogue-rows`, `urn:aibom:rep:comparability-class`, and the offered `rep:oms-root`. `pk1`, `ws1`, `copy1` and `family1` are not keys.

A subject, a `ref`, an edge node and the model-copy payload each carry their own type. A tool code digest, a policy digest and a calibration digest carry no representation type.

The tested `rep:manifest` digest and the OMS root have different byte definitions. `rep:manifest` is
the SHA-256 over the RFC 8785 canonical JSON of the list of `{path, sha256}` entries for the model
files, sorted by `path`. The OMS root is the SHA-256 over the concatenated raw leaf digests in
name-sorted order, per [OMS v1.0 section 6.5.1](https://github.com/ossf/model-signing-spec/blob/main/spec/v1.0.md#651-root-digest-algorithm);
the root is always SHA-256 even when the leaf files use another hash. The two values differ because
one hashes canonical JSON text and the other hashes raw digest bytes. A consumer holding an OMS root
matches it only against a `rep:oms-root` subject; matching a `rep:manifest` subject needs a
`rep:manifest` computation. A record can carry both, and a consumer can recompute each from the same
file list. [subject-oms-root.json](subject-oms-root.json) carries both, paired with the same manifest
that case 1 tests, and the check asserts the two digests differ.

The lineage profile caps a decision at two subjects, so an OMS root joins in two hops. The root
names the subject record, and that record's manifest digest names the decision. The check asserts
that the paired manifest equals the tested manifest in case 1.

## Identity and locators

The digest is the identity. A locator is a join key: it helps a reader find the copy, and it never substitutes for the digest. A locator is either an object or a string, on a subject and on a ref alike: `{"repo": "https://huggingface.co/example/x", "revision": "r7"}` names a Hub copy, and `"https://example.org/x/r7"` names a live endpoint. The profile decides which keys an object needs; `repo`, `revision`, `uri`, `path` and `versionId` are examples. A subject with a locator and no digest is legal at the core, and it does not bind bytes.

## Lifecycle

`expires`, `supersedes` and `status: "withdrawn"` are optional. Current means unexpired, un-superseded and un-withdrawn. Supersession is permanent: a superseded record stays out of currentness even if the superseder later expires. Expiry is a separate check on the record being read, and it does not revive a superseded record. A lifecycle link counts only from a sealed, schema-valid decision that shares the target record's issuer.

An override is a new record with `supersedes` naming the old record; the old record is superseded and stays as history. `supersededBy` is derived from the superseding record and is never stored twice. A decision whose own `status` is `withdrawn` is a retraction, and it withdraws the ids it supersedes.

Withdrawn and superseded differ. A superseded record stays valid history; the gate holds it as `decision_superseded` when it is offered as a verdict, and a decision may still cite it as evidence. A withdrawn record is retracted; the gate holds a decision that cites it with `evidence_withdrawn`.

The gate reads the record set it is given. A snapshot is authoritative by default. A policy may require a source check, which is a consumer step and not something the pack can enforce.

## Coverage and multiple records

Coverage can appear on the run, on the observation and on the decision. The first of those that carries both counts is the one the gate reports, and the run is the authority. A gate read returns the resolved run id and `examined`/`total`, so a consumer sees both the verdict and how much of the population stood behind it.

The catalogue holds many decisions per model. A consumer compares two decisions only when they share a scope: subject, claim, tool and policy. For the lineage profile the scope key is the tested `rep:manifest` digest, the candidate and reference set digests, the assessed relation, the declared scheme, term, qualifier, depth, origin and completeness, `claim.id`, `issuer`, `tool.id`, `tool.version`, `tool.codeDigest`, `calibration.digest` and `policy.digest`. The tensor subset stays out of the key.

Two sealed, schema-valid, same-issuer current decisions that share a scope key and assert opposite
decisive outcomes cannot both stand. The gate holds each with `decision_conflict`, and a consumer
retires one with `supersedes` or `withdrawn` before it shows either. An inconclusive decision asserts
no opposite, so it neither conflicts nor is conflicted.

## Crosswalk policy

The lineage crosswalk is a versioned, content-addressed policy: `urn:aibom:policy:crosswalk`, `provenancebench/records/check.py#CROSSWALK_ROWS`, version `2026-12-15.1`, digest `1b6bb4af5edb064b3dfef82ada64145c7c218ab154517df9d4cd18cccd9d0d60`. `CROSSWALK_ROWS` is authoritative and `policy.uri` names it. Every current lineage decision pins
the profile, and the gate holds a recorded decision whose digest or version differs. Print the
digest with `uv run provenancebench/records/check.py --print-policy-digest`.

Each row carries a ConceptMap-style `equivalence`: `equivalent`, `wider`, `narrower`, `inexact`, `unmatched` or `disjoint`. `satisfied` passes only on `equivalent` or `narrower`; a `wider` row with a positive result holds `directness_unverifiable`. `contradicted` fails only on `equivalent` or `wider` with an exhaustive negative; a `narrower` row with a negative result holds `relation_ambiguous`. `inexact` holds `relation_ambiguous`, and `unmatched` or `disjoint` holds `relation_unmapped`. A row that is blocked by shape holds its own code first.

`claim.parameters.declared_completeness` is recorded on every claim. An A4 row such as a merge holds `composite_unassessable` whether the declaration is complete with one candidate or incomplete or unknown. Claim-table section 7 explains the same rows for a reader.

## Carrier

A record can travel as the predicate of an in-toto Statement v1 with the tested digest as subject,
and `predicateType` is the profile URI, such as `urn:aibom:lineage:1`. DSSE binds a key to the Statement. [carrier-attestation.json](carrier-attestation.json) is the Statement; the machine pack holds the DSSE envelope and a CycloneDX attachment.

The BOM is a derived view. Its serial and `AIBOMStatus.bomHash` locate a copy while the tested digest binds. k8s-aibom emits CycloneDX 1.6 with no model content hash, so [the mapping note](https://github.com/GoogleCloudPlatform/k8s-aibom/blob/main/docs/integrations/lineage-verdict.md) proposes `component.hashes[SHA-256]` equal to the tested digest and an `aibom:representation` property carrying its type, `rep:manifest`.

## Catalogue

| Kind, payload type | Record | Carries |
|---|---|---|
| Subject, `urn:aibom:model-copy:1` | `finding` | typed `rep:packaging`, `rep:tensor-subset`, `rep:copy` and `rep:manifest` digests, repo and revision |
| Measurement, `urn:aibom:fingerprint-row:1` | `run` | tool, class, generation |
| Edge, `urn:aibom:edge:1` | `finding` | relation, endpoints, basis, evidence, issuer, supersedes ([example](edge.json)) |
| Query, `urn:aibom:catalogue-query:1` | `run` | class, calibration, gallery, outputs ([example](query.json)) |
| Calibration, `urn:aibom:calibration:1` | `finding` | null and background, nEff, LR map, abstention |
| Manifest, `urn:aibom:generation-manifest:1` | `finding` | generation, authority, rows, classes, rights, mirror, predecessor |

Family nodes use `member_of`. Edges store one direction and a reader derives the inverse. Queries separate retrieval from traversal, with five outputs that carry their own status and coverage. Calibration binds class and tool with a separate gallery. One manifest is authority with one mirror. Rights gate row inclusion.

The machine pack stays at `provenancebench/records/`; there is no read API yet. Each example here that mirrors a machine record is that same record, id included, and the check rejects a docs copy that has drifted.

## Catalogue row

[Catalogue-row.json](catalogue-row.json) is a `run`, not a `decision`, measuring one copy at one revision. Retrieval shortlists and the verifier decides. The check recomputes the class and validates the row.

## Machine pack

`provenancebench/records/` holds the schemas, the profile schemas, the fixtures, the DSSE envelope and the CycloneDX example. Run `uv run --with rfc8785 --with jsonschema python provenancebench/records/check.py` to reseal ids, recompute the class and check the carriers. The script validates and reseals; it does not authenticate signatures or trust roots.

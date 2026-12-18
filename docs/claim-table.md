# Claim table v2

Status: draft, uncommitted. Supersedes `docs/research/lineage-claim.md` (kept for history, not
authoritative). One page: what a weight verifier can adjudicate in an AI BOM, and what it must
refuse.

The unit is a claim, not a score. A verdict is always relative to a declared predicate, a
declared candidate pool, a transformation class, and a frozen decision rule.

## 1. Executable claims

| ID | Claim | BOM field | Lens | Signal | Pool | Verdicts |
|---|---|---|---|---|---|---|
| **A1** | Artifacts contain identical canonical tensors after dtype/layout normalization | artifact digest, `checksum` | weights | per-tensor canonical hash over normalized dtypes; permutation reconstruction when a permutation is suspected | none | supported / contradicted |
| **A2** | Child is the result of quantization recipe R applied to parent X | `derivedFrom` + format | weights | decode child, re-run R on X, compare residual against a per-scheme quantization-noise null | X, or a small declared set | supported / contradicted / not assessable |
| **A3a** | X and Y derive from the same initialization under an orthogonal, permutation, or unitary transform (homology) | none today | weights | MDIR weight-correspondence test, p-value over the matched transform | none | supported / not assessable |
| **A3b** | Y descends from X by training (fine-tune, continued pretraining, adapter), at least one hop, directed (A3a is the symmetric claim) | `base_model`, `finetunedOn`, `ancestorOf` | weights | similarity ranked over a declared pool: modelDNA PCS/attention/norm signals, AWM or CRS invariants; CKA only as a baseline | required | supported / contradicted / not assessable |
| **A4** | Everything else | various | not weights | none | n/a | not assessable + reason |

`contradicted` is only valid when the claim is exhaustive. "Y is a quantization of X under R"
can be contradicted, because R is declared and the residual is decisive. "Y is related to X"
cannot: failing a homology test is abstention, not contradiction, since the true transform may
lie outside the tested group. Absence of evidence is never evidence of independence.

## 2. Verdict record

Every decision carries: `claim` with `claim.id` and `claim.parameters`, the tested subject and the
candidate inputs with their pinned digests, `observation.score` with `value` and `unit`, the
calibration block, `policy` with its pinned digest, `outcome`, and open `reasons` when the record
explains a status or a hold. Coverage is optional and the run stays authoritative. Section 7 states
the shipped field names and the schemas that validate them.

## 3. Frozen-threshold rule

1. Thresholds, decision rules, and pool membership are frozen before any holdout scoring.
2. The frozen claim file and runner are pinned by SHA-256; the hash appears in every verdict.
3. Splits are family-disjoint and transformation-stratified. No model appears in both halves.
4. Report eligible coverage beside every accuracy figure. A threshold that fires on half the
   eligible pairs has half the value.
5. `null` means no valid comparison. It is never a zero score and never a negative.
6. Any change to the threshold, feature, or pool requires a new untouched holdout. Development
   tuning does not transfer: a token-count fingerprint reached balanced accuracy 1.00 on
   development and 0.75 on holdout at 0.50 coverage ([2608.29930](https://arxiv.org/abs/2608.29930)).
7. Promotion requires zero false supports with a stated upper bound: 0 errors in 60 negatives
   gives a Clopper-Pearson 95% bound below 5%; 150 negatives gives below 2%.

## 4. Pool and label rules

- A label carries its predicate. `not_the_parent` and `unrelated` are different labels. Our
  `provenancebench/pairs.yaml:158-173` currently marks sibling MoEs as `unrelated`, which is true
  only for the parent predicate.
- Pools are family-stratified and include the claimed candidate, its published parent, a sibling,
  a same-tokenizer negative, and at least one cross-family negative.
- Pool size is part of the measurement. A four-model control set drops precision to 55% and
  below 10% on the two provenance benchmarks ([2502.00706](https://arxiv.org/abs/2502.00706)).
- "None of these" is a valid outcome. If the true candidate is absent, the answer is abstention.

## 5. Refusals

Model maps document 13 dependency mechanisms across 1,161 artifacts and 2,778 dependencies, up to
9 hops from the target ([2611.18998](https://www.alphaxiv.org/abs/2611.18998)). Exactly one of
those mechanisms, model adaptation, is checkable from weights. A verifier that says so is more
useful than one that silently drops the rest.

Refused from weights, with reasons: direct parentage; hop count; omitted intermediates; teacher
attribution (measurable from outputs with a reference checkpoint, and from routing with a scratch
sibling, but not from weights); runtime identity; corpus membership; license compliance; safety.

Quantization is not a dependency mechanism; it is a transformation with a declared recipe, which
is why A2 can be decisive where A3b cannot.

## 6. Evidence

| Claim | Best measured result | Source |
|---|---|---|
| A1 | exact-copy verdicts; caveat: a recast was mislabeled as a quantized copy in modelDNA | 2607.10617 §7 |
| A2 | GGUF Q4_K_M PCS 0.998 for the true parent vs 0.003 for a stranger; packed AWQ/GPTQ abstains | 2607.10617 |
| A3a | LeaFBench ACC/AUC/TPR@1%FPR all 1.000; 16 layers of Llama-3.2-1B recovered from Llama-3.1-8B | 2508.06309 |
| A3b | 13/13 top-1 on 13 positives and 107 negatives at 0 false positives, p >= 0.90 | 2607.10617 |
| A3b | 90-95% precision, 80-90% recall over 600+ models with an FPR guarantee | 2502.00706 |
| A3b | our CKA: parent 1.000000, grandparent 0.999952 (gap 4.8e-5); AWQ child 0.409 parent vs 0.562 stranger | local, Qwen2.5 FP8/AWQ |
| A2 | our TensorLock QPS: parent 0.7123 vs grandparent 0.4853 on Q8_0 GGUF | local |
| A3b | Cisco MPK: Instruct vs Base 0.9994; AWQ 0.994 with `weights_shallow`; unrelated basemodel identity 0.9019 capped at 0.75 | local scan |

## 7. Record shape: generic envelope, lineage profile

Settled 2026-12-15. The shipped record is one check-agnostic envelope, `urn:aibom:record:2`. Its
required fields are `v`, `id`, `kind`, `status`, `issuer`, `issuedAt`, `subjects` and `payload`;
`expires`, `supersedes`, `inputs`, `policy`, `evidence`, `claim`, `observation`, `outcome`, `reasons`
and `coverage` are optional at the core. A decision requires `claim`, `outcome`, `policy` and
`observation`; a run requires `inputs` and a `tool` in `payload.value`.

Domain meaning lives in `payload.type` and `payload.value`. A profile schema selected by
`payload.type` validates the record. Lineage is the first profile: `urn:aibom:lineage:1` for a
decision and `urn:aibom:lineage-run:1` for its run.

The outcome vocabulary is `satisfied`, `contradicted` and `inconclusive`. Pass, fail and hold are
the consumer's read of those outcomes plus a hold reason. The gate returns that verdict pair.

Reasons are open tokens. A reason explains a status or an inconclusive outcome and never changes
the outcome. A code the reader does not know is carried as written. The lineage profile lists known
codes and does not close the set. A consumer that wants to reject unknown codes applies a strict
check against that published vocabulary; the check rejects the record, and the gate's verdict does
not change.

Coverage is an optional summary of `examined`, `total` and `unit`. The run stays authoritative; the
gate reports the run id and the examined and total counts with its read.

Lifecycle is optional. `expires` ends currency, `supersedes` replaces an older record, and
`status: "withdrawn"` retracts one. Current means unexpired, un-superseded and un-withdrawn.
Supersession is permanent: an expired superseder does not make the record it replaced current again.
Expiry is a separate check on the record being read.

A locator is optional on a subject and on a ref. Identity is the digest. The locator is a join key
for finding the copy, and it never binds bytes. It is either an object such as
`{"repo": "https://huggingface.co/example/x", "revision": "r7"}` or a string URI such as
`"https://example.org/x/r7"`; the profile decides which keys an object needs.

The digest shape is one `sha256` key with the representation in a sibling `type`. Policy pinning is
the versioned crosswalk: `policy.id`, `policy.uri`, `policy.version` and a digest over the whole row
set.

### 7.1 Decision log

Record shape D was accepted on 2026-12-15. It carries the claim as asserted, the test as assessed,
and the outcome, with no `mapping.status` field. The crosswalk is the reader's lookup, pinned by
`policy.digest`; it is our private-use reading of each scheme's term, and the scheme's owner has not
ratified it.

The versioned policy profile is 3F, recorded below in §7.8. The digest shape is A, recorded below in §7.9.

The licence profile compares a base licence with the licence a derivative declares, because one
component's licence string is BOM metadata. It is the one check where weight identity and licence
disagreement together prove laundering rather than infer it from metadata. Its permissive and
restrictive sets live in the pinned policy, never in the gate.

An unregistered profile holds `unregistered_profile`, and the record stays readable: the envelope
validates, the payload does not, and a consumer may validate or accept it. This keeps a new check to
a schema file and a registry entry.

Issuer stake stays out: the signature names the signer, and the consumer's trust root decides whom to
trust. A1 stays an identity check with no crosswalk row, because a crosswalk maps a declared relation
term onto an assessed claim and an exact copy is decided by digest equality.

The catalogue is tracked in its own issue, which references this one. The catalogue siblings stay in
this pack because they are already migrated and the benchmark fixtures depend on them; their
contract is owned by that issue.

### 7.2 Claim fields

`provenancebench/records/schema/profiles/lineage.schema.json` carries the claim:

| Field | Meaning |
|---|---|
| `claim.parameters.declared_relation.scheme` | Versioned scheme: `spdx@3.0.1`, `spdx@3.1-dev`, `c2pa@2.5`, `hf-card@1`, `urn:aibom:transform:1` |
| `claim.parameters.declared_relation.term` | The term verbatim, case preserved; `finetunedOn` and `baseModel` are accepted |
| `claim.parameters.declared_relation.qualifier` | Optional scheme-local refinement, such as `base_model_relation` |
| `claim.parameters.declared_depth` | `direct`, `any`, or `unknown` |
| `claim.parameters.declared_origin` | `explicit` or `inferred` |
| `claim.parameters.declared_completeness` | `complete`, `incomplete`, or `unknown` |
| `claim.id` | `A1`, `A2`, `A3a`, `A3b`, `A4`: the claim the record assessed |

`payload.value.relation` keeps the assessed relation in our canonical lowercase vocabulary;
`claim.parameters.declared_relation` keeps the publisher's term. There is no `mapping.status` and no
`assessed_transform`. The measured value is `observation.score`; the abstention band is
`policy.parameters.acceptAt`, `rejectAt` and `unit`.

### 7.3 Crosswalk

`equivalence` is ConceptMap-style: the fit of the declared term (source) to the claim we assess
(target). A direct term is `wider` than the any-depth A3b claim, so it cannot be `equivalent`. The
rows below are the `CROSSWALK_ROWS` table in `check.py`, field for field.

| Scheme | Term | Qualifier | Claim | Depth | Direction | Equivalence | Blocked | Note |
|---|---|---|---|---|---|---|---|---|
| `spdx@3.0.1` | `ancestorOf` | | A3b | any | directed | unmatched | `direction_unverifiable` | `from` is the ancestor; inverse orientation, blocked until modeled |
| `spdx@3.0.1` | `descendantOf` | | A3b | any | directed | equivalent | | `from` is a descendant; any depth |
| `spdx@3.0.1` | `copiedTo` | | A4 | unknown | directed | unmatched | `direction_unverifiable` | copying names no transform or proximity |
| `spdx@3.0.1` | `hasVariant` | | A4 | unknown | directed | unmatched | `direction_unverifiable` | a variant states no transform or proximity |
| `spdx@3.0.1` | `derivedFrom` | | A4 | unknown | directed | unmatched | | not an SPDX 3.0.1 `RelationshipType`; no defined proximity |
| `spdx@3.1-dev` | `finetunedOn` | | A3b | direct | directed | wider | | 3.1-dev only; a direct term, so not equivalent to the any-depth A3b claim |
| `c2pa@2.5` | `parentOf` | | A3b | direct | directed | wider | | names the direct parent; the assessed A3b claim is any-depth |
| `c2pa@2.5` | `componentOf` | | A4 | direct | directed | unmatched | `composite_unassessable` | component membership is not descent |
| `hf-card@1` | `base_model` | | A3b | unknown | directed | inexact | | Hub infers the relation when `base_model_relation` is absent; no revision; may be an ancestor |
| `urn:aibom:transform:1` | `continued_pretraining` | | A3b | any | directed | equivalent | | ours: one or more training hops over the named base |
| `urn:aibom:transform:1` | `homology` | | A3a | unknown | symmetric | equivalent | | ours: shared initialization under a declared transform group |
| `urn:aibom:transform:1` | `memberOf` | | A4 | unknown | directed | unmatched | | family membership is not lineage |
| `hf-card@1` | `base_model` | `finetune` | A3b | direct | directed | wider | | declared fine-tune; a direct term, not equivalent to the any-depth A3b claim |
| `hf-card@1` | `base_model` | `adapter` | A3b | direct | directed | wider | | adapter weights on the named base; a direct term |
| `hf-card@1` | `base_model` | `quantized` | A2 | direct | directed | equivalent | | declared quantization recipe; A2 decides |
| `hf-card@1` | `base_model` | `merge` | A4 | unknown | directed | unmatched | `composite_unassessable` | n-ary: a list of parents; one pair stays composite |

A3b is the directed claim: every A3b row says `directed`, and the gate holds an A3b decision whose
row is not directed. A3a is the symmetric claim, and its one row says `symmetric`. The gate holds
an A3a decision on a directed row.

The three seeds are corrected above. `derivedFrom` is not an SPDX 3.0.1 `RelationshipType` at all;
`finetunedOn` exists only in the 3.1-dev AI profile, not in 3.0.1; `ancestorOf` is any-depth and
inverse-oriented (`from` is the ancestor), so it never names a proximate parent. `copiedTo` and
`hasVariant` are unmatched and direction-unverifiable, and `memberOf` is family membership, not
lineage. `parentOf` is C2PA and direct, `descendantOf` is any-depth, and HF `base_model` is
unknown-depth until a `base_model_relation` says otherwise.

The `Blocked` column is the row's own hold code, applied before equivalence. `unmatched` and
`disjoint` additionally hold `relation_unmapped`, and `inexact` holds `relation_ambiguous`.

No crosswalk row names A1, so no A1 decision can pass: every declared term either fails to resolve or
resolves to a different claim. This is a gap, not intended behaviour: A1 needs its own row before an
A1 decision can stand.

### 7.4 Policy profile

The crosswalk is a versioned, content-addressed policy artifact. A record names it and pins it:

| Field | Value |
|---|---|
| `policy.id` | `urn:aibom:policy:crosswalk` |
| `policy.uri` | `provenancebench/records/check.py#CROSSWALK_ROWS` |
| `policy.version` | `2026-12-15.1` |
| `policy.digest` | `1b6bb4af5edb064b3dfef82ada64145c7c218ab154517df9d4cd18cccd9d0d60` |

`CROSSWALK_ROWS` in `provenancebench/records/check.py` is authoritative; §7.3 explains the same
rows for a reader, and this page is not the artifact. `policy.uri` names the machine table the
digest covers, and the schema requires it, so every record that names a policy says where its text
lives.

The digest is the SHA-256 of RFC 8785 canonical JSON of `{id, uri, version, entries,
relation_claims}`. `entries` sorts every `CROSSWALK` and `CROSSWALK_QUALIFIERS` row by
`(scheme, term, qualifier)` and writes it as `[scheme, term, qualifier, claim_id, depth, directed,
symmetric, blocked, equivalence, note]`; `relation_claims` is the sorted list of
`[relation, [claim_id, ...]]`. The digest covers the crosswalk, not a score or a fixture. The
profile includes `uri`, so changing where the rows live changes the digest. Print it with
`uv run provenancebench/records/check.py --print-policy-digest`.

### 7.5 Scope key

A consumer compares two decisions only when they share a scope: subject, claim, tool and policy.
`scope_key` in `check.py` implements that rule for the lineage profile. The key is the tested
`rep:manifest` digests, the sorted `candidate` and `reference_set` input digests, the assessed
relation, the declared scheme, term, qualifier, depth, origin and completeness, `claim.id`,
`issuer`, `tool.id`, `tool.version`, `tool.codeDigest`, `calibration.digest`, and the policy's
`id`, `version` and `digest`.

The record spells those as `subjects[role=tested]` with `type: rep:manifest`, `inputs` with the
profile roles, `payload.value.relation`, `claim.parameters`, `claim.id`, `issuer`,
`payload.value.tool`, `payload.value.calibration.digest` (the sha256 over the canonical
calibration block: status, null and fit refs) and `policy`. The only times are `issuedAt` and the
optional `expires`. `supersedes` is stated once on the superseding record; `supersededBy` is
derived from it and never duplicated. The record `id` is the RFC 8785 content address.
`rep:tensor-subset` stays out of the scope key: a different tensor subset does not create a
different scope.

### 7.6 Gate

`gate_read` validates the record against the core schema and the dispatched profile, then reseals
its id, before reading anything. A `payload.type` that no schema dispatches holds
`unregistered_profile`. The record stays readable: the envelope validates and the payload does not,
and a consumer may validate the profile itself or accept by policy. The reading order is schema, id,
the profile checks, binding, issuer, expiry, currentness and conflict, then outcome.

A recorded lineage decision pins the crosswalk: `policy.digest.sha256` must equal the computed
profile digest, else `policy_digest_mismatch`, and `policy.version` must equal `2026-12-15.1`, else
`policy_version_mismatch`. The claim must name a transform claim and carry parameters, and a
decisive outcome must carry a numeric `observation.score`; otherwise the gate holds `not_assessable`.

The observation's `run` must resolve to a recorded run of the lineage-run profile, and the run's
`statistic` must equal `observation.score` in the same unit. Each cited evidence id must resolve,
be recorded, and not be withdrawn. When the outcome is decisive or a score is present,
`policy.parameters` must carry `acceptAt` and `rejectAt` with `acceptAt > rejectAt`. When the band
names a `unit`, it must match the score unit. `satisfied` below `acceptAt` holds `inconclusive`,
`contradicted` above `rejectAt` holds `inconclusive`, and an `inconclusive` outcome with a score
strictly between `rejectAt` and `acceptAt` holds `score_in_abstention_band`.

The crosswalk row must resolve for the declared scheme, term and qualifier. An `inexact` row holds
`relation_ambiguous`; `unmatched` or `disjoint` holds `relation_unmapped`; a blocked row holds its
code first. The assessed `payload.value.relation` must agree with `claim.id`: `fine_tuned_from`,
`base_model`, `continued_pretraining` and `adapter` for A3b; `quantized_from` for A2;
`identical_copy` for A1; `homologous_to` for A3a; `merged_from` for A4. The row's `claim_id` must
equal `claim.id`, and the declared depth must equal the row's depth, or the gate holds
`relation_inconsistent`.

A licence decision reads the same generic fields. The profile pins `score.unit` to `violations`, so a
wrong unit fails schema validation. A null score requires `inconclusive` with reason
`licence_unobserved`; a score of 0 requires `satisfied`; a score of at least 1 requires
`contradicted`; a mismatch holds `score_outcome_inconsistent`. Two identical licence expressions
cannot contradict `licence_permits_derivative`, so that holds `licence_not_derivative`. The policy may
declare `permissive` and `restrictive` licence sets; when both are present, the candidate is in
`permissive`, the base is in `restrictive`, and the score is 0, the gate holds
`licence_facts_inconsistent`. The sets come from the pinned policy, and the gate names no licence.

A `valid` calibration must resolve its null and fit refs to records and recompute its own digest, or
the gate holds `calibration_unresolvable`. A decisive outcome needs a tested `rep:tensor-subset`
subject (else `tensor_unavailable`) and a candidate tensor input (else `candidate_unavailable`). The
run must carry every tested `rep:manifest` digest (else `run_binding_mismatch`). A decision and the
run it reads must share `issuer` (else `issuer_mismatch`). A decisive decision with no deployed digest
holds `unbound`, and so does one whose deployed digest is not one of its subject digests.

Expiry, currentness and conflict apply to every decision. An expired decision holds
`decision_expired`; a withdrawn one holds `decision_withdrawn`; a superseded one holds
`decision_superseded` even when its superseder later expires; any other non-recorded status holds
`status_<status>`. A lifecycle link counts only from a sealed, schema-valid decision of the target's
issuer, and a withdrawn decision also withdraws the ids it supersedes. Two sealed, schema-valid,
same-issuer current decisions with opposite decisive outcomes on one scope key hold each other with
`decision_conflict`; an inconclusive decision neither conflicts nor is conflicted.

For a non-lineage decision the gate reads the core outcome directly: `satisfied` passes,
`contradicted` fails, and `inconclusive` holds. A lineage `satisfied` passes unless the row is
`wider` (hold `directness_unverifiable`) or the claim cannot carry the declared depth and direction
(`entailment_block`). A lineage `contradicted` fails when the negative is decisive: A2 always, and
A3b when the declared depth is `any` or the row is `wider`. A `narrower` row with a negative holds
`relation_ambiguous`; otherwise the gate holds the entailment block, or `not_assessable` when no
block applies.

The hold vocabulary is open and each profile extends it. `status_<status>` and
`evidence_<status>` carry a non-recorded status; `cannot_analyse` and `out_of_scope` are statuses,
not gate codes.

**Overrides.** There is no `overrides` field. An override is a new record with `supersedes` naming
the old record's id; the old record is superseded and stays as history, and `supersededBy` is derived
from the superseding record. A withdrawn decision withdraws the ids it supersedes, and a lifecycle
link counts only from a sealed, schema-valid decision of the target's issuer. The gate holds a
withdrawn record and any decision that cites it as evidence. It holds a superseded record when that
record is offered as a verdict, and the superseded record stays citable as evidence. This is the
OpenSCAP-style override expressed with the lifecycle fields the schema already has.

### 7.7 Consumer check

1. **Signature and trust root.** Map `issuer` to a key and check the DSSE signature. A valid
   signature proves that a key signed. The trust root decides whether that key speaks for the
   issuer; an unknown issuer is not admitted.
2. **Subject digest.** Recompute the `rep:manifest` value, the SHA-256 over the RFC 8785 canonical
   JSON of the sorted `{path, sha256}` list, and compare it with the tested subject. A `rep:oms-root`
   subject carries an OMS root instead, per OMS v1.0 section 6.5.1. The `locator` locates a copy; it
   does not bind.
3. **Verifier identity.** `issuer` names the verifier, and `tool.id` with `codeDigest` pins the
   code that scored.
4. **Policy, calibration and tool version.** Resolve `policy.uri`; require `policy.version` to
   equal the crosswalk version you hold and `policy.digest` to equal its computed digest.
   `calibration.digest` must recompute from the calibration block, and `tool.version` must equal
   the version you trust.
5. **Outcome, claim and depth.** Read `outcome`, then the crosswalk row for the declared term.
   The row's `equivalence` must fit the result (`equivalent` or `narrower` for `satisfied`;
   `equivalent` or `wider` for `contradicted`). A3b is directed, so its row must say `directed`.
   A3a is the symmetric claim, so its row must say `symmetric`. A3b never satisfies `direct` or
   `unknown`; A3a never satisfies a directed term; A4 never satisfies.
6. **Freshness.** Check `issuedAt` and `expires`, then withdrawal and supersession. An expired,
   withdrawn or superseded record holds. Supersession is permanent: the later expiry of a superseder
   does not make the record it replaced current, and a link counts only from a sealed, schema-valid
   decision of the target's issuer. The gate reads the record set it is given, so a snapshot is
   authoritative unless your policy requires a source check.

### 7.8 Why the policy is a versioned profile

3F makes the crosswalk itself the policy artifact the record names and pins: `policy.id`,
`policy.uri`, `policy.version` and a digest over the whole row set. A record whose profile is stale
or substituted is then visibly different from one that matches. The alternatives were 3A, 3C and
3D. 3D is the record shape adopted above and stays; 3A and 3C were the other candidate shapes for
carrying the policy. 3F adds the version and content address without a new file, a new record kind,
or a separate overrides field: the profile lives in `check.py` and the schema, and the fixtures
carry its digest. `policy.uri` names `provenancebench/records/check.py#CROSSWALK_ROWS`, the
authoritative row table the digest covers; §7.3 is the explanation that travels with this page.

### 7.9 Digest shape A

Every digest set is one algorithm key and one value, `maxProperties: 1`. `sha256` is the only
supported algorithm today; a second algorithm is a schema change. The representation is a sibling
`type`, not a digest key: `rep:manifest`, `rep:packaging`, `rep:copy`, `rep:tensor-subset`,
`rep:family`, and the offered `rep:oms-root`. `urn:aibom:rep:catalogue-rows` and
`urn:aibom:rep:comparability-class` stay for non-model artifacts. `pk1`, `ws1`, `copy1` and
`family1` are no longer keys; their values moved unchanged into typed one-key sets keyed `sha256`.

A subject, a `ref`, an edge node and the model-copy payload each carry their own type. The
catalogue row carries four typed subjects. Every recorded lineage decision requires a tested
`rep:manifest`, candidate inputs and one reference set typed `urn:aibom:rep:catalogue-rows`. A
decisive one also requires a tested `rep:tensor-subset` subject and a candidate tensor input. Case
3 carries no tensor, and its run is `cannot_analyse`, so the gate holds at the run check and never
reaches the tensor rule. Tool code, policy, calibration and row-set projections are one-key
`sha256` sets without a representation type.

Alternative B, keeping the four-key set and adding the role elsewhere, was rejected: the key then
names a representation rather than an algorithm, and the set is multi-algorithm. No threshold,
tolerance or score changed. It split keys into typed entries, resealed ids, regenerated the DSSe
payload, and carried `rep:manifest` on the CycloneDX component. The calibration finding's
background stays `9a9a…`; its gallery population follows the resealed catalogue-row set, so the
finding's content id changes. The decision's `calibration.digest` covers status, null and fit and is
unchanged. That migration did not change the crosswalk, so it left the policy digest alone; the
later `policy.uri` correction to the machine row table (§7.4) changed the sealed profile and with it
the digest to `1b6bb4af5edb064b3dfef82ada64145c7c218ab154517df9d4cd18cccd9d0d60`.

### 7.10 Still open

- Which claim the autonomous loop optimizes. Candidates: A2 residual calibration (field's open
  gap, measurable in hours), A3a p-value coverage (calibrated today, pool-free), A3b top-1 at
  fixed false-support (governance-relevant, pool-dependent).
- Whether a bounded catalog (N <= 900) is built, and its refresh policy.
- Whether the sibling labels in `pairs.yaml` are relabeled or the file is versioned as
  parent-predicate-only.

## 8. Disclosure

A3a's use of MDIR as a homology test, A2's requantization residual, and any proximity ranking are
our extensions. Where a claim or method is ours and not the paper's, the smoke README, the
detector docstring, and the issue comment say so.

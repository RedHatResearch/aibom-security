# Quickstart: from a claim to a verified record

This follows case 1 of the record pack end to end: a model card says one model descends from another, the pack carries a run and a decision assessing it, and a relying party verifies both offline.

The records are drafts. Names under `urn:aibom:` are unregistered, nothing is certified, and field names can change.

## 1. The declared claim

A model card for `candidate` says it descends from `reference` through fine-tuning. The card is a claim-source document, not a record. A verifier reads it and encodes the claim as the decision record's `claim` block:

```json
{
  "predicate": "urn:aibom:lineage:predicate:descends-from:1",
  "asserter": "https://example.org/publisher",
  "source": {
    "digest": { "alg": "sha256", "value": "686cd230…" },
    "mediaType": "text/markdown",
    "role": "claim-source",
    "uri": "https://example.org/models/candidate/README.md"
  },
  "parameters": {
    "mode": "descent",
    "declared_relation": { "scheme": "spdx@3.0.1", "term": "descendantOf" },
    "declared_depth": "any",
    "declared_origin": "explicit",
    "declared_completeness": "complete",
    "predicateLabel": "descendantOf"
  }
}
```

- The predicate is a URI; the mode is `descent`.
- The declared relation carries an SPDX term, resolved through the crosswalk, not by string equality.
- The `source` pins the card by digest. The claim asserts provenance; it never proves it.

## 2. The record pack

The pack for this case is two records: a run and a decision.

- The run records one execution of the lineage comparison method over the candidate, the reference set, a null distribution, a calibration fit, and a calibration domain. Its result is an observation: a log10 likelihood-ratio statistic of `3.1`, relation `descent`, transformation class `training_descent`, calibration `valid`.
- The decision cites the run in `observations`, applies a policy with `acceptAt` `2` and `rejectAt` `-2`, and records `satisfied`.

Nothing is asserted twice. The decision cites the run by content address and reads the values back.

The decision record, as a mindmap:

```mermaid
mindmap
  root((decision record))
    envelope
      kind is decision
      id is the content address of canonical bytes
      issuer and issuedAt are asserted, not self-authenticating
      lifecycle covers expiry, supersession, withdrawal
    subjects
      role tested
      representation type plus digest
      locator is optional, never binding
    claim
      predicate URI, required
      parameters carry mode and declared relation
      asserter and source are optional
    observations
      RecordRef list, every entry a run
      reliance, not duplication
      at least one required
    policy
      id, version, digest, parameters
      complete effective parameters, no hidden defaults
    decision
      outcome satisfied, contradicted, or inconclusive
      reasons explain, never change the outcome
      coverage is readback from the cited run
    result.value
      contract-specific decision detail
      score and calibration as derived readback
    contract
      id, version, digest, mediaType
      governs types, schemas, procedure
```

The run record, as a mindmap:

```mermaid
mindmap
  root((run record))
    envelope
      kind is run
      id is the content address of canonical bytes
      issuer and issuedAt are asserted, not self-authenticating
      lifecycle covers expiry, supersession, withdrawal
    contract
      id, version, digest, mediaType
      pinned by digest, never by name
    run
      method pinned by id and digest
      inputs pinned by digest
      roles candidate, reference_set, null, fit, calibration_domain
      status completed, cannot_analyse, or out_of_scope
      coverage records what was examined
      startedAt and endedAt bound the execution
    subjects
      role tested
      representation type plus digest
    result.value
      relation is the assessed mode token
      transformationClass is an open tag
      statistic carries unit and value, log10_lr
      calibration status valid or missing, with refs to fit, null, and domain
```

Both files live in [provenancebench/records/fixtures/valid/lineage/cases/](../../provenancebench/records/fixtures/valid/lineage/cases/): `case-1-run.json`, `case-1.json`.

## 3. Verify

From the repository root:

```bash
uv sync --all-packages

uv run pbench-records verify
# pbench-records: verification passed (14 contract examples)

uv run pbench-records generate --check
# pbench-records: generated tree is current
```

Verification is offline; no URI is dereferenced; records resolve by digest from local stores. Rebuild and byte-compare are in [Validation is two layers](validation-layers.md).

## 4. Where to go next

- [Core envelope specification](assessment-record-v1.md) — normative. Conformance classes, record shape, verification algorithm, trust boundaries.
- [Validation is two layers](validation-layers.md) — what JSON Schema catches versus what contract and registry semantics catch, with worked fixture examples.
- [reference/](reference/) — generated field-by-field schema reference.
- [examples-gallery/](examples-gallery/) — generated annotated HTML gallery of every fixture, valid and invalid, one page per domain.
- The six contracts: [lineage](contracts/lineage.md), [licence](contracts/licence.md), [CVE](contracts/cve.md), [MCP](contracts/mcp.md), [skills](contracts/skills.md), [benchmark](contracts/benchmark.md).

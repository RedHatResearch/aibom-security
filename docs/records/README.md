# Evidence records for AI BOM checks

> [!IMPORTANT]
> Status: draft. The JSON files define the format; `provenancebench/records/` holds the machine pack: schemas, fixtures, and check script beside the catalogue. Names under `urn:aibom:` are unregistered, nothing is certified, and field names can change.

Each check writes one record of what it tested, compared, and concluded. A `run` records an attempt and coverage, a `finding` a fact, and a `decision` a judgment against a pinned policy. Decisions pass, fail, or hold only through `status` and `outcome`. Unavailable probes or out-of-scope candidates abstain rather than a negative claim.

## Three cases

| Case | Outcome | Gate read | Files |
|---|---|---|---|
| 1, known parent | `satisfied` | pass | [case-1.json](case-1.json), [run-1.json](run-1.json) |
| 2, incompatible candidate | `contradicted` | fail | [case-2.json](case-2.json), [run-2.json](run-2.json) |
| 3, insufficient evidence | `inconclusive` | hold | [case-3.json](case-3.json), [run-3.json](run-3.json) |

## What the gate reads

| Field | Meaning |
|---|---|
| `v`, `id` | Format version; content-addressed body |
| `kind` | Attempt, fact, or judgment |
| `status` | `recorded`, or an abstain |
| `outcome` | `satisfied`, `contradicted`, or `inconclusive` |
| `subjects` | Tested artifacts; manifest `sha256` binds, `ws1` adds tensors, locators do not bind |
| `inputs` | Compared or read artifacts, roles `candidate`, `reference_set`, `null`, or `fit`; a candidate is never a subject |
| `payload.value.relation` | Claimed relation, e.g. `fine_tuned_from` |
| `method` | `{id, version, codeDigest}` of the scored code |
| `score` | Value and unit; `statistic` in a run |
| `calibration` | Status plus null and fit digests; missing cannot decide |
| `abstention` | `acceptAt` and `rejectAt` in the score unit |
| `policy` | Pinned criterion `{id, version, digest}` |
| `issuer`, `issuedAt`, `expires` | Carrier signer; RFC 3339 assertion and expiry times |
| `reasons` | Codes when abstaining or `inconclusive` |
| `evidence` | Record ids cited; missing or withdrawn evidence holds |
| run fields | `execution` pins method; `coverage` gives `unit`, `examined`, `total` |

## The gate

```mermaid
flowchart TD
    A[Intake] --> B{Schema and id}
    B -- invalid --> D[Discard]
    B -- valid --> C{Issuer to key trust root}
    C -- no --> N[Not admitted]
    C -- yes --> S{Subject and scope match}
    S -- no --> H[Hold]
    S -- yes --> E{Evidence resolves}
    E -- no --> H
    E -- yes --> T{Expired, withdrawn or conflicting}
    T -- yes --> H
    T -- no --> O{Outcome}
    O -- satisfied --> P[Pass]
    O -- contradicted --> F[Fail]
    O -- inconclusive --> H
```

The gate builds one scope key from tested digest, candidate, relation, method, reference set, policy id, and digest. It discards records failing schema or id, refuses untrusted signers, and holds unless the subject and scope match and the cited records resolve. Live `satisfied` passes and `contradicted` fails. The rest hold: no in-scope decision, expiry, withdrawal, conflict, `inconclusive` outcome, or missing evidence.

## Carrier

Each record is the predicate of an in-toto Statement v1 with the tested digest as subject, and `predicateType` is the profile URI, such as `urn:aibom:lineage:1`, never `urn:aibom:evidence-record:1`. DSSE binds a key to the Statement. A signature authenticates a key, not ancestry, so the gate needs an issuer-to-key trust root. [carrier-attestation.json](carrier-attestation.json) is the Statement; the machine pack holds DSSE and CycloneDX carriers. The BOM is a derived view: its serial and `AIBOMStatus.bomHash` locate a copy while the tested digest binds. k8s-aibom emits CycloneDX 1.6 with no model content hash, so the mapping proposes `component.hashes[SHA-256]` equal to the tested digest.

## Catalogue

| Kind, payload type | Record | Holds |
|---|---|---|
| Subject, `urn:aibom:model-copy:1` | `finding` | `pk1`, `ws1`, `copy1`, manifest `sha256`, repo@revision |
| Measurement, `urn:aibom:fingerprint-row:1` | `run` | method, class, generation |
| Edge, `urn:aibom:edge:1` | `finding` | relation, endpoints, basis, evidence, issuer, supersedes ([example](edge.json)) |
| Query, `urn:aibom:catalogue-query:1` | `run` | class, calibration, gallery, outputs ([example](query.json)) |
| Calibration, `urn:aibom:calibration:1` | `finding` | null/background, nEff, LR map, abstention |
| Manifest, `urn:aibom:generation-manifest:1` | `finding` | generation, authority, rows, classes, rights, mirror, predecessor |

Family nodes use `member_of`, and edges store one direction with a derived inverse. Queries separate `retrieve` from `traverse`, with five outputs carrying status and coverage. Calibration binds class and method with a separate gallery. One manifest is authority with one mirror. Rights gate row inclusion.

The machine pack stays at `provenancebench/records/`; there is no read API yet.

## Catalogue row

[Catalogue-row.json](catalogue-row.json) is a `run`, not a `decision`, measuring one copy at one revision. Retrieval shortlists and the verifier decides. The check recomputes the class and validates the row.

## Machine pack

`provenancebench/records/` holds schemas, fixtures, DSSE envelope, and CycloneDX example. Run `uv run --with rfc8785 --with jsonschema python provenancebench/records/check.py` to reseal ids, recompute the class, and check carriers. It does not authenticate signatures or trust roots.

# External evidence

Paths below are relative to the repository root on the analysis machine. Nothing listed as archive-pending has a durable archive verification receipt yet.

| Artifact | Location | Disposition |
|---|---|---|
| Model blobs, about 336 GB as reported for this migration; verdict §6 recorded about 227 GiB allocated for its snapshot | `.scratch/pangu/store/blobs/` | On hold. Re-fetchable from pinned revisions; only this store is eligible for deletion under the conditions below. |
| Feature store, 3,382 files and 21,777,838,580 bytes | `.scratch/pangu/store/features/` | Archive pending. [features.txt](features.txt) lists file hashes and paths relative to this directory. Keep the local copy until a durable archive is verified. |
| Full report store | `.scratch/pangu/store/reports/` | Archive pending. The case includes the approved subset. The excluded `*_perms.json` dumps (about 28 MB) are regenerable with `align.py` and the recorded seeds, subject to the code version gap noted in the case README. The excluded `negctl_configs/` census (about 18 MB) contains configs from re-fetchable repos. Preserve the complete report store before deleting blobs. |
| Fidelity scrape caches and official-release evidence pages | `.scratch/pangu/wave0/fidelity/` | Kept off-git. This directory holds fetched pages, API responses, and small-file snapshots used in release comparison. See [fidelity.json](reports/fidelity.json) and [fidelity_small_files.json](reports/fidelity_small_files.json) for the results. |
| Run-support artifacts outside the case allowlist | `.scratch/pangu/store/manifests/` and `.scratch/pangu/wave*/` | Retain manifests, plans, and pilot artifacts required by verdict §6. Logs, interpreter and probe caches, and other transient files are not committed. |

## Deletion conditions

The earliest estimated deletion date is 2027-01-12. It is not an authorization. The [#121 review period](https://github.com/RedHatResearch/aibom-security/issues/121) must close without a challenge that requires rereading the weights. Any fixture PR under [#120](https://github.com/RedHatResearch/aibom-security/pull/120) must be merged or closed without needing the fixture blobs.

Before any blob deletion, durably archive the feature store and complete report store and record verification receipts. Preserve the manifests, ledgers, scripts, registration records, and pilot artifacts specified in [verdict §6](reports/final_verdict.md#6-deletion-schedule-for-the-blob-store-227-gib-on-disk). Obtain explicit owner approval, then log the deletion. Until then, leave the blobs in place.

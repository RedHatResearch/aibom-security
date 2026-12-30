# External evidence

Paths below are relative to the repository root on the analysis machine. Nothing listed as archive-pending has a durable archive verification receipt yet.

| Artifact | Where it lives today | Why excluded | Recover from |
|---|---|---|---|
| Model blobs | `.scratch/pangu/store/blobs/` | Weights stay off-git and on hold. The migration measured ~336 GB apparent size; verdict §6 recorded 227 GiB allocated. Verdict §6 governs deletion regardless of the migration measurement. | Pinned revisions and the [fetch ledger](ledger/fetch_ledger.jsonl). |
| Feature store (3,382 files; 21.8 GB) | `.scratch/pangu/store/features/` | Too large for Git; archive pending. | Local store, then verified archive; check against [features.txt](features.txt). |
| Alignment permutation dumps | `.scratch/pangu/store/reports/*_perms.json` | About 28 MB of detailed output; archive with the full report store. | Local reports or alignment code, feature inputs, and recorded seeds; exact calibration replay has the code-version gap described in the [case README](README.md#replay). |
| Negative-control config census | `.scratch/pangu/store/reports/negctl_configs/` | About 18 MB of upstream config snapshots; archive with the full report store. | Local snapshots or the upstream repositories identified in the [candidate table](reports/negctl_candidate_table.json). |
| Other full-store reports and sidecars | `.scratch/pangu/store/reports/` | The Git case preserves the evidence subset; archive the complete store before deleting blobs. | Local report store, then verified archive. |
| Range journals (78) | `.scratch/pangu/store/blobs/`, `*.windows.json` per blob, including `.scratch/pangu/store/blobs/*/.windows.json` journals | Per-window SHA-256 verification records; regenerable by rerunning ranged fetches with the committed plans. | Pinned revisions and the [fetch ledger](ledger/fetch_ledger.jsonl). |
| Fidelity scrape caches and official-release evidence pages | `.scratch/pangu/wave0/fidelity/` | Fetched pages, API responses, and small-file snapshots are kept off-git. The [fidelity](reports/fidelity.json) and [small-file](reports/fidelity_small_files.json) reports preserve the results. | Local snapshots for exact bytes; source locations in the fidelity reports for re-fetching. |
| Discovery and donor-search snapshots | Loose files under `.scratch/pangu/store/` and its `china/`, `donor_configs/`, and `longtail/` directories | Broad searches and upstream snapshots supplement the committed findings; they are not required to read the verdict. | Local snapshots for exact bytes; upstream locations and queries in the search and donor-analysis reports for rediscovery. |
| Additional manifests, ledgers, review records, and wave support files | `.scratch/pangu/store/{manifests,ledger,reviews}/` and `.scratch/pangu/wave*/` | The Git case preserves the replay and decision subset. Keep the additional manifests, plans, and pilot artifacts required by verdict §6. | Local run records, then their archive; see the [committed ledgers](ledger/) for the recorded operations. |
| Run-support logs and caches | `.scratch/pangu/store/ledger/fetch_plan_a.log`, other logs and caches under `.scratch/pangu/store/` and `.scratch/pangu/wave*/` | Operational output, probe caches, and interpreter caches are not part of the frozen evidence. | Local logs for exact output; replay the recorded commands with their pinned inputs to regenerate diagnostics. |

## Deletion conditions

The earliest estimated deletion date is 2027-01-12. It is not an authorization. The [#121 review period](https://github.com/RedHatResearch/aibom-security/issues/121) must close without a challenge that requires rereading the weights. Any fixture PR under [#120](https://github.com/RedHatResearch/aibom-security/pull/120) must be merged or closed without needing the fixture blobs.

Before any blob deletion, durably archive the feature store and complete report store and record verification receipts. Preserve the manifests, ledgers, scripts, registration records, and pilot artifacts specified in [verdict §6](reports/final_verdict.md#6-deletion-schedule-for-the-blob-store-227-gib-on-disk). Obtain explicit owner approval, then log the deletion. Until then, leave the blobs in place.

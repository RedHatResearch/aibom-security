# Field cases

A field case records what was tested, what the evidence supports, and
what another reader would need to check it. Use a kebab-case directory
named `<subject>-vs-<reference>`. The case README is the entry point.

## Three rules

1. Commit `registration/preflight.md` before reading any weight byte. Label the
   registration `preregistered` if the ordering is publicly verifiable,
   `historical-unverified` if it is attested but not publicly verifiable,
   or `retrospective` if the plan was recorded after weight access.
2. Freeze the evidence bytes. Never edit committed reports or code.
   Add corrections as new dated entries and link them from the case README.
3. Archive before deleting. Durably preserve the feature store and reports,
   with verification receipts, before deleting any blobs. Deletion requires
   explicit owner approval. Log what was deleted and when.

## Layout

```text
cases/
  README.md
  .gitattributes
  <subject>-vs-<reference>/
    README.md       verdict, pair, evidence, corrections, registration, replay, teardown
    registration/   frozen decision contract (preflight.md) and supporting registration records
    SHA256SUMS      case file checksums
    reports/        frozen evidence and existing checksum sidecars
    code/           scripts as run, with known gaps disclosed
    ledger/         run records
    features.txt    external feature checksums and relative paths
    EXTERNAL.md     off-git locations, disposition, and deletion conditions
```

Target at most 15 MiB committed per case. The hard cap is 50 MiB.
Keep weights, feature stores, and scrape caches out of Git. Use inventory
files for these artifacts and `EXTERNAL.md` to say where they live, why
that is, and what is due to be archived or deleted.

Each line of `features.txt` gives the SHA-256 digest and the path relative
to the feature-store root, separated by two spaces. Use it to verify the
external store separately. Check the case files listed in `SHA256SUMS`
with `sha256sum -c SHA256SUMS` from the case directory.

## Corrections

If published numbers and committed bytes drift, add a dated comment to
the case issue starting with `Correction —`. Record both the published
and committed hash pairs and say what changed, including whether the
numbers changed. Link the comment from the case README. Never silently
relabel evidence or replace the published record.

## Case index

- [Pangu Pro MoE vs Qwen2.5-14B](pangu-pro-moe-vs-qwen2-5-14b/README.md)
- [Bilge-9B-base vs Qwen3-8B-Base](bilge-9b-vs-qwen3-8b/README.md)

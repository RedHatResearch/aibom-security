# aibom-brain

Research brain: an agent-propose, human-ratify ledger CLI for provenance
research claims. Agents write proposals; the human appends accepted records.
Agent-facing docs live in `skills/research-brain/SKILL.md`.

## Import

`brain import --file manifest.ndjson [--reviewer NAME] [--yes]` bulk-ratifies
pre-decided records into the ledger in one invocation — a human-only verb for
backfilling already-decided verdicts (e.g. a catalog the team signed off on)
without one `brain accept` per record.

The manifest is NDJSON: one JSON object per line, each line ratifying one
claim with an optional initial assessment and an optional per-row `reviewer`:

```
{"statement": "...", "scope": "...", "evidence": [{"source": "...", "pin": "..."}],
 "schema_version": "1.0.0", "reviewer": "alice",
 "assessment": {"verdict": "supported", "evidence": [{"source": "...", "pin": "..."}],
                "note": "sota catalog #26 decision 2026-10-30", "supersedes": null}}
```

Row schema: `brain schema` does not expose `import-input`; inspect it at
`src/aibom_brain/schemas/import-input.schema.json`. The ratifier resolves as
row `reviewer` > `--reviewer` > `BRAIN_REVIEWER` > `git config github.user`.
Put free-text authority (the decision's provenance) in `assessment.note`.

Import is two-phase: it decodes, validates, composes, and checks every row
against the ledger before writing anything, including that each assessment's
`supersedes` target exists and leaves the claim's chain well-formed. Any
failure aborts the whole import with every failing row reported (exit 3), so
a batch is never partially ratified. Records pass the same validation and
lint as propose+accept. Ids are content-addressed, so re-importing a manifest
is a per-record no-op (`"created": false`) — a replayed assessment keeps its
original `reviewer` and `at` (both excluded from the id and the compare),
and a mid-write crash is recovered by simply re-running. An existing record
file that fails to load conflicts and is never overwritten.

Ledgers that carry their own `schemas/` directory must copy
`import-input.schema.json` into it, or `brain lint` will flag L-SCHEMA-02.

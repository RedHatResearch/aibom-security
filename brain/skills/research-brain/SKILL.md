---
name: research-brain
description: Use when recording or checking a falsifiable provenance research claim in the shared research brain ledger — proposing a new claim or an assessment with pinned evidence, checking what the team already believes about a paper or detector result before re-reading it, finding claims by arXiv id or source, or reviewing a proposal's status. Triggers: "record this claim", "what do we believe about X", "check the ledger", "propose a verdict", "has this paper been assessed", "brain ledger", "research claim".
license: Apache-2.0
---

# Research brain

A private ledger of falsifiable provenance research claims. One claim card
carries one statement with pinned evidence. Verdicts are events: the human
appends accepted assessments, and a claim's standing is computed from that
history at read time. Agents propose. The human ratifies.

The ledger root comes from the `BRAIN_LEDGER_ROOT` environment variable, set
by your harness or sandbox. Pass `--root DIR` only when a human gave you an
explicit path. If a root-requiring verb exits 2 with "ledger root not set",
report the configuration problem and stop. Never search the filesystem for a
ledger.

## What you can do

Read everything. Write only proposals.

- `brain list --source <substr>` — claims with derived standing, filtered by
  any evidence source substring. Agents know arXiv ids, not claim ids; use
  this before recording anything to avoid duplicates.
- `brain show <id-or-prefix>` — one claim, its assessment chain, and its
  proposals with derived status.
- `brain export --format ndjson` — bulk snapshot for `jq` or `duckdb`.
  Prefer `list` and `show`; `export` is for whole-ledger processing.
- `brain propose --file -` — your only write verb.

You never write to `claims/`, `assessments/`, or `dispositions/`. The human
runs `brain accept` and `brain return`. A proposal sits in `proposals/`
forever; its status (`pending`, `accepted`, `returned`) is derived at read
time from what the human did.

## Record a claim

Check first, then propose. Two agents recording the same claim converge on
one id; a replay returns `"created": false` with exit 0, which is success,
not a failure.

```
brain list --source arXiv:2601.00001
brain propose --file - <<'EOF'
{
  "kind": "claim",
  "statement": "The study evaluated the detector on merged checkpoints.",
  "scope": "Applies to the merged-checkpoint setting only.",
  "evidence": [
    {"source": "arXiv:2601.00001", "pin": "v1", "location": "section 4"}
  ],
  "proposed_by": "omp/glm-5-3",
  "schema_version": "1.0.0"
}
EOF
```

Omit `id` and `proposed_at`; the CLI stamps both. Write a file and pass its
path when the heredoc is awkward. An optional `assessment` object
(`verdict`, `evidence`) on a claim proposal lets the human accept the claim
and its first verdict in one step.

## Propose a verdict

Use `kind: "assessment"` with `claim`, `verdict`, `supersedes`, `evidence`,
and `note`. The verdict enum is `supported`, `contradicted`, or
`inconclusive`; a processing state is never a verdict. `supersedes` names
the assessment this one replaces, or `null` for the first one.

```
brain propose --file - <<'EOF'
{
  "kind": "assessment",
  "claim": "c-9f2a71c04e2b",
  "verdict": "contradicted",
  "supersedes": "a-1c4d83e9b2f6",
  "evidence": [
    {"source": "arXiv:2601.00001", "pin": "v2", "location": "section 4"}
  ],
  "note": "The v2 correction says no merged checkpoints were evaluated.",
  "proposed_by": "omp/glm-5-3",
  "schema_version": "1.0.0"
}
EOF
```

## Evidence pins

Every evidence entry carries `source` and `pin`; `location` is optional.
`source` is a stable identifier or URL without the pin. `pin` freezes what
was read.

| Source type | `source` | `pin` |
|---|---|---|
| arXiv | `arXiv:2601.00001` or its `abs` URL | version, `v1` |
| DOI | `doi:10.1234/example.2026.001` | access date, `2026-12-24` |
| GitHub | `github:org/repo` | commit sha |
| Hugging Face | `huggingface:org/repo` | commit sha |
| Any URL | the URL itself | access date |

An arXiv id and its `abs` URL are the same source. A paper read on
alphaXiv still cites the arXiv id or URL.

## Gotchas

- Stdout parses on exit 3 and only exit 3 among nonzero codes. Exit 3 means
  validation findings: `{"ok": false, "count": N, "findings": [...]}` with
  a rule id per finding. Every other nonzero exit leaves stdout empty;
  read stderr.
- Ids are typed: `c-` claims, `a-` assessments, `p-` proposals, 12 hex
  chars after the prefix. `brain show` accepts a unique prefix that keeps
  its type letter; an ambiguous prefix fails closed with exit 4.
- `"created": false` on a replayed proposal is success (exit 0).
- Claims are immutable. A changed statement, scope, or evidence set is a
  new claim id, not an edit.
- The CLI is offline and stdlib-only. It never fetches a source; the pin is
  your assertion about what you read.
- The ledger is a private git repo. Its contents never enter the
  aibom-security repo. Read `brain schema cli` for the live command
  contract and `brain schema <kind>` for a record schema instead of
  trusting memory.
- `reviewer` is the human's GitHub handle, filled only at acceptance. You
  are `proposed_by`, free text like `omp/19.8.14/glm-5-3`.
- A fork in the assessment chain makes standing uncomputable; read verbs
  refuse with exit 3 until the human resolves it.

---
name: research-brain
description: Use when the user says "record this claim", "check the ledger", "propose a verdict", "what do we believe about X", "brain ledger", or "research claim". Check what the team already believes about a paper or detector result by arXiv id or source, or propose a falsifiable provenance claim or assessment with pinned evidence. Do not use for filing issues or recording findings in the aibom-security repo.
license: Apache-2.0
---

# Research brain

This private ledger tracks falsifiable provenance research claims, one
statement with pinned evidence per card. Verdicts are events: the human
appends accepted assessments, and the CLI computes standing from that history
at read time. You submit proposals, and the human ratifies them.

The ledger root comes from `BRAIN_LEDGER_ROOT`, set by your harness or
sandbox. Pass `--root DIR` only when a human gives you an explicit path. If a
command exits 2 with `"ledger root not set"`, report the configuration problem
and stop. Never search the filesystem for a ledger. If `BRAIN_LEDGER_ROOT` or
`--root` points somewhere without a ledger, the command exits 4.

## Commands

You can run any read command. Your only write command is `brain propose`.

- `brain list --source <substr>` lists claims with derived standing, filtered
  by an evidence source substring. Run it before proposing to find existing
  claim ids from an arXiv id or URL.
- `brain show <id-or-prefix>` prints one claim, its assessment chain, and its
  proposals with derived status.
- `brain export --format ndjson` exports the whole ledger for `jq` or
  `duckdb`. Prefer `list` and `show`.
- `brain propose --file -` submits a proposal from stdin.

`brain import` exists, but it is human-only bulk ratification of pre-decided
records; agents never run it.

You never write to `claims/`, `assessments/`, or `dispositions/`. The human
runs `brain accept`, `brain return`, and `brain import`. Proposals stay in
`proposals/` forever, and reads derive their status (`pending`, `accepted`, or
`returned`).

## Record a claim

Check existing claims before you propose a new one. Two agents that propose
the same claim converge on one id.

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

Omit `id` and `proposed_at`. The CLI stamps both. If a heredoc is awkward,
write a file and pass its path to `--file`. To let the human accept a claim
and its first verdict together, add an optional `assessment` object with
`verdict` and `evidence`.

## Propose a verdict

Use `kind` `"assessment"` with required fields `claim`, `verdict`,
`supersedes`, and `evidence`, plus optional `note`. Valid verdicts are
`supported`, `contradicted`, and `inconclusive`. Never put a processing state
in `verdict`. Set `supersedes` to the replaced assessment id, or to `null` for
the first assessment.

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

Every evidence entry needs `source` and `pin`. `location` is optional. Put a
stable identifier or URL without the pin in `source`, and freeze what you read
in `pin`.

| Source type | `source` | `pin` |
|---|---|---|
| arXiv | `arXiv:2601.00001` or its `abs` URL | version, `v1` |
| DOI | `doi:10.1234/example.2026.001` | access date, `2026-12-24` |
| GitHub | `github:org/repo` | commit sha |
| Hugging Face | `huggingface:org/repo` | commit sha |
| Any URL | the URL itself | access date |

An arXiv id and its `abs` URL are the same source. If you read a paper on
alphaXiv, still cite its arXiv id or URL.

## Gotchas

- Among nonzero exits, only exit 3 prints JSON to stdout:
  `{"ok": false, "count": N, "findings": [...]}` with one rule id per finding.
  `brain propose` validates on write, so read those findings on exit 3. Other
  nonzero exits leave stdout empty. Read stderr.
- Ids start with `c-` (claims), `a-` (assessments), or `p-` (proposals),
  followed by 12 hex chars. `brain show` accepts a unique prefix that keeps
  the type letter. If a prefix is ambiguous, `brain show` fails closed with
  exit 4.
- A replayed proposal exits 0 with `"created": false`. Treat that as success.
- Claims are immutable. Changing a statement, scope, or evidence set creates a
  new claim id.
- The CLI is offline and stdlib-only. It never fetches a source, so the pin is
  your assertion about what you read.
- The ledger is a private git repo. Never copy its contents into the
  `aibom-security` repo.
- `reviewer` is the human's GitHub handle, filled only at acceptance. Put your
  free-text agent label in `proposed_by`, like `omp/19.8.14/glm-5-3`.
- If an assessment chain forks, the CLI cannot compute standing and read
  commands exit 3 until the human resolves the fork.
- Run `brain schema cli` for the live command contract, and run
  `brain schema <kind>` for a record schema.

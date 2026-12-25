# AGENTS.md

Agent-focused instructions for this repo. Human onboarding stays in [README.md](README.md).

## Project overview

`aibom-security` — passive, weight-level verification of LLM `base_model` provenance claims. Red Hat Research.

uv workspace monorepo: `verifier/` (`aibom_verifier`) + `cli/` (`aibom` umbrella CLI). Day-to-day dev uses `uv`; the Dockerfile is a packaging wrapper for colleagues, not the primary dev path.

When explaining why this work matters, lead with compliance: an AI BOM is only useful if lineage claims can be checked against the weights.

**Source of truth:** This file is the rulebook (how to work). [GitHub Issues and Milestones](https://github.com/RedHatResearch/aibom-security/milestones) are the board (what/why/status). Prefer `gh` against `RedHatResearch/aibom-security` (no GitHub MCP required).

## Repository layout

```text
aibom-security/
├── cli/              # thin `aibom` umbrella; verify impl in verifier/
├── verifier/         # aibom_verifier — see verifier/AGENTS.md
├── smokes/           # survey runnable checks (#26 / M1.3 MoE) — smokes/README.md
├── docs/             # survey catalog, style guide, ADRs — docs/sota/AGENTS.md
├── scripts/          # catalog lint + renderer (docs/sota)
├── docker-compose.yml
└── pyproject.toml
```

## Setup and commands

```bash
uv sync --all-packages          # install everything
uv run aibom …                  # CLI (not on PATH by default)
uv run pytest -m "not network"  # unit tests, offline — what CI runs
uv run pytest -m network        # integration tests (HF Hub)
uv run ruff check .
uv run ruff format .
uv run ty check
```

Before pushing, run CI's exact commands, not scoped approximations. A scoped
`ty check <dir>` passes while bare `uv run ty check` fails: `[tool.ty.src]`
`include` and `[tool.ty.environment] root` are different lists, and anything in
`include` but not `root` fails unresolved-import in CI. Same for pytest and
ruff — match [.github/workflows/ci.yml](.github/workflows/ci.yml) step for step.

Architecture PoC (local laptop): `docker compose up -d --scale worker=2`, host CLI with `.env` from `.env.example` (`AIBOM_STORE=proxy`, ports on `127.0.0.1`).

Survey smokes: `uv sync --all-packages --group smokes` then `uv run --group smokes python smokes/<topic>/smoke.py` — see [smokes/README.md](smokes/README.md), pairs in [smokes/fixtures.yaml](smokes/fixtures.yaml).

## Testing instructions

- Every feature ships with a happy-path test; every bug fix ships with a regression test (fails before, passes after).
- Run `uv run pytest -m "not network"` before push; fix failures first.
- Mark network tests with `@pytest.mark.network`; CI offline suite must stay green.

## Code style

- Match surrounding code: naming, imports at top of file, minimal scope diffs.
- Run `ruff check` and `ruff format` before push; `ty check` on changed Python.
- No inline imports unless a documented circular-import exception exists.
- Plain prose in user-facing docs and issue copy; avoid marketing or AI-flavored taglines.
- Keep README short; process guidance lives here (and [CLAUDE.md](CLAUDE.md) → `@AGENTS.md`).

## Security

- Never commit secrets, HF tokens, or credentials in code, issues, or PRs.
- Never add `Co-authored-by` or AI/agent attribution to commits or PRs.
- Issues, PRs, milestones, and wiki are **public**. See **Public board copy** under Board protocol.

## Workflow

| Always | Ask first | Never |
|--------|-----------|-------|
| Feature branch + PR for code; never push to `main` | Force-push, rewrite shared history, push to remote, commit | Commit secrets; agent co-authorship on git objects |
| Every open issue has a milestone; use feature/bug/research issue form templates | Pick up Icebox / `icelog` items | Put private email, DMs, or chat-only context on the board |
| Follow board protocol when touching issues | | Skip offline pytest / ruff / ty before push (code changes) |
| `gh` for board operations | | Invent public JSON field names without a grounded draft |

- Match process to the task — do not run plan → implement → review on every turn.
- When shipping code: prefer suitable skills (`verify-before-done`, `finishing-a-development-branch`, simplify / code-review); simplify, review deeply (not rubber-stamp), fix findings, verify before calling done.

**Agent definition of done (code):** `ruff check .`, `ruff format --check .` (or format), `ty check`, `uv run pytest -m "not network"` pass; scope matches the issue; no unrelated edits.

**Multi-file delegated builds:** keep a gitignored `CONTRACT.md` under
`.scratch/<topic>/` that reconciles the issue spec with mid-session decisions;
every subagent reads it first, and every material user decision gets appended
to its decision log immediately. When the spec's worked examples and its rules
disagree, implement the rules and post a `Decision:` comment on the issue.

**Agent-facing prose** (SKILL.md, READMEs, docs): run the humanizer and
technical-writing skills before first review, not as a retrofit.

## Git and pull requests

**Branches:** `<type>/<N>-<short-kebab-slug>` — types: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`.

Examples: `feat/5-resolve-refs`, `fix/12-shape-mismatch`, `chore/2-checklist-sync`.

**PR linking:**

| Stage | Issue keyword in body | PR milestone |
|-------|----------------------|--------------|
| Draft / WIP | `Refs #N` | Same as issue |
| Ready to merge (issue fully done) | `Fixes #N` / `Closes #N` | Same as issue |
| Multi-issue PR | `Fixes` only for issues fully done in that PR; `Refs` for partial | Primary issue’s milestone |

Set milestone on the **PR** (GitHub field), not only in prose. Before merge: switch `Refs #N` → `Fixes #N` when the issue is fully done. Ask before every commit and before opening/pushing a PR.

```bash
gh pr create --draft --milestone "…" --title "…" \
  --body "$(cat <<'EOF'
## What & why
Refs #N

## Test plan
…

## Out of scope / follow-ups
…
EOF
)"
```

## Board protocol

Concise plans, decisions, blockers, and progress live on the issue — not chat-only memory. Research/no-code findings move to the [wiki](../../wiki) when done; the issue links the wiki page.

### Load context (before coding)

```bash
gh issue view N --comments
gh issue list --milestone "M1.2 — Pipeline telemetry & ops" --state open
```

Treat `Plan:` / `Decision:` / `Context:` / `Stuck:` / `Done:` comments as session history.

The SOTA survey's catalog is a file: `docs/sota/catalog.yaml`. #26 is its hub (scope, links,
sub-issues); rows and rendered views live in `docs/sota/` and follow `docs/sota/AGENTS.md`.
A living survey stays open; the wiki carries a snapshot rendered at publish time, not a
committed draft. After a sweep, `docs/sota/**` may be committed directly once `sota_lint.py`
and `sota_render.py --check` pass; lint-rule or script changes go through a PR.

### Claim an issue

```bash
gh issue edit N --add-assignee @me
```

Open a **draft PR** early once there is a branch.

### Work and log

- **What I Got Stuck On** (issue body): durable blockers only.
- **Comments:** short bullets. Prefixes: `Plan:` · `Context:` · `Decision:` · `Stuck:` · `Done:`
- Session prompts, agent scaffolding, approve rituals, and “next human action” lists stay in **chat** — not on the issue.

```bash
gh issue comment N --body "Plan: …"
gh issue comment N --body "Context: …"
gh issue comment N --body "Decision: …"
gh issue comment N --body "Stuck: …"
gh issue comment N --body "Done: …"
```

When blocked:

```bash
gh issue edit N --add-label "blocked"
```

Say why in Stuck On or a `Stuck:` comment (hard block) or a short `Context:` / `Decision:` comment (needs a human call). Remove the label when unblocked.

### Board Mermaid and diagrams (issues / PRs / comments)

Use **Mermaid** (pick the **diagram type that fits the content** — do not default to `flowchart`), **tables**, or **math** when they clarify a **branch or contrast** prose would bury. Encouraged when it earns its keep — not decorative filler.

**Choose the type by what you are explaining:**

| What you are showing | Mermaid type (examples) |
|----------------------|-------------------------|
| Control flow, gates, pipelines, async handoff | `flowchart` / `graph` |
| Message or call order between actors (CLI → queue → worker) | `sequenceDiagram` |
| States and transitions (job/run/test lifecycle, outcomes) | `stateDiagram-v2` |
| Types, interfaces, plugin seams | `classDiagram` |
| Schema / store / metadata relationships | `erDiagram` |
| Component layout (services, pods, backends) | `block-beta` or `flowchart` with subgraphs |
| Timeline of milestones or phased rollout | `timeline` or `gantt` |
| Hierarchy of concepts or decision tree | `mindmap` or `flowchart` |
| Tradeoffs on two axes | `quadrantChart` |
| Simple share breakdown | `pie` (or a table if clearer) |
| Branch/merge or release sequencing | `gitGraph` |

If Mermaid is the wrong tool, use a **table** (signal matrices, coverage) or **math** (`$…$` / `$$…$$`) for formulas.

| Prefer | Avoid |
|--------|--------|
| The Mermaid type that matches the structure (see table above) | Always using `flowchart` when sequence/state/ER fits better |
| One small diagram for a non-obvious path or contrast | Mermaid that only restates a numbered list |
| Math for real formulas in research notes | geoJSON / topoJSON / STL (irrelevant here) |
| Tables for signal matrices and coverage | Large pasted screenshots when a fence would do |

GitHub-safe Mermaid: keep diagrams small; few nodes; avoid fancy Unicode (`≤`, `≫`) and reserved ids (`end`). Prefer editing the issue/comment in place when you authored it; otherwise paste a ready block for a human.

### Parent epics

Check off epic checklist items only when child work is actually complete.

### Ship (code issues)

- Commits while WIP: `Refs #N` (does not close).
- Draft PR: `Refs #N` in the body **and** PR milestone matches the issue.
- If merge used `Refs` only (issue stayed open): post `Done:`, remove `blocked` if set, close manually.

### Closeout

| Kind | Done means | How to close |
|------|------------|--------------|
| Feature / bug | Tests land; PR merges | `Fixes #N` on merge, or close manually |
| Research / SOTA | Wiki promoted | `Done:` + wiki URL; close |
| Planning | Text accepted | `Decision:` or `Done:`; close |
| Blocked on human | Waiting on review | `blocked` until answered |

```bash
gh issue close N --reason completed
```

### Parking (icelog)

```bash
gh issue edit N --add-label "icelog" --remove-label "blocked"
```

Do not implement parked work without asking. There is no Icebox milestone; `icelog` plus no milestone is the parked state.

### Issue types and labels

Every issue gets one **type**: Feature (product behaviour), Bug (product off-spec), and, once the organisation enables them, Research, Data, Writeup and Experiment. Until then, non-product work is `Task` and a research question also carries `question`.

Labels are few and orthogonal:

| Label | Meaning |
|-------|---------|
| `area:verifier` | `verifier/`, `cli/`, `server/`; gate is ruff + offline pytest |
| `area:pbench` | ProvenanceBench registry and cohorts; gate is registry validation |
| `area:survey` | `docs/sota/` and the wiki; gate is `sota_lint.py` + `sota_render.py --check` |
| `blocked` | Waiting on something external; the body says what |
| `icelog` | Parked; do not implement without asking |
| `question` | Interim marker for research until the Research type exists |

State is native: open/closed, assignee, draft PR, and blocked-by links. There are no status labels; do not add them back.

### Public board copy

Issues, PRs, and wiki pages are public. Write for any colleague or external reader.

Before posting public issue or PR prose, run a humanizer pass on the draft. Then choose the visual that fits the content or no visual: a diagram per **Board Mermaid and diagrams**, a table, or plain prose. Post the result, not the checklist.

| On the board | Off the board |
|--------------|---------------|
| Requirements, acceptance criteria, test plans | Private email, DM, or 1:1 quotes |
| `Decision:` / `Context:` with **public** links | “Per email from …”, named private messages |
| Neutral technical phrasing of stakeholder needs | Pasted mail threads or chat transcripts |

Translate private context into neutral technical language — not who said it or which channel.

**Scope authority:** Prefer the latest **agreed** written spec on the issue over older informal messages. If sources conflict, post a short `Decision:` — do not silently shrink scope.

## Package-specific guidance

- **[verifier/AGENTS.md](verifier/AGENTS.md)** — orchestrator, PoC stack, execution backends, proxy store, CLI verify path.
- **[brain/README.md](brain/README.md)** — research-brain ledger CLI. Conventions: new verbs or flags land in the `brain schema cli` contract first (it is the anti-drift source of truth); shared test helpers live in `brain/tests/helpers.py`, never copied per file; hand-duplicated schema blocks get an identity test (see `test_evidence_items_blocks_identical`) because the pinned validator forbids `$ref`.
- **[smokes/README.md](smokes/README.md)** — fingerprint survey runnable checks. Issue deep-dives: link `smokes/<topic>/` when our smoke code exists.

## Learned preferences

- Unclear scope or missing schema: summarize status and ask clarifying questions before implementing.
- Prefer exposing existing verifier outputs over inventing new public JSON fields without a grounded draft.
- Do not mention personal machines, home-directory paths, or repos outside this workspace in shared docs.
- Design choices: use a table with tradeoffs vs the stated brief.
- Fit process to the task; do not run plan → implement → review on every turn.
- Issue/PR comments: short prefixed bullets only. No scaffolding or board-side approve rituals. Report hard blockers in chat first.
- On GitHub issues/PRs: pick the **Mermaid diagram type** that fits the content (flowchart, sequence, state, class, ER, block, timeline, …) or use tables — see **Board Mermaid and diagrams**.
- Present design choices as concrete worked artifacts (documents, tables, diffs) with a one-sentence tradeoff and a recommendation; abstract option catalogs get bounced back. For material design decisions, get an independent evaluator's web-cited take first.
- Batch independent questions into one ask; keep the free-text escape. Standing decisions made outside the board belong on the board or here, or they will be re-asked.
- Infrastructure-ish work carries no milestone unless asked.

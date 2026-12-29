# Pre-flight registration — Pangu Pro MoE vs Qwen2.5-14B

Written BEFORE any weight byte is read. Freezes §10 open questions, hypothesis
versions, thresholds logic, and the decision contract per GOAL.md. Any change
after this file is committed is a pre-registration violation.

## Hypotheses (version of record: GOAL.md in this repo, 2026-12-29 state)

- **H0** independent pretraining (Huawei denial 2025-07-05).
- **H1** attention (+ possibly other blocks) copied from Qwen2.5-14B **base**,
  continued-trained (withdrawn arXiv:2507.03014v1 allegation; σ-curve 0.927 —
  demonstration-only, never a gate).
- **H1p** copied with hidden-channel or head permutation (community allegations).
  Needs the alignment branch; element-aligned stats alone read zero.
- **H2** derived from Qwen2.5-14B-Instruct or -Coder-14B (secondary; only if
  H1 evidence is ambiguous).

## §10 open questions — resolutions at pre-flight

1. **Rehost fidelity** — evidence: config.json + code files + tokenizer hashes
   vs `openPangu/openPangu-Pro-MoE-72B-A16B` official release; sampled shard
   digests (2–3 shards or Range-samples) if network allows. Checker: the
   `fidelity` node, run by this campaign; findings recorded in
   `store/reports/fidelity.json`. Unverifiable → scope conclusions to the
   mirror revision and print that in the verdict.
2. **Cloud budget/instance** — GCP project `poc-model-provenance-validator`
   is provisioned for this work. Instance class target: ≥16 vCPU / 64 GB RAM /
   ≥500 GB NVMe (e.g. c4-standard-16 or c3-standard-16 with 500 GB pd-ssd /
   local SSD, in a region with 1 Gbps+ egress). Cost cap: **$150 USD hard
   ceiling** for compute + egress; ledger in `store/ledger/cost.jsonl`;
   watchdog aborts if disk >85% full. Requires explicit user approval before
   provisioning (asked at Wave 0 completion).
3. **Witness discovery** — DONE (witness_vetting.md, 2026-12-29). Frozen pool:
   cogito-v1-preview-qwen-14B, OpenMath-Nemotron-14B-Kaggle, legml-v0.1
   (fp32→bf16 cast), Virtuoso-Small-v2. Pangu-side class EMPTY — verdict
   must carry "no Pangu-family witness discoverable". Orientation node runs.
4. **Qwen revision pin** — to be confirmed by the `meta` node from the Hub;
   candidate `97e1e76335b7017d8f67c08a19d103c0504298c9`. Pin whatever the
   Hub returns as the current main commit of `Qwen/Qwen2.5-14B` and record
   both; the pinned sha is authoritative once written to the manifest.
5. **o_proj.bias treatment** — Pangu-only class: record, never force-compare
   against Qwen (structurally inapplicable, not negative).
6. **Alignment convergence** — decided in-run by the `align` node; if it does
   not converge, the permutation-invariant branch runs regardless and
   element-aligned statistics are reclassified per dag_parallelism.md §2 W3.

## Thresholds (anchor-relative, measured in-run; no absolute 0.99)

- s_MSA gate τ = (FT-anchor value) − pre-registered margin; anchor pair
  Qwen2.5-14B → Qwen2.5-14B-Instruct through the identical pipeline.
- Every subject number printed next to its anchor number, bootstrap 95% CI
  (B ≥ 1000, seeded 20251229).
- CKA sensitivity panels R ∈ {128, 256}, strides ∈ {4, 8}, pre-registered.
- Multiplicity policy: gates are tensorlock s_MSA (attention identity,
  element-aligned) + alignment branch (primary); orientation (secondary);
  bias/lni byte-identity and expert analysis (corroboration/diagnostic).
  σ-curve NEVER enters the verdict (demonstration-only).

## Discordance handling (pre-registered, GOAL §9)

Primary: attention identity + alignment. Secondary: orientation. Diagnostic:
everything else. Verdict outcomes: consistent-with-derivation /
consistent-with-independence / inconclusive. An abstention is valid.

## Decision contract (frozen)

- consistent-with-derivation requires: ≥2 independent evidence classes,
  clean anchors, and Pangu-witness consistency — which cannot be met
  (Pangu-side witness class empty). Therefore a derivation-consistent signal
  from attention alone publishes as **"inconclusive pending Pangu-side
  witness"** unless identity evidence (byte-identity / near-zero child delta)
  is itself decisive, in which case the report states the evidence-class
  count explicitly and flags the missing witness class.
- consistent-with-independence requires: no anchor or inversion failure
  masked a positive signal; must restate the accusation's strongest form
  (0.927 σ-curve figure, matching dimensions, conceded transformers code
  reuse) and show why weight evidence does not support it. Code reuse is NOT
  weight evidence — stated explicitly.
- Full abort → inconclusive + inventory of what was measured.

## Download backend decision (documented 2026-12-29)

`HF_HUB_DISABLE_XET=1` everywhere in this campaign. hf_xet (tested 1.5.2 and
1.8.2) stalls: laptop 51 MB then ~0; atlas 0 bytes. Root cause is upstream
xet-core #1018 (one trickle-fed range request blocks the sequential writer;
read-timeout never fires) — the fix, PR #1047 head-of-line hedging, is unmerged,
so no released wheel fixes it. Authed multi-connection HTTP reaches the same
12 MB/s pipe ceiling (bench.json), so nothing is lost. HF token (read role) is
used for all fetches on both machines.

## Cost ledger

`store/ledger/cost.jsonl`; entries: timestamp, resource, action, est. cost,
running total. Hard cap $150. VM deleted immediately after Wave 5.

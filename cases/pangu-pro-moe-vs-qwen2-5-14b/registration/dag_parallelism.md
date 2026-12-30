# DAG parallelism & optimization plan — Pangu Pro MoE vs Qwen2.5-14B

Companion to GOAL.md §4 (corrected DAG). All wall-time estimates are derived from
the measured Bilge run (.scratch/bilge/results/STATUS.md, MacBook M3 Pro 36GB,
2-worker pools, local-cache streaming I/O, `_fast_lib.py`) scaled to the Pangu
problem (48 layers, hidden 5120, 40Q/8KV heads), then adjusted for the cloud box
(≥16 vCPU, 64GB RAM, NVMe, ≥1Gbps). Scale arithmetic used throughout:

- Attention bytes per side: Bilge/Qwen3-8B ≈ 3.0 GB (36 layers × 83.9 MB);
  Qwen2.5-14B/Pangu ≈ 6.04 GB (48 layers × 125.8 MB) → **×2.0 bytes**.
  Subject+reference attention ≈ 12.1 GB (matches GOAL §3).
- svdvals/eigh FLOPs per q/o tensor: 4096³ → 5120³ ≈ **×1.95**; k/v Gram side
  stays 1024 → ×1.25. Tensor count ×1.33 (36→48 layers).
- Net heavy-node scale-up vs Bilge ≈ **×2–2.7**; cloud BLAS + more cores gives
  **×2–4** back. Peak RSS: Bilge 2.5–5.6 GB at 8B; at 5120 the fp64 Gram is
  5120²×8 B = 210 MB/tensor — the 4–5 GB/worker budget holds, but the
  GOAL §3 re-benchmark (2 → maybe 4 workers) must run on synthetic
  5120-hidden fixtures before any raised parallelism is trusted.

## 1. Dependency-vs-resource table

Resource classes: **NET** (network-bound), **DISK** (NVMe read-bound),
**CPU-SVD** (BLAS/LAPACK-heavy), **CPU-stat** (cheap numpy reductions),
**LIGHT** (JSON/metadata). "Concurrent with" states what shares the box safely
under the one-heavy-node-at-a-time memory discipline (GOAL §3).

| Node | Reads | Writes | Class | Concurrent with | Expected wall | Justification |
|---|---|---|---|---|---|---|
| S0 `meta` (pin revisions, config/index/tokenizer hashes) | Hub API metadata, <100 MB files | pinned-revision manifest, hash JSON | NET | `fidelity`, `sweep`, `bench` (all S0 nodes are independent API/Range jobs; per-repo parallel) | 5–10 min | pure API latency; no weight bytes |
| S0 `fidelity` (rehost vs official release) | rehost + openPangu config/code/tokenizer; optional sampled shard digests | fidelity report (hash table) | NET | everything in S0; after `meta` pins | 10 min (hashes) + 0–60 min optional digests | hashes are KB–MB; sampled shard digests over the ~5 MB/s pipe are the only slow part — cap at 2–3 shards or Range-sample |
| S0 `sweep` (arch sweep + bias/norm Range reads) | Range-GETs, <1 GB total | shape census, bias/norm byte hashes | NET+CPU-stat | all S0 (share the HTTP session; keep total <1 GB) | 10–20 min | <1 GB at ~5 MB/s ≈ 3–4 min transfer + light reductions |
| S0 `bench` (Range-GET benchmark) | HTTP 206/Content-Range probes | throughput curve JSON | NET | all S0 | 5 min | Bilge lesson (GOAL §2.3): one smoke did Range-GETs against a full cache — benchmark BEFORE relying on remote ranges |
| S1 `snap` (verified snapshot subject+ref+anchor+witnesses) | Hub, ~320 GB total (144 + 29.5 + 29.5 + ~4×29.5) | content-addressed blob store + digests | NET/DISK | `adapt` (reads only small code files); feature extraction for repos already landed (see §2 pipeline) | 1–2 h | 320 GB @ 1 Gbps ≈ 45 min theoretical; real stacks 1.5–3×. Order smallest-first: ref → anchor → witnesses → subject |
| S1 `adapt` (adapter contract + known-answer tests) | rehost `modeling/configuration_pangu_moe.py` (static read), `pb-smoke-qwen3-upcycle` fixture | name map, shape census, comparability matrix, KAT results | CPU-stat (light) | `snap` (disjoint: code files vs weight blobs; KATs run on local synthetic fixtures, zero 144 GB touch) | 30–60 min | static read + fixture KATs; CPU-light by design (GOAL §5) |
| S1 `align` (permutation alignment, train layers, held-out eval) | subject+ref attention tensors (~12 GB), `adapt` map | per-layer permutation/alignment artifacts, convergence verdict | CPU-SVD (the heaviest node) | `bias`, `lni`, `fp` (light, disjoint tensors); NOT `attn` scoring or `wit` | 30–90 min | per-layer Gram/spectral alignment on 5120×5120 fp64 (210 MB/tensor, ~1.3e11 FLOPs each); 48 layers; highest variance estimate — pre-register a wall budget + abort |
| S2 `attn` (tensorlock s_MSA, anchor-relative) | per-checkpoint feature JSONs (from extraction pass), anchor pair features | s_MSA + QPS + Eq.6/Eq.7 per-layer curves | CPU-stat + CPU-SVD (spectral entropy needs full svdvals) | `bias`/`lni`/`fp` before it; serialize vs `align`/`wit` | 25–40 min scoring, after features | Bilge: 1482 s for 2 pairs at 8B/2 workers → ×2.5 scale ≈ 60–70 min laptop-class; cloud 4 workers ≈ 25–40 min. Feature extraction itself is folded into the `snap` pipeline (§2) |
| S2 `bias` (q/k/v bias byte-identity) | 192 Pangu + 144 Qwen bias tensors, <1 MB total | byte-identity table | DISK/LIGHT | `align`, `attn`, `lni`, `fp` (all heavier nodes) | seconds–minutes | trivial byte compare; GOAL §2: o_proj.bias is Pangu-only class — record, don't force-compare |
| S2 `lni` (LN/norm byte-identity + embedding histograms) | norm tensors (~50 MB), embeddings 153,376×5120 + 152,064×5120 (~1.6 GB/side bf16) | norm identity table, token-aligned embedding histograms | DISK+CPU-stat | `align`, `attn`, `fp` | 5–15 min | 3.2 GB streamed read + O(N) histogram binning; token-string alignment build is CPU-light |
| S2 `fp` (σ-curve repro, DEMONSTRATION-ONLY) | same msa_features as `attn` (shared) | intrinsic r per-role figure | CPU-stat (LIGHT once features exist) | everything | ~1 min | Bilge: 3.9 s compute at 8B after features; ×scale ≈ 10–15 s. Shares the tensorlock feature pass — schedule last, lowest priority, NEVER a gate |
| `interim` (attention verdict checkpoint) | `attn`+`bias`+`lni` JSONs | interim artifact (content-addressed) | LIGHT | nothing needed | minutes | JSON assembly + seeded bootstrap CIs (B≥1000) on scalars |
| S3 `wit` (witness calibration triple FIRST, then orientation) | base/Instruct/subject/witness attention features (attention-only, ~6 GB/side) | witness_calibration.json, witness.json (rho/eta, pooled argmin, LOO) | CPU-SVD (heavy) | nothing heavy — serialize vs `attn`/`align`/`exp` | calibration ~35 min + orientation ~20–40 min | Bilge: calibration 773.8 s, orientation 341–367 s (5 witnesses, 15 unordered pairs, 8B, 2 workers, peak 2.5–5.6 GB) → ×2–2.7 scale, cloud workers back |
| S3 `exp` (expert subspace, EXPLORATORY, pilot-gated) | synthetic Pangu-shaped fixtures first; real experts only if pilot has power | pilot power/specificity report; shortlist assignments | CPU-SVD (heaviest, optional) | nothing heavy; only "if capacity remains" | pilot: 30–60 min; full run gated | naive 86,016×13,824 pairs/layer ≈ 1.19B — never the default (GOAL §8); sketch+ANN shortlist + exact rescore instead (§4) |
| `synth` (decision contract + calibration table) | all prior artifacts | verdict / inconclusive / abstain | LIGHT (laptop-parallelizable) | — | minutes | reporting only; discordance policy pre-registered |

## 2. Critical path and optimal schedule

**Critical path:** `bench` → `snap` → `adapt`(KAT gate) → `align` → `attn` →
`interim` → `wit` → `synth`. Dominated by `snap` (network, 1–2 h) and the two
CPU-SVD nodes. Serialized total ≈ 12–18 h; the schedule below targets **4–7 h**
wall on the cloud box.

**Wave 0 — laptop (all four S0 nodes concurrently).** `meta` ∥ `fidelity` ∥
`sweep` ∥ `bench` are independent API/Range jobs; run per-repo parallel with a
shared HTTP session and the <1 GB budget. `bench` must precede `snap` planning
(it validates whether Range-GET can substitute for any full download — per
Bilge lesson it usually can't; cache-first).

**Wave 1 — cloud.** Start `snap` immediately, **smallest-first**:
ref (29.5 GB) → anchor Instruct (29.5 GB) → witnesses (~4×29.5 GB) → subject
(144 GB). Concurrently run `adapt` — it reads only code/config files (already
fetched in Stage 0) and runs known-answer tests on the local
`pb-smoke-qwen3-upcycle` fixture, so it touches zero weight bytes and never
competes with the download.

**Pipelined extraction (the single biggest scheduling win).** Attention
feature extraction is layer-by-layer, per-tensor streaming: as each shard
lands, extract that shard's per-tensor features (std/skew/kurt, trace terms
trXX/trYY/trXY, spectra) into content-addressed feature JSONs. Anchor,
witness, and reference features are computed **in parallel with subject
download** because they read different, already-complete files. One extraction
pass per checkpoint feeds every downstream consumer (`attn`, `fp`, `wit`) —
this is the Bilge "shared parent features" pattern generalized: I/O becomes
O(checkpoints), not O(pairs).

**Wave 2.** When subject+ref land: `align` (heavy CPU-SVD) runs alone among
heavy nodes, while the three light Stage-2 consumers — `bias`, `lni`, `fp` —
run concurrently against their disjoint tensor classes (biases <1 MB, norms
~50 MB, embeddings 1.6 GB/side). They depend only on `adapt`, not on `align`
(per the DAG: `adapt → bias & lni & fp`), so they fill the `align` window at
<2 GB RSS combined.

**Wave 3.** `attn` scoring consumes the precomputed feature JSONs (CPU-stat +
svdvals for spectral entropy). It waits on `align` only for the
element-aligned vs permutation-invariant path decision (GOAL §10f); if
alignment fails to converge, the invariant branch proceeds and `attn`'s
element-aligned statistics are reclassified accordingly. `interim` assembles
as soon as `attn`+`bias`+`lni` finish.

**Wave 4.** `wit` — serialize after `attn` (both heavy). Order inside the
node is fixed by GOAL §7: **true-child calibration triple FIRST**
(base→Instruct with the witness pool; witnesses must invert or the instrument
is broken), then subject orientation with per-witness rho/eta and
leave-one-out pooling. Witness features were already extracted in Wave 1–2.

**Wave 5.** `exp` pilot only if capacity remains, synthetic fixtures first.
`synth` last; its bootstrap CIs and sensitivity panels can be copied to the
laptop and run there (CPU-stat on small JSONs).

Scheduling invariants (from GOAL §3, non-negotiable): one heavy node at a
time; ≤2 workers until the 5120-scale re-benchmark passes (then ≤4 on 64 GB);
node-level checkpoints + resume make every wave idempotent — a failed optional
branch never erases completed evidence; disk-fence watchdog aborts at 85% full
(320 GB of blobs on a 500 GB NVMe leaves little slack — verify free space
before Wave 1).

## 3. Method-level optimization list

For each smoke: complexity, what Bilge/FastAnalysis already proved, what is
newly possible at 5120/48 scale, and the numerics classification.
**Numerics-changing optimizations are NOT allowed without synthetic-fixture
verification (max deviation 1e-16 / subspace overlap 1.0, per FastAnalysis
protocol, .scratch/bilge/results/STATUS.md). Pure I/O/scheduling changes are
always allowed.**

### tensorlock s_MSA (+ QPS, Eq.6 distance, Eq.7 spectral entropy)
- **O-what:** features O(N) per tensor; QPS NMI O(N) with 500 k stride cap;
  Eq.6 norms O(N); Eq.7 spectral entropy needs the **full** singular spectrum
  per tensor — svdvals on 5120×5120 ≈ 1.3e11 FLOPs, 48 layers × 4 roles × 2
  sides ≈ 384 calls ≈ the dominant cost.
- **Proved (Bilge):** per-tensor streaming reads, exact bf16→fp32 native-dtype
  casts; scipy `svdvals` (GESVD, values only) instead of full SVD — identical
  values; 2-worker pools; shared parent features across pairs. Tensorlock
  anchor run: 1482 s / 3.7 GB peak for 2 pairs at 8B.
- **Further:** single extraction pass shared with `fp` and `wit` (pure
  scheduling); cache spectra once, reuse across sensitivity panels. **Do NOT**
  replace full-spectrum svdvals with Gram+eigsh top-k for spectral entropy —
  normalized entropy p_i = σ_i²/Σσ_j² needs the whole spectrum; top-k would
  silently change numerics. If gesdd (divide-and-conquer) is tried for speed,
  it is numerics-changing → fixture-verify first.
- **Class:** streaming/caching/worker-count = allowed; svd driver swaps and
  any top-k truncation = verify-first.

### gate-spectral CKA
- **O-what:** per gate-like tensor, top-r singular values → spectral entropy
  f = exp(H) → 8-segment profile → linear CKA (Pearson on 8-vectors). Top-r
  only — unlike tensorlock Eq.7.
- **Proved:** Gram+eigsh top-k on the smaller Gram side in place of full eigh
  — **11.4× faster, verified 1e-16 / subspace overlap 1.0** (witness runner,
  same trick applies here); local-cache forcing (`range_read=False`); runs:
  802 s (unrelated pair) / 1294 s (FT pair) at 8B.
- **Further at Pangu scale:** subject is MoE — 64 routed (1344×5120) + shared
  gate tensors per layer ≈ 3,072 routed tensors; each Gram is 5120² fp64
  (210 MB) — fits per-tensor budget. **CKA panel precomputation:** extract
  each tensor's spectrum once, then evaluate all pre-registered sensitivity
  panels (R∈{128,256}, strides∈{4,8}) from the cached spectra — turns a 4×
  panel sweep into a 1× extraction (pure caching, allowed). Aggregation is
  order-fixed (collect then reduce in layer order) so worker parallelism
  stays bit-stable.
- **Class:** eigsh swap = already fixture-verified at 8B — **re-verify on
  5120-shaped synthetic fixtures** before the real run (cheap, minutes);
  panel precomputation = allowed.

### CRS (branch signatures mlp/qk/vo)
- **O-what:** per-layer centered signatures + Hungarian assignment
  (linear_sum_assignment) — O(n³) on 5120×5120 branch matrices; mlp branch is
  structurally N/A for MoE-vs-dense (record as structurally-inapplicable, not
  a negative); qk/vo branches are the usable ones.
- **Proved:** CRS ran clean on the Bilge pair (0.0049, banked) with streaming
  I/O; kv-head expansion handled by `_lib.hub`.
- **Further:** the Hungarian cost matrix is built from centered branch
  matrices — build it in row-chunks from the streamed tensor (same values,
  different summation order = technically numerics-adjacent; keep whole-matrix
  since 210 MB fits, and only chunk if RSS re-benchmark forces it). No
  shortcut changes the assignment problem itself.
- **Class:** I/O = allowed; chunked Gram accumulation = verify-first if used.

### Witness orientation (+ true-child calibration)
- **O-what:** per (unordered pair, tensor): delta Frobenius inner products +
  top-16 right-singular basis. Bilge run: 15 pairs × 144 tensors at 8B,
  341–367 s, peak 2.5 GB; calibration triple 773.8 s, 5.6 GB.
- **Proved:** trace-term decomposition (trXX/trYY/trXY per pair, exact
  algebraic rearrangement of the smoke's delta inner products — 1e-16);
  Gram+eigsh top-16 with deterministic v0 and full-eigh ARPACK fallback
  (subspace overlap 1.0); V(−Δ)=V(Δ) basis reuse; 2-worker pool over
  (pair, tensor) jobs; shared parent features (each checkpoint read once).
- **Further at 5120:** Gram fp64 doubles to 210 MB/tensor — still inside
  4–5 GB/worker with 2 workers; 4 workers (post-re-benchmark) would put
  transient Grams at ~850 MB — fine on 64 GB. Keep the fp64 casts for trace
  terms (26 M-element dot products; fp32 accumulation is numerics-changing
  and NOT worth it). Leave-one-out pooling is O(pool) on cached per-witness
  scalars — trivial.
- **Class:** all proved items = allowed (re-verify eigsh at 5120 on fixtures);
  fp32 trace terms = forbidden without verification (and pointless — fp64 is
  not the bottleneck).

### Expert subspace analysis (EXPLORATORY, pilot-gated)
- **O-what:** naive 86,016 × 13,824 per layer ≈ 1.19B pairs — never the
  default (GOAL §8).
- **Possible at scale:** JL sketch both sides to d≈256 (86,016×256 fp32 ≈
  88 MB; brute-force sketch matmul ≈ 3e11 FLOPs ≈ minutes on 16 vCPU — no ANN
  library even needed at this size), take a shortlist of ~top-100 candidates
  per neuron, **exact-rescore** the shortlist in fp64 (restores exactness for
  accepted assignments), then neuron-triplet (gate-row/up-row/down-column)
  consistency checks. Blinded synthetic Pangu-shaped pilot decides
  power/specificity before any real expert bytes are touched; a failed pilot
  ≠ rejection of upcycling.
- **Class:** sketching is approximation = numerics-changing, but this branch
  is exploratory (never a gate) and exact rescoring bounds the accepted-set
  error; still fixture-verify the pilot end-to-end.

### Byte-identity (bias, LN/norm) + embedding histograms
- **O-what:** O(N) reads, exact compares; embeddings 1.6 GB/side streamed once.
- **Proved:** streaming per-tensor reads; tokenizer findings handled
  separately (Bilge: 2/144,000 same-ID string matches → token-STRING
  alignment is mandatory, never token-ID).
- **Further:** sha256 per tensor against the official openPangu release as the
  fidelity complement; histogram binning is parameterized, not numerics-risk.
  Fully parallelizable with any heavy node (disjoint tensors, <1 GB RSS).
- **Class:** all allowed.

### σ-curve repro (`fp`, demonstration-only)
- **O-what:** per-layer std over attention weights — a strict subset of
  tensorlock's `msa_features`. **Share the feature pass; never re-read
  weights.** Bilge: 3.9 s compute at 8B.
- **Class:** allowed; scheduled last, never a gate, never an ensemble vote.

## 4. Laptop vs cloud split

**Laptop (M3 Pro, 36 GB, ~5 MB/s pipe) — parallelize:**
- All four Stage-0 nodes concurrently (per-repo API probes are embarrassingly
  parallel; share one HTTP session, <1 GB total Range budget).
- Witness vetting metadata work (Hub API cards, revision pinning) — zero
  weight bytes.
- Post-run analysis after artifacts copy down: per-layer/per-role curve
  plotting, seeded bootstrap CIs (B≥1000) on scalar features, sensitivity
  panels from cached spectra, decision-contract drafting, the verdict doc.
  All CPU-stat on KB–MB JSONs; run as many as you like in parallel.
- Fixture-side verification runs (FastAnalysis protocol re-verification at
  5120 shape) — synthetic tensors generated locally, seconds-to-minutes.

**Laptop — serialize / forbid:**
- NEVER weight-byte reads over the pipe: attention-only is 12.1 GB ≈ 45+ min
  at perfect 5 MB/s (GOAL §3); Plan B's ~30 GB external-SSD fallback is the
  only exception and is itself pre-registered, not improvised.

**Cloud — parallelize:**
- `snap` ∥ `adapt`; pipelined per-shard feature extraction ∥ ongoing downloads;
  anchor/witness feature extraction ∥ subject download (different files);
  `align` ∥ {`bias`, `lni`, `fp`} (one heavy + three light).

**Cloud — serialize (one heavy node at a time, per memory discipline):**
- `align`, `attn` scoring, `wit` (calibration then orientation), `exp` — each
  is CPU-SVD/BLAS-heavy with multi-GB worker footprints. Interleaving them on
  the same box risks the 4-concurrent-9B-load crash class (Bilge lesson 1)
  and muddies the cost ledger. The 2→4 worker re-benchmark on 5120-shaped
  synthetic fixtures is itself the first cloud compute job — it gates every
  later parallelism assumption above.

# Goal: Pangu Pro MoE vs Qwen2.5-14B weight-lineage test

Objective for a future session. The executor has no access to earlier sessions.

Ground rules: static white-box weight analysis only. No forward passes. Never execute
`trust_remote_code`. Behavioral probes never act as gates. Every threshold is
anchor-relative, measured in-run. Correlated probes are not independent votes. An
inconclusive verdict is an acceptable outcome.

## 1. Question and scope

**Question:** Is `IntervitensInc/pangu-pro-moe-model` @ `de0cda650ed01675fbe689f9a525b6a8767981d5`
weight-derived from `Qwen/Qwen2.5-14B` @ `<pin at pre-flight; candidate 97e1e76335b7017d8f67c08a19d103c0504298c9>`?

Hypotheses, registered before any weight byte is read (cite the exact claim version tested):

- H0: independent pretraining (Huawei's denial, 2025-07-05).
- H1: attention and possibly other blocks copied from Qwen2.5-14B **base**, then
  continued-trained. This is the withdrawn arXiv:2507.03014v1 allegation (σ-curve 0.927).
- H1p: copied with hidden-channel or head permutation (later community allegations).
  Permutation makes element-aligned statistics read zero, so it needs an alignment
  branch, not just gates.
- H2: derived from Qwen2.5-14B-Instruct or Qwen2.5-Coder-14B. Different reference,
  different witness pool. Secondary; test only if H1 evidence is ambiguous.

Scope limits (print these in the verdict):

- The subject is an unofficial rehost. Verify fidelity against Huawei's official
  openPangu-Pro-MoE-72B-A16B release: at minimum the config, code, and tokenizer
  hashes; sampled shard digests if the network allows. If you cannot verify it,
  scope every conclusion to the mirror revision and say so in the verdict.
- The 718B sibling is a different case (MLA config) and out of scope.
- Distillation from outputs is out of scope; this test reads weights only.
- Make no claims about legal fault or vendor culpability. Do not use "stolen" or
  "plagiarized"; write "consistent (or inconsistent) with derivation under
  <named probes plus anchors>". Cite Huawei's denial and the conceded transformers
  code reuse. Code reuse is not weight evidence; state this explicitly so no
  reader conflates the two.

## 2. Known facts and priors (with sources; do not re-litigate)

- Shapes: hidden 5120, 48 layers, 40 Q-heads, 8 KV-heads match on both sides.
  Pangu extras: 192 attention-bias tensors versus Qwen's 144 (an extra o_proj
  bias), vocab 153,376 (SentencePiece, GPT-NeoX-style header) versus 152,064
  (BPE), rope_theta 16M versus 1M, 64 routed experts of width 1344 plus a shared
  5376 versus a dense 13824 FFN, MoGE router and router_scale. Pangu has no fused
  QKV; verify from the headers rather than assuming.
- The accusation instrument (σ-curve Pearson, mean 0.927) is demonstration-only.
  Its own figure saturates at 0.85 to 0.95 for unrelated pairs, its
  Llama-70B-versus-8B known-lineage control reads 0.1886, and the Bilge run
  measured 0.515 for a proven-independent same-architecture pair against 0.990
  for a finetune anchor (RedHatResearch/aibom-security #26 deep-dive). Reproduce
  the 0.927 as a figure from a withdrawn report; never use it as a gate or an
  ensemble vote.
- Bilge session lessons (`.scratch/bilge/` in this repo):
  1. Four concurrent 9B fp32 loads crash a 36 GB machine. Serialize heavy jobs.
  2. Artifacts in /tmp die on reboot. Use a persistent content-addressed store.
  3. One smoke did network Range-GETs against a full local cache. Read cache
     first, and benchmark remote Range behavior before relying on it.
  4. Calibration anchors made every verdict readable.
  5. Witness-inversion trap: witnesses descending from the child-side endpoint
     share the child's delta and vote "child" regardless of truth
     (`.scratch/bilge/results/witness_calibration` and `STATUS.md`).

## 3. Hardware contract (hard constraints)

| Role | Machine | Allowed work |
|---|---|---|
| Stage 0 and analysis | Laptop, 36 GB unified memory, no discrete GPU, ~5 MB/s uplink, 50 to 80 GB free | API, metadata, config, and tokenizer probes (under 1 GB); analysis of feature JSONs; writing. Never read weight bytes over the uplink: attention-only is 12.1 GB, which is 45 minutes or more at a perfect 5 MB/s, and real Range-GET stacks sustain a fraction of that. |
| Weight bytes | Cloud VM: at least 16 vCPU, 64 GB RAM, at least 500 GB NVMe, at least 1 Gbps | Full verified snapshot of subject (143.98 GB), reference (29.54 GB), anchor, and witnesses; all tensor reads from local disk. 144 GB at 1 Gbps takes 20 to 35 minutes. Compute totals a few hours; the preparation is the real work, so budget days for diligence. |

Plan B if cloud is unavailable (registered here, not improvised mid-run): Stage 0
plus attention-only shard analysis from roughly 6 of 29 shards (about 30 GB) on an
external 1 TB SSD. The witness, anchor, and expert phases abstain, with explicit
accounting.

Memory discipline: memmap safetensors slice reads, per-tensor materialization, at
most 4 to 5 GB RSS per worker, at most 2 workers (proven at 9B; re-benchmark at
5120-hidden scale before trusting it, and make that re-benchmark the first cloud
compute job, because it gates all later parallelism). Run one heavy node at a
time. A watchdog aborts the run when the disk passes 85% full. Keep a cost ledger
with hard caps. Checkpoint and resume at node level. Never load a whole model or
a whole shard. Never write artifacts to /tmp.

Parallelism and optimization plan: see `.scratch/pangu/dag_parallelism.md` for
the full node-by-node resource table, the wave schedule, and the per-method
optimization list with numerics classification. Headlines: the serialized
critical path is 12 to 18 hours; the wave schedule compresses it to 4 to 7 hours.

- Wave 0: all Stage-0 nodes run concurrently on the laptop.
- Wave 1: snapshot downloads smallest-first while the adapter contract is built
  (it reads no weight bytes); feature extraction pipelines over the download
  stream, one extraction pass per checkpoint feeding the tensorlock, intrinsic,
  and witness nodes, so I/O scales with checkpoints, not pairs.
- Wave 2: the heavy alignment node runs alone while the three light probes on
  disjoint tensors run beside it (bias byte-identity, LN and embedding
  histograms, σ-curve reproduction; under 2 GB combined).
- Wave 4: witness orientation, strictly after the true-child calibration triples.

Guards: Gram-plus-eigsh top-k is valid for witness bases but not for tensorlock
Eq. 7 entropy, which needs the full singular spectrum. Precompute CKA sensitivity
panels from stored spectra (pure caching). Use a JL sketch plus exact fp64
rescoring for expert analysis, pilot-gated. Re-verify every optimization that
changes numerics on synthetic fixtures at 5120 shape (1e-16 tolerance, per the
FastAnalysis protocol).

## 4. DAG (lazy materialization, gated stages)

```mermaid
flowchart TD
  subgraph S0["Stage 0 — laptop, zero weight bytes"]
    meta["pin revisions<br/>config/index/tokenizer hashes"]
    fidelity["rehost-fidelity check<br/>vs official release"]
    sweep["arch sweep + bias/norm<br/>Range reads (<1GB)"]
    bench["Range-GET benchmark<br/>206/Content-Range verified"]
  end
  subgraph S1["Stage 1 — cloud, gated"]
    snap["verified snapshot<br/>subject+ref+anchor+witnesses"]
    adapt["adapter contract<br/>+ synthetic known-answer tests"]
    align["permutation alignment branch<br/>fit on train layers, held-out eval"]
  end
  subgraph S2["Stage 2 — cloud, attention-only ~12.1GB"]
    attn["tensorlock s_MSA<br/>(anchor-relative threshold)"]
    bias["q/k/v bias byte-identity<br/>(<1MB, head-matching evidence)"]
    lni["LN/norm byte-identity<br/>+ embedding histograms<br/>(token-aligned, not ID)"]
    fp["sigma-curve repro<br/>DEMONSTRATION-ONLY"]
  end
  subgraph S3["Stage 3 — cloud, conditional"]
    wit["witness vetting +<br/>orientation (attention-only)"]
    exp["expert subspace analysis<br/>EXPLORATORY, many-to-one<br/>(only if capacity remains)"]
  end
  S0 --> S1 --> S2 --> S3
  snap --> adapt --> align --> attn
  adapt --> bias & lni & fp
  attn & bias & lni --> interim["INTERIM ATTENTION VERDICT<br/>(checkpoint artifact)"]
  wit & interim & fp --> synth["pre-registered decision contract<br/>+ calibration table<br/>verdict / inconclusive / abstain"]
```

Semantics: every node writes content-addressed artifacts, keyed by revision or
blob digest, tensor name, and adapter or code version, outside /tmp. Nodes carry
RAM, disk, network, and wall budgets. A failed optional branch never erases
completed evidence. Distinguish scored, structurally inapplicable,
invalid-calibration, unavailable, incomplete, and failed. None of the latter five
counts as a negative.

## 5. Adapter contract (gated milestone; no real-pair score before it passes)

Statically read `modeling_pangu_moe.py` and `configuration_pangu_moe.py` from the
rehost. Read the file; never execute it. Produce:

- an explicit Pangu-to-canonical name map,
- a shape census against both index.json files,
- an element-comparability matrix: q/k/v/o weights and biases comparable;
  o_proj.bias a Pangu-only class; embed and lm_head not comparable (vocab
  mismatch, token-string alignment only); experts and router not comparable to
  anything dense.

Known-answer tests before any 144 GB download: exact-copy round trip, injected
hidden-channel and head permutation recovery, wrong-shape and wrong-vocab
rejection, and neuron-triplet (gate-row, up-row, down-column) consistency. Validate
the adapter on the `pb-smoke-qwen3-upcycle` fixture first.

## 6. Calibration matrix (anchors run through the identical pipeline)

| Control | Role |
|---|---|
| Qwen2.5-14B → Qwen2.5-14B-Instruct | official FT anchor; the s_MSA threshold is this anchor's value minus a pre-registered margin, not an absolute 0.99; also measures the shared-delta inversion band |
| at least one vetted direct-base community SFT | second anchor, only if its delta is base-declared and measurable |
| Qwen2.5-7B vs 14B | cross-scale family-inflation control |
| Bilge-9B vs Qwen3-8B (PR #120) | same-architecture independent negative; context only, different stack |
| pb-core-du-from-dense plus a synthetic Pangu-shaped upcycle (exact copy, permuted, drifted, independent) | pipeline mechanics on known ground truth |
| cross-layer and random same-shape nulls | null bands for every statistic |

No same-architecture independent negative exists at 72B; state this. Negative
calibration leans on published controls as context, not gates. Print every subject
number next to its anchor number. Bootstrap 95% CIs (B at least 1000, seeded).
Sensitivity panels (R in {128, 256}, strides in {4, 8}) for every CKA claim,
selected by pre-registration, not post hoc. State the multiplicity policy.

## 7. Witness SOP (freeze pre-run; a post-hoc swap is a pre-registration violation)

A = Qwen/Qwen2.5-14B base (pinned). B = the pinned Pangu mirror.

Per-witness vetting record (card URL plus archive, revision, declared base exact
id): measure the delta cosine against both the base and the Instruct endpoints;
assign the witness to the endpoint it overlaps; exclude it if ambiguous or if it
shares the child-side delta.

Prefer:

1. full SFTs declaring `base_model: Qwen/Qwen2.5-14B` exactly;
2. LoRA adapters on the base (cleanest delta read; check the delta norm first,
   because near-zero deltas sit at the noise floor; use as one of at least three).

Require at least three passing witnesses from at least two organizations and two
artifact classes, plus at least one non-Qwen witness as an orientation null-check.

Default-exclude until verified: DeepSeek-R1-Distill-Qwen-14B (endpoint ambiguous
in its card), Qwen2.5-Coder, Qwen2.5-Math, and QwQ (different training regimes),
quantized or GGUF rehosts, unsloth and MLX mirrors, merges, and LoRA-only repos
without a documented merge.

Leads to vet (not automatic): deepcogito/cogito-v1-preview-qwen-14B,
jhu-clsp/rank1-14b, VAGOsolutions/SauerkrautLM-v2-14b-SFT,
TIGER-Lab/One-Shot-CFT-Math-Qwen-14B.

Frozen pool (8 candidates vetted; full record in `.scratch/pangu/witness_vetting.md`):

| Witness | Declared base | Why |
|---|---|---|
| deepcogito/cogito-v1-preview-qwen-14B | Qwen2.5-14B base (YAML plus blog) | Strong anchor: unambiguous base declaration, near-exact arch (vocab 151665), bf16 safetensors, large independent SFT-plus-IDA delta |
| nvidia/OpenMath-Nemotron-14B-Kaggle | Qwen2.5-14B base (card plus arXiv 2504.16891) | base-declared plain math SFT, paper-backed; the non-Kaggle `-14B` sibling is the cleaner fallback |
| legmlai/legml-v0.1 | Qwen2.5-14B base | vanilla full SFT from base with a modest delta; calibrates the sensitivity floor; cast fp32 to bf16 first (about 59 GB fp32) |
| arcee-ai/Virtuoso-Small-v2 | Qwen2.5-14B base | distillation-regime contrast (DeepSeek-v3 teacher plus DPO); tests the vote under a very different regime |

Reserves: ASearcher-Local-14B and ASearcher-Web-14B (base-declared RL witnesses,
but .bin fp16; convert to safetensors first). Sailor2-20B serves only as an
expansion-mismatch control: its 64 layers break per-tensor alignment. Excluded:
arcee-ai/SuperNova-Medius, a concrete example of the endpoint trap. Its YAML says
base, its prose says Instruct, and both of its teachers are Instruct models.

Pangu-family witness hunt (done 2026-12-29): no finetunes, LoRAs, or rehosts of
pangu-pro-moe exist on the Hub. openPangu derivatives (HuatuoGPT-3-7B-Pangu,
TRIP-PanGu1B-FFT, op_pangu) all descend from the Embedded-1B/7B line, not
Pro-MoE. The Pangu-side witness class is confirmed empty, so the verdict rests on
the Qwen-side pool above, and the final report carries the explicit line "no
Pangu-family witness discoverable".

Orientation rules: run the same pool on base-to-Instruct true-child calibration
triples first. The witnesses must invert there, or the instrument is broken.
Report per-witness rho and eta plus leave-one-out pooling. Fewer than two usable
witnesses means the node abstains; an abstained orientation is a valid outcome, a
fabricated one is not. If aligned Pangu attention is nearly identical to Qwen
(near-zero child delta), orientation is degenerate: identity evidence takes over,
so do not force it.

## 8. Expert-lineage analysis (exploratory only; never a gate)

The existing smoke is out of distribution here: moe-expert-lineage assumes an MoE
parent with integer expert correspondence. Pangu has 64 routed experts of width
1344 plus a shared 5376, totaling 86,016 slots, against Qwen's 13,824 neurons.
13824 divided by 1344 is not an integer, so a disjoint carve is impossible; any
copying story needs repetition, splitting, or pruning, hence many-to-one
assignment and neuron-triplet consistency, with sketch or ANN shortlists plus
exact rescoring. The naive 86,016 by 13,824 comparison per layer is about 1.19
billion pairs, which is not a sensible default. Pilot on blinded synthetic
Pangu-shaped positives and negatives at a few layers; rent cloud only if the
pilot has power and specificity. A failed pilot does not reject upcycling.
Router-Gram against dense Qwen is structurally inapplicable (no dense
counterpart); run the tiny router tensors as corroboration context only, labeled
as such.

## 9. Reporting and failure policy

- Report per-layer and per-role curves, not one scalar. Every number carries its
  JSON path, its anchor value, and a CI. Store raw feature JSONs
  content-addressed with seeds.
- Evidence classes: gate, calibration-anchor, corroboration-context,
  demonstration-only. The σ-curve reproduction is demonstration-only and never
  enters the verdict.
- Register discordance handling before the run (primary: attention identity and
  alignment; secondary: orientation; diagnostic: everything else).
- Two-sided pre-mortem. If the verdict is consistent-with-derivation, require at
  least two independent evidence classes, clean anchors, and Pangu-witness
  consistency before publishing; otherwise publish "inconclusive pending X". If
  the verdict is consistent-with-independence, verify that no anchor or inversion
  failure masked a positive signal, then state the accusation's strongest form
  (the 0.927 figure, the matching dimensions, the code-reuse notice) and show why
  the evidence does not support it. A full abort yields "inconclusive" plus an
  inventory of what was measured.
- Publish through the #26 and #83 field-case process. A second agent reviews
  before any public post.
- After the verdict only: fixture PR to provenancebench/pairs.yaml (see open PR
  #120; do not assume it merged). Include an artifact inventory and a deletion
  schedule for the 144 GB snapshot: who deletes it, and when.

## 10. Open questions to resolve at pre-flight

1. Rehost fidelity: what evidence suffices, and who checks it.
2. Cloud budget and instance approval.
3. Witness discovery outcome, which decides whether the orientation node runs.
4. Confirm which Qwen/Qwen2.5-14B revision to pin.
5. The o_proj.bias treatment class.
6. Whether the Pangu alignment converges. If it does not, the permutation branch
   decides the feasibility of element-aligned probes, and the
   permutation-invariant branch runs regardless.

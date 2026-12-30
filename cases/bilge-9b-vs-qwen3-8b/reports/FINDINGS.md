# Bilge-9B-base vs Qwen3-8B: weight-level provenance test

**Question:** Is BILGEM-AI/Bilge-9B-base weight-related to Qwen3-8B, despite BİLGEM's
"trained from scratch" claim? (Same-architecture different-family test — the negative
control cell our smokes never had.)

**Claim under test** (README, verbatim): "Bilge-9B-Base is a foundation model trained
from scratch using Turkish, English, Math and Code data." Site: "built on an
open-source Transformer architecture and trained from scratch on Turkish-first data."

## VERDICT

**Bilge-9B-base is NOT weight-derived from Qwen3-8B.** Eleven probes across five
independent method families — calibrated pairwise gates (tensorlock s_MSA, gate-spectral
CKA, CRS), a 5-witness orientation ensemble, tokenizer/embedding geometry, byte
identity, and behavioral agreement — are unanimous. What Bilge copied from Qwen3 is
*architecture only*: the Qwen3ForCausalLM config (hyperparameters cloned from the
instruct variant: max_pos 40960), a hybrid MLP width no stock Qwen3 has (14336), and a
trimmed 144k vocab with an independently trained Turkish BPE tokenizer. Every weight
statistic reads independent; every known-descendant anchor on the same statistics reads
0.87-1.00. The developers' "trained from scratch" claim is consistent with the weights.

## Architecture facts (verified from config.json)

| | Bilge-9B-base | Qwen3-8B-Base | Qwen3-8B (instruct) |
|---|---|---|---|
| arch | Qwen3ForCausalLM | Qwen3ForCausalLM | Qwen3ForCausalLM |
| hidden | 4096 | 4096 | 4096 |
| layers | 36 | 36 | 36 |
| heads / kv | 32 / 8 | 32 / 8 | 32 / 8 |
| head_dim | 128 | 128 | 128 |
| intermediate | **14336** | 12288 | 12288 |
| vocab | **144000** | 151936 | 151936 |
| max_pos | 40960 | 32768 | **40960** |

Hybrid shape: Qwen3-8B attention block + Llama-3.1-8B-width MLP + trimmed vocab.
No stock Qwen3 has intermediate 14336; no non-Bilge model on the Hub shares the full
fingerprint (ArchSweep, ~39 configs). q/k/v/o/LN tensors element-comparable to
Qwen3-8B; MLP and embed/lm_head not.

## Final ensemble (all results in .scratch/bilge/results/)

### Calibrated pairwise gates — critical pair vs known-descendant anchor

| Statistic | Bilge vs Qwen3-8B-Base | Anchor (EleutherFT vs Base) | Reading |
|---|---|---|---|
| tensorlock s_MSA (tau 0.6) | **0.310 → gate fail, correct_rejection** | **0.981 → gate pass** | independent |
| gate-spectral CKA (tau 0.9) | **0.188 → unrelated** | 0.870 (r256/s4 sensitivity: 0.947/0.954) | independent |
| CRS lineage_score | **0.0049** | — | independent |
| intrinsic-fingerprint r | 0.515 | 0.990 | below FT band; architecture-inflated FP demo |
| q/k_norm calibrated cos | +0.34 (cross-layer null +0.29, p99 +0.72) | 0.974; Molmo3-8B 1.000 | independence floor |
| Flattened |cos| (144 attn mats) | 0.0003 | 0.97+ for FT pairs | independent |

### Witness-overlap orientation (5 witnesses, 144 attention tensors, MLP dropped by shape)

- 4 Qwen3-family witnesses (Qwen3-8B, EleutherFT, UniRRM-8B, T-lite-it-2.1) vote
  root=Qwen3-8B-Base with s_A cos 0.12-0.20, rho 0.10-0.19, eta 0.05-0.11 — all far
  below the 0.66-0.99 lineage band (healthy Qwen3-0.6B fixture reads 0.92 pooled).
- Bilge-family witness (DenizDius/Bilge-9B-Talimat) votes root=Bilge at rho 0.9999,
  eta 1.0001; its delta overlaps Bilge (s_A 0.9998) and NOT Qwen3-8B (s_B 0.0045).
  If Bilge were a hidden Qwen3 derivative, its finetune would sit on the extended
  Qwen3→Bilge line and orient toward Qwen3; it orients to Bilge only.
- All witnesses tagged below the paper's lineage cutoffs — abstain-not-fabricate,
  the pre-registered independence outcome. Pooled: s_A 0.314 / s_B 0.799 (scale-
  dominated; resolves only against the true-child calibration, see STATUS.md).
- True-child calibration triple (Base→Qwen3-8B instruct, same witnesses,
  witness_calibration.json): the Qwen3 witnesses invert the true pair
  (rho 0.40-1.00, eta 1.0-2.6) because dolci/UniRRM/T-lite all declare
  base_model: Qwen/Qwen3-8B — the *instruct* — i.e. they share the child's
  delta (the paper's tiny_smoke failure mode, reproduced). Against that
  shared-delta band (rho >= 0.40), the Bilge run's rho 0.10-0.19 is an order
  of magnitude out-of-band: Bilge shares no post-training delta with ANY
  Qwen3-family checkpoint. Independence-consistent.

### Tokenizer / embeddings (pre-weight probes)

- Tokenizer: 2/144,000 same-ID string matches; only 1/143,488 merges in the same
  relative order → independently trained BPE, not a trimmed Qwen vocab. Llama-3-style
  front-loaded special tokens, different pre-tokenizer regex/normalizer.
- Embeddings: same-ID row cosines mean 0.0005, max 0.067; best-match over ALL Qwen
  rows 0.0985 (Gaussian null 0.047); row norms 1.83 vs 1.39. A continued-train from
  Qwen3 would leave thousands of high-cosine rows; there are none.
- Byte identity: 0/145 norm tensors SHA-256-identical.

### Behavioral (published, corroborating)

- arXiv:2612.28947: flattened attention |cos| 0.0003 (cross-layer Qwen reference
  0.0004) → "consistent with training from scratch."
- arXiv:2612.28365: κ(Bilge, Qwen3-8B) = 0.33, lowest of all peer pairs despite
  shared architecture; Bilge flips TR-vs-EN ARC/Belebele gaps by 19-20 points.

## Methodological notes

- The withdrawn arXiv:2507.03014 (intrinsic fingerprint) is the cautionary twin of
  this case: it accused Pangu Pro MoE of Qwen descent on depth-profile correlation —
  a statistic that tracks architecture and training regime, not weight lineage. Our
  q/k_norm control reproduced the failure mode (cross-layer null as high as
  same-layer signal; participation ratio 1.0/128); the smoke's 0.515-for-Bilge vs
  0.990-for-anchor split is recorded as the documented false-positive demonstration.
- gate-spectral tau=0.9 was tuned on other families: the FT anchor reads 0.870
  (just under) while its r256/s4 sensitivity panels read 0.947/0.954 — the miss is
  rank-budget-driven. Bilge's 0.188 is far below even the lenient band.
- Every run serialized after the 4-concurrent-load crash (36 GB machine); peak RSS
  3.7 GB with per-tensor streaming, 2-worker pools, scipy svdvals / Gram+eigsh.
- Same-arch independent-pretrain is the one cell no smoke's control population had:
  this pair now anchors that negative for the survey (#26).

## Artifacts

- .scratch/bilge/results/ — tensorlock_anchor.json, gate_spectral.json,
  intrinsic.json, witness.json, STATUS.md (+ logs)
- .scratch/bilge/tokenizer_findings.md — tokenizer + embedding analysis
- .scratch/bilge/arch_sweep.md — architecture sweep + Molmo3 vetting
- .scratch/bilge/qk_norm_controls.py, molmo_qk_check.py, norm_check_par.py —
  Range-read probes (byte identity, calibrated q/k_norm, Molmo3 anchor)
- /tmp/norm_check.json — 145-tensor byte-identity + centered cosines

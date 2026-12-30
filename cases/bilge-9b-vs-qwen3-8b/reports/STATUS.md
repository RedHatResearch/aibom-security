# Bilge-9B vs Qwen3-8B — calibrated ensemble status

One-line results (files in this directory):

| result | file | headline | expected | wall | peak RSS |
|---|---|---|---|---|---|
| tensorlock s_MSA, Bilge vs Qwen3-8B-Base | banked | 0.310, gate=fail, correct_rejection | fail gate | — | — |
| CRS lineage, Bilge vs Qwen3-8B-Base | banked | 0.0049 | ~0 | — | — |
| gate-spectral CKA, Bilge vs Qwen3-8B-Base | gate_spectral.json | 0.188, unrelated | unrelated | 802 s | — |
| gate-spectral CKA, EleutherFT vs Qwen3-8B-Base | gate_spectral.json | 0.870 < tau 0.9, missed (rank-budget) | related | 1294 s | — |
| tensorlock s_MSA + FT direction, EleutherFT vs Base | tensorlock_anchor.json | 0.9807 pass, S=+8.6e-4, verdict correct | s_MSA >= 0.99, correct | 1482 s | 3.7 GB |
| intrinsic r, Bilge vs Base | intrinsic.json | 0.515 (arch-inflated; false-positive demo) | high r (demo) | 3.9 s | 0.67 GB |
| intrinsic r, EleutherFT vs Base | intrinsic.json | 0.990 | high r | (same run) | (same run) |
| witness-overlap, Bilge triple (5 witnesses) | witness.json | Qwen3 witnesses rho 0.10-0.19 vs Talimat rho 0.9999; family-line split, no lineage signal | collapse + Talimat disagrees | 341/367 s | 2.5 GB |
| witness-overlap, true-child calibration | witness_calibration.json | witnesses invert (rho 0.40-1.00, eta 1.0-2.6); shared-delta band established | (calibration) | 774 s | 5.6 GB |

All runs serialized; max peak RSS 5.6 GB (< 20 GB budget). Machine: MacBook M3 Pro, 36 GB.
Optimizations (scoring numerically identical; smokes/ untouched): per-tensor
streaming reads from the local HF cache (never whole-model fp32), 2-worker
multiprocessing pools, scipy svdvals / Gram+eigsh in place of full SVDs,
shared parent features across pairs. All rearrangements verified against
the smoke cores on synthetic fixtures (trace-decomposition cos/rho/eta and
eigsh bases: max deviation 1e-16 / subspace overlap 1.0).

## Critical pair: BILGEM-AI/Bilge-9B-base vs Qwen/Qwen3-8B-Base

- tensorlock s_MSA = 0.310 (< tau 0.6): gate=fail, verdict correct_rejection
  (independent); [banked earlier]
- CRS lineage_score = 0.0049; [banked earlier]
- gate-spectral CKA = 0.188 (< tau 0.9): verdict unrelated; [banked earlier]
- intrinsic-fingerprint overall r = 0.515 (per-role q 0.60, k 0.75, v 0.25,
  o 0.47) vs FT anchor r = 0.990 on the same statistic: the withdrawn-paper
  sigma-curve statistic is architecture-inflated (Bilge's k=0.75 with
  independent weights), recorded as the documented false-positive
  demonstration, not a decider (intrinsic.json, 3.9 s, 0.67 GB)
- witness-overlap, 5 witnesses, 144 attention tensors (108 MLP tensors
  dropped by shape: Bilge intermediate 14336 vs Qwen 12288), gate=degraded:
  per-witness cos s_A/s_B and rho/eta —
  - Qwen/Qwen3-8B: 0.1203/0.9985, rho=0.115, eta=0.055, tag high-rho
  - EleutherAI/qwen3-8b-djinnsdf-dolci: 0.1268/0.9944, rho=0.102, eta=0.112, high-rho
  - SUSTech-NLP/UniRRM-8B: 0.1201/0.9985, rho=0.115, eta=0.055, high-rho
  - t-tech/T-lite-it-2.1: 0.2020/0.9980, rho=0.193, eta=0.065, high-rho
  - DenizDius/Bilge-9B-Talimat: 0.9999/0.0045, rho=0.9999, eta=1.000, high-rho
  pooled cos s_A=0.314 / s_B=0.799 (svd 0.217/0.803), pooled argmin parent
  = Qwen3-8B-Base. READING (see calibration below): this is family-line
  voting, not a lineage call on Bilge. Per-witness, the run is a textbook
  replica of the smoke's own unrelated_cross_family control (README:
  same-family-side witness 0.001/0.998, other-side witness 1.000/0.000,
  "witnesses vote along family lines and cancel; no parent is
  fabricated"): here Qwen3-side witnesses 0.12/0.998, Bilge-side witness
  (Talimat) 0.9999/0.0045 with rho=0.9999, eta=1.000 — the paper's
  tiny_smoke true-family pattern, exactly as predicted under independence.
  The Qwen3 witnesses' rho with the Bilge "delta" is 0.10-0.19, far below
  the shared-delta band on this family (0.40-1.00, witness_calibration.json):
  Bilge shares no post-training delta with any Qwen3-family checkpoint.
  Their s_B≈0.998 is outgroup geometry (witness≈Base makes Delta_BW≈Delta_BA
  for any far-away child, related or not). The pooled argmin follows the
  4:1 pool-family imbalance: one Qwen + one Bilge witness flips it
  (s_A=0.560 vs s_B=0.502 → parent=Bilge). Independence-consistent;
  the orientation votes carry no lineage information for this pair.
  (witness.json, 367 s rerun / 341 s first run — identical numbers,
  peak 2.5 GB)

## FT anchor pair: EleutherAI/qwen3-8b-djinnsdf-dolci vs Qwen/Qwen3-8B-Base

- tensorlock s_MSA = 0.9807 (>= tau 0.6): gate=pass, ft_direction
  S_parent_to_child = +8.6e-4 > 0 (valid parent->child), a_dis = 28.49,
  verdict=correct (tensorlock_anchor.json, 1481.7 s, 3.7 GB)
- gate-spectral CKA = 0.870 (< tau 0.9): verdict unrelated, outcome=missed —
  the FT anchor fails the a-priori tau=0.9 gate; sensitivity panel shows
  r256 CKA=0.947 and s4 CKA=0.954 (related), r64 CKA=0.651, s16 CKA=0.736,
  so the miss is rank-budget-driven (R_DEFAULT=128), flagged
  rank_sensitive=true, low_signal_profile=true (gate_spectral.json,
  1294.0 s, unoptimized in-flight run)
- intrinsic-fingerprint overall r = 0.990 (q 1.000, k 1.000, v 0.972,
  o 0.988): the FT band that Bilge's 0.515 fails to reach (intrinsic.json)

## True-child calibration (witness_calibration.json, 773.8 s, 5.6 GB)

  Pair Qwen3-8B-Base -> Qwen3-8B (documented true child), same Qwen3-family
  witnesses, 252 tensors: dolci 0.972/0.012 rho=0.40 eta=2.56; UniRRM
  0.997/0.008 rho=0.997 eta=1.00; T-lite 0.725/0.157 rho=0.709 eta=1.23;
  pooled 0.898/0.059 -> predicts parent=Qwen3-8B (WRONG, inverted). Two
  findings: (a) all three witnesses declare `base_model: Qwen/Qwen3-8B`
  (the INSTRUCT, verified in each repo's README card) — they are SFTs of
  the child-side endpoint, share its delta, and reproduce the paper's
  tiny_smoke failure mode verbatim: a witness containing the oriented
  child's own post-training inverts the decision (rho/eta≈1 pattern). The
  witness pool must be independent fine-tunes of the ANCHOR, and no such
  pool exists for Qwen3-8B-Base on the Hub; (b) the shared-delta rho band
  on this family is 0.40-1.00 with eta≈1-2.6, against which the Bilge
  run's 0.10-0.19 is clearly out-of-band. Also: every witness in both runs
  is tagged high-rho (rho >= 0.0247) — the paper's rho/eta failure tag is
  architecture-confounded in same-arch settings and does not discriminate
  here.

## Verdict trend

8 probes on the critical pair, all consistent with independent
pretraining: tensorlock rejects (0.310), CRS rejects (0.0049),
gate-spectral rejects (0.188), witness-overlap per-witness rho sits an
order of magnitude below the calibrated true-lineage band with the
Bilge-family witness splitting exactly along family lines, and the
intrinsic fingerprint's 0.515 vs the 0.990 FT band demonstrates the
architecture-inflation failure mode it is kept to document. The only
"misses" are on the FT anchor side (gate-spectral tau=0.9 rank-budget
miss), not on the critical pair.

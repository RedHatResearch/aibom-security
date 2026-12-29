# Pangu Pro MoE 72B vs Qwen2.5-14B: weight-lineage verdict

**Verdict: consistent-with-independence** under the pre-registered probes and anchors of this campaign (frozen decision contract, `.scratch/pangu/preflight.md`, 2026-12-29, committed before any weight byte was read).

- Subject: `IntervitensInc/pangu-pro-moe-model` @ `de0cda650ed01675fbe689f9a525b6a8767981d5` (unofficial rehost; fidelity vs Huawei's official release confirmed; see §2)
- Reference: `Qwen/Qwen2.5-14B` @ `97e1e76335b7017d8f67c08a19d103c0504298c9`
- Anchor (true-child): `Qwen/Qwen2.5-14B-Instruct` @ `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`
- Core evidence artifact: `store/reports/interim_verdict.json` (outcome at `verdict.outcome`)

This is a static white-box weight analysis. No forward passes, no `trust_remote_code` execution, no behavioral probes. Every threshold is anchor-relative and was measured in-run against the official Qwen2.5-14B → Qwen2.5-14B-Instruct finetune anchor run through the identical pipeline. An inconclusive verdict was an acceptable outcome; it was not needed.

---

## 1. Verdict and its basis

The frozen decision contract requires, for a consistent-with-independence publication, that (a) no anchor or inversion failure masked a positive signal, and (b) the accusation's strongest form be restated and answered. The verdict rests on the pre-registered gates (primary: attention identity + permutation alignment; secondary: witness orientation) and the anchor calibration only.

### 1.1 Anchor and instrument validity (no masked positive signal)

The pipeline demonstrably detects derivation when it exists. Every instrument reads cleanly on the official finetune anchor (`store/reports/interim_verdict.json` → `verdict.basis[0]`; per-instrument paths in §3):

| Instrument | True-child anchor value | Subject value |
|---|---|---|
| TensorLock s_MSA | 0.9998 (`tensorlock_ft_anchor.json` → `pairs[0].s_msa.score`) | 0.7428 |
| Element-aligned QPS | 0.8494 (`interim_verdict.json` → `gates.tensorlock_s_msa.anchor_qps_element_aligned`) | 0.0067 |
| Alignment rho (median, per role) | 0.9999 (q/k/v/o; `align.json` → `convergence.anchor_rho_after_median`) | 0.13–0.26 |
| σ-curve (demonstration-only, never enters the verdict) | 0.99999998 (`sigma_curve_ft_anchor.json` → `overall`) | 0.9271 |
| TensorLock Eq.7 parent→child direction | valid (`interim_verdict.json` → `gates.tensorlock_s_msa.anchor_eq7_direction_valid`) | **invalid** |
| Witness orientation instrument | no inversion on true-child triple (`witness_calibration_pangu.json` → `instrument_check`) | n/a (instrument check passes) |
| Self-pair check | s_MSA = 1.0 exactly (`tensorlock_selfcheck.json` → `pairs[0].s_msa.score`) | n/a |

The anchor passed every instrument; the subject failed every correspondence-sensitive one. No anchor failure masked a positive signal. The witness instrument additionally did not invert on the true-child calibration triple (`witness_calibration_pangu.json` → `instrument_check.status: "ok"`, `inverted: false`), so the subject orientation reading is valid.

### 1.2 Gate outcomes (primary)

Attention identity (bias/LN/embeddings): zero byte-identity in every comparable class: 144/144 name-matched attention-bias pairs different (`bias.json` → `summary`), 97/97 norm pairs different (`lni.json` → `norm` block; 48 Pangu-only `o_proj.bias` tensors are structurally inapplicable, not negative, per pre-flight §5), 33,308 token-string-aligned embedding pairs with max cosine 0.059 and mean 4.3e-5, none above 0.5 (`lni.json` → `embeddings.aligned_subset.cosine_summary`). Note: zero bias matches alone does not reject derivation (per-channel bias cosines collapse under continued training: Pangu q-bias std 0.004 vs Qwen 0.74); it is the anchors and the correspondence-sensitive probes that carry the weight.

Permutation alignment (H1p, the hidden-permutation allegation): alignment does **not** converge. The pre-registered test is held-out transfer: a consensus permutation fitted on layers 0–23 must transfer to layers 24–47, because a real hidden-channel/head permutation is layer-independent. It does not: median transfer rho 0.13–0.26 across roles, at or below the null band maxima 0.25–0.32 (`align.json` → `convergence`); v/o permutation consistency 0.044–0.053 (chance level; `align.json` → `convergence.perm_consistency`). Per-layer refits can overfit the free permutation+rotation degrees of freedom, so refit-only lifts above the null do not establish convergence (GOAL §10.6, pre-registered). **H1p is rejected.** Because alignment fails to converge, element-aligned statistics are reclassified per GOAL §10.6, and they read zero: rho_before ≈ 0.000 on every layer/role (`align_subject.json` → `per_layer`), QPS 0.0067 vs anchor 0.8494 (127×), Eq.6 distance 87.5 vs anchor 1.06 (82×).

TensorLock s_MSA (reclassified diagnostic-strength): the subject number 0.7428 passes the pre-registered anchor-relative gate (τ = anchor − margin = 0.9998 − 0.33 = 0.6698; `threshold_subject.json` → `pairs[0]`) but is **not CI-robust**: the bootstrap 95% CI lower bound is 0.635 < τ (B=1000, seed 20251229), and per-role q = 0.598 is below τ (`interim_verdict.json` → `gates.tensorlock_s_msa`). s_MSA is a layer-statistic shape correlation (per-layer std/skew/kurtosis Spearman), the same statistical family as the quarantined σ-curve, with the same documented architecture-inflation mode. The anchor shows the instrument reads 0.9998 on true derivation; the 0.74 band is the same-architecture unrelated regime, consistent with the Bilge independent-pair band (0.31 at 8B cross-width, `.scratch/bilge/results/tensorlock_anchor.json`, cited in `threshold_subject.json` → `registration.margin_derivation`). Every correspondence-sensitive companion statistic collapses (QPS, Eq.6, Eq.7 direction; see §1.1). Independent same-geometry pairs span at least 0.24–0.74 on s_MSA (Scout 0.2369, Pangu 0.7428; anchor 0.9998): the statistic does not discriminate at this geometry, and the verdict rests on the correspondence-sensitive probes (QPS, Eq.6/Eq.7 direction, permutation transfer, witness delta-overlap), on which Scout and the subject agree and both read independent (`negative_control_llama4_expectation_check.json`; `tensorlock_negative_control_scout.json` → `pairs[0]`).

Witness orientation (secondary): the subject reads the outlier signature, stable under every leave-one-out pool. Pooled SVD subspace overlap (the ordering-invariant variant; see note on the cos variant in `interim_verdict.json` → `orientation.note_on_cos_variant`): base→subject delta vs base→witness deltas s_A = 0.0267 [95% CI 0.021–0.035], roughly 10× below the true child's 0.257, while from the subject endpoint the base and every witness saturate the same subspace (s_B = 0.9774 [CI 0.935–1.000] vs the true child's 0.350). Pangu sits far outside the Qwen-family cluster rather than between the base and its finetunes (`witness_orientation_pangu.json` → `pooled`, `bootstrap_ci`). All four frozen witnesses (deepcogito/cogito-v1-preview-qwen-14B, nvidia/OpenMath-Nemotron-14B-Kaggle, legmlai/legml-v0.1 fp32→bf16, arcee-ai/Virtuoso-Small-v2; pool frozen in `.scratch/pangu/witness_vetting.md`) scored; leave-one-out pools (n=3) reproduce s_A 0.022–0.029, s_B 0.970–0.999.

Adapter gate completion (deferred weight-backed upcycle KAT, run this session): PASS, 4/4 (`store/reports/kat_weight_backed.json` → `verdict: "PASS"`), against the real `pb-smoke-qwen3-upcycle` fixture blobs (`AlexWortega/moe-600m-qwen3-upcycle` @ `46d01a41` step_304999 vs `Qwen/Qwen3-0.6B-Base` @ `da87bfb`): layout/name-map (27/27 routed, 27/27 shared, 1/1 dense), donor==child GQA shape gate with wrong-shape rejection, drifted-positive neuron-triplet contract (same-layer routed best-cos median 0.4707 across layers 1/7/14/21/27 vs shifted-layer negative 0.1495, pre-set margin 0.15; the fixture is a partition upcycle followed by ~10B tokens of continued pretraining, so exact-copy matching is proven by the synthetic KAT5 and the weight-backed check is the drift-aware contract).

### 1.3 The accusation's strongest form, restated and answered

The strongest form of the public allegation (withdrawn arXiv:2507.03014v1, plus community follow-ups) rests on three legs:

1. The σ-curve 0.927 figure. We reproduced it exactly: 0.9271 overall on the subject pair (`sigma_curve.json` → `overall`; per-role q 0.867, k 0.929, v 0.938, o 0.974). We also reproduced the instrument's behavior on ground truth: it reads 0.99999998 on the true finetune anchor (`sigma_curve_ft_anchor.json` → `overall`) and 0.515 on a proven-independent same-architecture pair in the Bilge run, with an 0.85–0.95 saturation band for unrelated pairs. The figure measures shared architecture geometry, not lineage. It is quarantined as demonstration-only by pre-registration (`preflight.md` → thresholds; `interim_verdict.json` → `sigma_curve_quarantine`) and never entered this verdict.
2. Matching dimensions (48 layers, hidden 5120, 40 Q / 8 KV heads, confirmed identical on both sides; `meta.json` → `architecture_comparison`). Dimension matching is a prerequisite for any comparison, not evidence of copying. The s_MSA 0.743 layer-statistic similarity is precisely that shared geometry; every correspondence-sensitive statistic reads zero (§1.1–1.2).
3. Conceded transformers code reuse (Huawei conceded reusing `transformers`-family code in the model implementation; Huawei also denied weight derivation on 2025-07-05, cited in GOAL §1/H0). Code reuse is **not** weight evidence; stated explicitly here so no reader conflates the two. The rehost's `modeling_pangu_moe.py`/`configuration_pangu_moe.py` are byte-identical to Huawei's official release (fidelity, §2); whatever code lineage they carry says nothing about the weights, which is what this campaign measured.

**Why the weight evidence does not support derivation:** every identity- and correspondence-sensitive probe (byte-identity in bias/norm/embeddings, element-aligned QPS and trace correlation, permutation transfer, witness delta-overlap, Eq.6/Eq.7 direction) reads zero or invalid, and the only high readings (σ-curve 0.927, s_MSA 0.743) come from the two statistics with the documented architecture-inflation mode, both of which the anchor calibrates at 0.9998+ on true derivation.

### 1.4 Pre-registration deviations found and reported (not silently fixed)

Two deviations were found and are reported per the hard rules; neither was fixed silently:

- Alignment code version drift between calibration and subject runs. `align_anchor.json` and `align_null.json` record `code_sha256 = a164bfd2…` (runs at 04:20 and 05:08 UTC), while the final `align_subject.json` records `code_sha256 = 13e7127b…` (06:53 UTC; `align.py` mtime 05:30 UTC, between the null and subject runs). The subject was therefore scored under a later code version than its calibration anchors. Mitigations: (a) the change sits between the null-calibration and subject runs, so anchor and null themselves share one version; (b) the subject reruns (06:53 result) reproduce the verdict counts of the 05:29 run within 1 task (77/115 vs 76/116 weakly/not-converged; `align_ledger.jsonl`), and the convergence numbers used by the verdict (transfer rho medians, null band maxima, perm consistencies) are the pre-registered statistics computed identically; (c) the alignment outcome is a rejection of H1p at/below the null band, a wide-margin call, not a threshold-edge call, so the drift does not plausibly flip it. The verdict stands on this basis, but the drift is recorded here as a pre-registration deviation.

- Scout negative-control prose expectation, disclosed rather than reinterpreted. The pre-registered s_MSA expectation was written as an architecture-inflation band "near the Pangu reading (~0.74)" (`negative_control_llama4.json` → `pre_registration.expectations.s_msa`). The observed 0.2369 is on the independent side of the Pangu/FT-anchor midpoint and fails the τ gate in the expected direction, but it does not meet the strict "near ~0.74" wording. The checker's mechanical midpoint rule passed (`negative_control_llama4_expectation_check.json` → `checks.s_msa_architecture_inflation_band.pass: true`); `all_expectations_hold: true` is that checker's result, not a reinterpretation of the prose. The reading is disclosed here as a qualification: at this geometry the independent band is wider than the prose anticipated, which is exactly why the span statement in §1.2 replaces the point expectation. No threshold or expectation was edited after the reading.

No further deviation was found: thresholds (margin 0.33, bootstrap B=1000 seed 20251229, train/eval layer split 0–23/24–47) match the frozen registration in `preflight.md` and `threshold_subject.json`; the witness pool matches the frozen vetting record; the σ-curve stayed quarantined.

---

## 2. Scope limits (GOAL §1, printed verbatim in substance)

- **Unofficial rehost, but fidelity CONFIRMED.** The subject is an unofficial rehost, which normally scopes conclusions to the mirror revision. Here fidelity against Huawei's official release (`MindSpore-Lab/Pangu-Pro-MoE` on modelers.cn, official last commit `c3f6b8f7…`) was verified: 30/30 LFS objects by sha256 etag identity, 10/10 small files (config, code, tokenizer, index) by sha256, 4/4 sampled shard range-digests (2 MiB head+tail on shards 1 and 29, both sides; `fidelity.json` → `verdict`, `fidelity_small_files.json`). The only mismatches are the rehost's own README and regenerated `.gitattributes`: metadata, not model content (`fidelity.json` → `verdict.expected_mismatches`). The 29 subject shards were stored as per-window verified sparse ranged copies (33.0 GB transferred of 144.0 GB declared; every window sha256-verified; per-window journal in each `*.windows.json`). This **upgrades rather than scopes** the conclusion: the weights analyzed are byte-identical (to the extent verified) to Huawei's official release, so the verdict speaks to Pangu Pro MoE itself, not merely to the mirror. Full-file digests of all 29 shards were not computed (sparse copies); the claim is therefore 30/30 LFS-object + 10/10 small-file + 4/4 range-sample identity.
- **The 718B sibling (openPangu-Ultra-MoE, MLA config) is a different case and out of scope.**
- **Distillation from outputs is out of scope; this test reads weights only.**
- **No legal fault or vendor culpability claims.** This report does not use "stolen" or "plagiarized"; the vocabulary throughout is "consistent (or inconsistent) with derivation under <named probes plus anchors>". Huawei's denial (2025-07-05) and the conceded transformers code reuse are both acknowledged; code reuse is not weight evidence.
- **A same-geometry independent negative exists and was run** (GOAL §6; replaces the earlier "no same-architecture 72B independent negative" caveat). `meta-llama/Llama-4-Scout-17B-16E` @ `14d516bdff6ac06cec40678529222f193386189c` is an independently trained from-scratch Meta MoE with the exact attention geometry (48/5120/40/8, head_dim 128). It was pre-registered before any Scout weight byte, shard header, index, or config was read (`negative_control_llama4.json` → `pre_registration`), and only non-reproducing statistics were computed, with no weight redistribution. The fetch was attention-only ranged q/k/v/o plus RMS norms (5.63 GiB across 49 shards, vision tower excluded), yielding 289/289 features. Llama 4 has no attention-bias tensors, so the bias probes are structurally inapplicable to it; its Llama-style norms were fetched for completeness, but the Qwen-lineage LNI probe is structurally inapplicable too. License: Llama 4 Community License (EU restrictions; weights licensed, not open). Every applicable instrument reads independent (§3), and all pre-registered expectations held (`negative_control_llama4_expectation_check.json` → `all_expectations_hold: true`), with one prose qualification disclosed in §1.4. The earlier hunt covered 114 candidates, and the follow-up bounded top-1500 config sweep is documented in `negative_control_hunt.json` → `bounded_sweep`; Scout was found by the case owner's challenge, and because it is gated (`gated=manual`) and tagged image-text-to-text it sits outside the sweep population by design. The sweep's only 3 exact-geometry hits are all stealth Qwen2.5-14B derivatives: `unsloth/Qwen2.5-14B-Instruct`, `lmstudio-community/Qwen2.5-Coder-14B-Instruct-MLX-4bit`, and `lmstudio-community/Qwen2.5-Coder-14B-Instruct-MLX-8bit`. The bounded sweep therefore found no additional independent same-geometry negative; it is bounded, not exhaustive. Evidence class: calibration-anchor (negative control).
- **No Pangu-side witness discoverable.** A Hub-wide hunt (`witness_vetting.md` §Supplementary) plus a two-agent sweep of the Chinese ecosystem and the long tail (`store/reports/pangu_witness_hunt_china.json`, `store/reports/pangu_witness_hunt_longtail.json`; ModelScope, Modelers.cn, OpenI, GitCode/Gitee, Ascend zoos, Ollama, the GGUF/quantization trail where llama.cpp registers only the Embedded line, GitHub/Gitee code search for the PanguProMoEForCausalLM fingerprint, Zhihu/CSDN/WeChat/Bilibili discourse) found zero finetunes, LoRAs, merges, or continuation checkpoints: the only artifacts are rehosts of the base weights (two on ModelScope) plus one W4 quantized conversion, excluded as a witness by the pre-registered SOP because a quantization carries no new lineage information. openPangu-R-72B-2512 is a from-scratch Ascend retrain (sibling, not descendant). Orientation rests on the Qwen-side pool plus a non-Qwen orientation null-check. OpenI direct, OpenXLab, and WiseModel were unreachable from this host; web indexes show no Pro-MoE derivatives there. The frozen contract constrains only derivation-consistent publications with this gap; it does not affect an independence-consistent reading.

---

## 3. Calibration table (every subject number next to its anchor; CIs as recorded)

Bootstrap: B = 1000, seed 20251229, 95% level, pre-registered. JSON paths are relative to `store/reports/`.

| Statistic | Subject | Anchor (base→Instruct) | Null band | Subject 95% CI | Path (subject / anchor) |
|---|---|---|---|---|---|
| TensorLock s_MSA (4-role mean) | 0.7428 | 0.9998 | — | [0.6346, 0.8678] | `interim_verdict.json→gates.tensorlock_s_msa.subject_s_msa` / `…anchor_s_msa`; CI `…ci_95` |
| s_MSA per role q / k / v / o | 0.598 / 0.708 / 0.744 / 0.921 | 0.9999 / 0.9999 / 0.9996 / 0.9999 | — | — | same, `subject_per_role` / `anchor_per_role` |
| s_MSA gate τ (anchor − margin 0.33) | 0.6698 | — | — | — | `threshold_subject.json→pairs[0].tau` |
| Element-aligned QPS | 0.0067 | 0.8494 | — | subj [0.0058, 0.0080] (n=48); anchor [0.8446, 0.8548] (n=48) | `interim_verdict.json→gates.tensorlock_s_msa.subject_qps*` / `anchor_qps*` |
| Eq.6 a_dis | 87.51 | 1.064 | — | — | `…subject_eq6_a_dis` / `anchor_eq6_a_dis` |
| Eq.7 S(a→b) / direction | −0.048 / **invalid** | +2.46e-05 / valid | — | — | `…subject_eq7_S_a_to_b`, `*_direction_valid` / `anchor_*` |
| Align transfer rho median (q/k/v/o) | 0.230 / 0.257 / 0.131 / 0.129 | anchor rho median 0.9999 (all roles) | null rho-after max 0.267 / 0.325 / 0.294 / 0.254 | — | `align.json→convergence.*` |
| Align per-layer verdicts (192 tasks) | weakly 77, not 115 (0 converged; `align_subject.json` final run) | anchor: converged_identity-level (rho_before ≈ rho_after ≈ 0.9999) | null: all at/below null bar | — | `align_subject.json→summary.verdict_counts`; anchor/null `align_anchor.json`/`align_null.json` |
| Perm consistency v / o (π) | 0.053 / 0.044 (chance) | — | — | — | `align.json→convergence.perm_consistency` |
| Bias byte-identity | 0/144 exact, 0/144 near | (anchors are not byte-identical to base; the identity anchor is the self-pair — s_MSA 1.0, `tensorlock_selfcheck.json`) | — | — | `bias.json→summary`; `interim_verdict.json→probes.bias_byte_identity` |
| Norm byte-identity | 0/97 exact | — | — | — | `lni.json` (norm block); `interim_verdict.json→probes.lni_norm_byte_identity` |
| Embedding token-string-aligned cosine | n=33,308; median 9.4e-5; max 0.059; 0 pairs > 0.5 | — | — | — | `lni.json→embeddings.aligned_subset.cosine_summary` |
| Witness orientation pooled s_A (SVD) | 0.0267 | true-child triple 0.257 | — | subj [0.0206, 0.0350] (n=4); calib [0.0841, 0.5249] (n=4) | `witness_orientation_pangu.json→bootstrap_ci.pooled_svd_A`; `witness_calibration_pangu.json→bootstrap_ci.pooled_svd_A` |
| Witness orientation pooled s_B (SVD) | 0.9774 | true-child triple 0.350 | — | subj [0.9345, 0.9998]; calib [0.0893, 0.6098] | same, `pooled_svd_B` |
| σ-curve (demonstration-only; **never enters the verdict**) | 0.9271 | 0.99999998 | Bilge independent band 0.515 (8B) | subj [0.8849, 0.9628] (n=4) | `sigma_curve.json→overall` / `sigma_curve_ft_anchor.json→overall` |
| Negative control (calibration-anchor): TensorLock s_MSA (Qwen base vs Scout base) | 0.2369 | 0.9998 | Pangu independent 0.7428 | control [0.0845, 0.3886] (n=4 roles); gate fail at τ = 0.6698 (expected for an independent control) | `tensorlock_negative_control_scout.json→pairs[0].s_msa`, `confidence_intervals`; `threshold_negative_control_scout.json→pairs[0]` |
| Negative control (calibration-anchor): s_MSA per role q / k / v / o | −0.010 / 0.181 / 0.408 / 0.369 | 0.9999 / 0.9999 / 0.9996 / 0.9999 | Pangu per-role 0.598 / 0.708 / 0.744 / 0.921 | — | same, `s_msa.per_role` |
| Negative control (calibration-anchor): element-aligned QPS | 0.0054 | 0.8494 | Pangu 0.0067 | control [0.0049, 0.0058] (n=48) | `tensorlock_negative_control_scout.json→pairs[0].qps` |
| Negative control (calibration-anchor): Eq.6 a_dis | 93.94 | 1.064 | Pangu 87.51 | — | same, `ft_distance.a_dis` |
| Negative control (calibration-anchor): Eq.7 S(a→b) / direction | −0.0640 / **invalid** | +2.46e-05 / valid | Pangu −0.048 / invalid | — | same, `ft_direction` |
| Negative control (calibration-anchor): witness orientation pooled s_A / s_B (SVD) | 0.0233 / 0.9809 | true-child 0.257 / 0.350 | Pangu 0.0267 / 0.9774 | s_A [0.0182, 0.0304]; s_B [0.9446, 0.9998] (n=4) | `witness_orientation_negative_control_scout.json→pooled`, `bootstrap_ci` |

Multiplicity policy (pre-registered, `preflight.md` → thresholds): gates are the tensorlock s_MSA (attention identity, element-aligned) plus the alignment branch (primary); orientation (secondary); bias/lni byte-identity and expert analysis are corroboration/diagnostic. Correlated probes are not independent votes: the two high readings (σ-curve, s_MSA) are the same layer-statistic family and are reported as one architecture-inflation class, not two votes. The σ-curve never enters the verdict. Per-layer and per-role curves, not just scalars, are in the referenced artifacts (`tensorlock_subject.json`, `align_subject.json`, `sigma_curve.json` → `curves`).

Evidence classes (GOAL §9): **gate**: alignment branch (H1p) + attention identity probes; **calibration-anchor**: Qwen2.5-14B→Instruct through the identical pipeline, plus cross-layer/random same-shape nulls, plus the Llama-4-Scout same-geometry independent negative control (pre-registered; all applicable expectations held); **corroboration-context**: witness orientation (secondary), bias/lni/embedding identity, Bilge independent-negative band, fidelity; **demonstration-only**: the σ-curve reproduction (quarantined). The Wave-5 expert pilot (below) is exploratory and never a gate.

---

## 4. Wave-5 expert-lineage pilot (exploratory, never a gate)

The pilot finished after the verdict's analysis gates were scored and never depended on it; it is folded in here as corroboration-context/exploratory only (GOAL §8: never a gate). The pilot (`store/reports/expert_pilot.json`, sha256 `61e2faee232da1f49178391f344ed5bd865ba95670db91cdbc7d1297e3351e3a`, sidecar verified; round-2 report generated 08:54:58 UTC, round-3 full-coverage update 18:33:11 UTC) is powered across 7 blinded synthetic Pangu-shaped arms with the exact real geometry (13,824 dense parent neurons vs 64×[1344,5120] routed + [5376,5120] shared = 91,392 child slots, 86,016 routed-only; `name_map.py`'s "86,016 slots" comment counts routed only, per the pilot's name_map correction note; tags shuffled before scoring, labels joined only after blind scores were written). Round-1 preliminary results are preserved for the record in `expert_pilot.json` → `pilot.round1`; the round-2 6-layer real record is preserved unchanged in `expert_pilot.json` → `real`, with the round-3 full-coverage (48/48) record alongside it in `expert_pilot.json` → `real_full_coverage`.

The 7 blinded arms (`expert_pilot.json` → `pilot.arms`):

| Arm (round 2, tag) | gate_cos_median | gate_cos_ge_0.999 | triplet_all_ge_0.999 |
|---|---|---|---|
| split_energy (F0) | 1.0000 | 13,824 | 13,824 |
| split_repeat (F1) | 1.0000 | 13,824 | 13,824 |
| exact_copy (F2) | 1.0000 | 13,824 | 13,824 |
| sparse_reuse (F3, 10% planted) | 0.0445 | 1,382 | 1,382 |
| independent (F4) | 0.0438 | 0 | 0 |
| drifted_30 (F5) | 0.9578 | 0 | 0 |
| drifted_10 (F6) | 0.9950 | 0 | 0 |

Power and specificity (`expert_pilot.json` → `pilot.power`, `pilot.specificity`): exact/split copies match 13,824/13,824 neurons at cos ≥ 0.9999 with full triplet consistency; the 10%-planted sparse arm detects exactly the planted 1,382; the independent negative reads 0/13,824 above 0.999 with best-cos median 0.0438 and max 0.0781 over 1.26e9 comparisons (matching the Gaussian extreme-value expectation); drifted_30 is still clearly detectable at median cos 0.9578, orders of magnitude above the null.

Read as corroboration-context/exploratory only, never a gate: **the real expert comparison ran at full coverage (48/48 layers) and reads zero upcycling-style signal** (`expert_pilot.json` → `real_full_coverage`, round 3; the 42 layers missing from the round-2 ranged store were fetched as per-window-sha256-verified windows — plan `wave5/plan_subject_experts_rest.json`, 110,981,283,840 bytes, merge report `store/reports/experts_rest_fetch.json` — before the run; the six round-2 layers reproduce their round-2 numbers bit-for-bit under the identical method and per-layer seeding): not one of 663,552 parent-neuron comparisons (48 layers × 13,824) reaches even 0.999 cosine against any of the 91,392 child slots; 0 triplet matches and 0 child slots hit at every one of the 48 layers; per-layer best-match distributions sit in the independent-null band (gate-cos medians 0.033–0.049 vs null median 0.0438; per-layer maxima 0.071–0.090 against the Gaussian extreme-value expectation sqrt(2·ln(1.26e9)/5120) ≈ 0.0905 per layer and 0.0985 for the grand max over all 48 layers, i.e. 6.1e10 comparisons — the observed grand max 0.0897 is inside the expectation), leaving a margin of 0.87 from the real grand max to the weakest detectable positive (drifted_30 median 0.958); even a 30%-drifted copy of every Qwen neuron would have been detected. The round-2 6-layer record (`expert_pilot.json` → `real`) is preserved unchanged for the record (82,944 comparisons, best 0.083). Scope caveats as recorded: element-aligned scope (a permutation-hidden copy is not detected, consistent with the H1p rejection scope boundary declared in §1.2); cosine cannot see amplitude scaling and cannot distinguish orthogonal splits from strong drift. **This section is exploratory corroboration-context only; nothing in it gates or alters the verdict.**

---

## 5. Artifact inventory (content-addressed)

All paths under `.scratch/pangu/`. Sizes as stored on the analysis machine; sha256 recorded where a sidecar exists (`<file>.sha256`, all verified matching) or as computed this session.

### 5.1 Reports (`store/reports/`, 32 MB total)

| File | Size (bytes) | sha256 | Class |
|---|---|---|---|
| interim_verdict.json | 25,942 | b7242080faca1e0ae372a4e6255e147f2897aa2296435f71fe2b3c82c7f695b4 | verdict assembly (core) |
| align.json | 4,235 | ad72c214de23d9f8b1ca0443b4bb7ce12ad575934eb866f636be7cbc5e568914 | gate index |
| align_anchor.json | 389,269 | 9f1b4ab8004840d00c9d77ae2dd7b33f8f210c347780227bacff4ab547bf8387 | calibration-anchor |
| align_anchor_perms.json | 12,246,668 | abe5d9a50217e6727f60088ee37403551228b9e62a63628b32dd34c9eb59de10 | calibration-anchor (permutations) |
| align_null.json | 385,045 | dfd3f22caab1293e098c66808d7b320e401dc591b3ae59d68914d3f53874cea9 | calibration null |
| align_null_perms.json | 8,213,530 | ad44f65212f903c035bd94dde668ae93bc80488420a46f4fa904ff493428e2fa | calibration null (permutations) |
| align_selftest.json | 7,090 | bb5c8f93f5558115445f3b263f076dcdf7af4c542c987d12769071f696ee14b3 | instrument self-test (PASS) |
| align_subject.json | 409,835 | aa237c1567edee4328520f105f2cbec397fe4932e0e9477fba44500d6198d0b5 | gate (subject) |
| align_subject_perms.json | 8,570,652 | cd4f3c801a18ef62b3d88689daf40e5ec677f247418b3f9f94b6e88ba491ba6b | gate (subject permutations) |
| bench.json | 11,558 | 023e8eb0733f31a49f238e482a9e2a4f6ae616b457bc98b29b937da755c1261a | corroboration (fetch planning) |
| bias.json | 367,060 | ceec8ec2cdd51cdd525ac9c53c9c1f03e7defc503147e0fb2a0d41320f8c7eab | gate (identity) |
| comparability.json | 11,225 | 8ab85ebf2a60d3751d4e2e68e2e480230e87f485a0641a767b238c95309ca898 | adapter contract |
| fidelity.json | 21,015 | e770d8672a708a0cdd34f982aa9a5c14cb6029e99c8fb6d9541286ecaa0d5d5b | corroboration (fidelity) |
| fidelity_small_files.json | 4,185 | b0a6edb42c58301fac7eb48a614c15a59768905c9a6ae0e360f795ab29499e68 | corroboration (fidelity) |
| kat_weight_backed.json | new this session | 3a3790d1d48d139a20c9409e92e89833719e3a523c351e958a9ebc1b44f87891 | gate (adapter completion, PASS) |
| lni.json | 1,922,960 | 108138ad1f966a86c017fa7a0eac13ff20750a7f6f60b3096be95043ecbd2dc2 | gate (identity) |
| membench.json | 3,199 | a4ce6c34129b73648e7e7f85988041e18e97f43c8bc23ee0dffebbe40803426d | calibration (memory discipline) |
| meta.json | 7,261 | 4af5511081fbc80d8f02cbbb1774d88d2bceef518d739ddc18d82600b1d5db11 | corroboration (pins) |
| sigma_curve.json | 12,558 | a884de3dc95e25eec1ce16895f9f8710db8e79dc00304b2980bbf4306d690b40 | **demonstration-only** |
| sigma_curve_ft_anchor.json | 12,505 | 1632482860efe880bf6ce4df2624fbd391063fdfee0b4d039e3544bf273a0419 | **demonstration-only** (anchor) |
| sweep.json | 460,128 | 37fe99303d5c138f1b7d266a02e77f6b22b88322b62f7b8dc006d6c12ad2cc42 | corroboration (census + cross-check) |
| tensorlock_ft_anchor.json | 64,051 | 84df46b18ad556c4a44912eaea4f6a8ea52849db8794a6e4e6a7eaa384b98945 | calibration-anchor |
| tensorlock_selfcheck.json | 58,091 | 5e1c75b50d309334543abdc2a0006e2be89ba8fabcd93a607238dc6a5bfd66de | instrument self-check (s_MSA = 1.0) |
| tensorlock_subject.json | 63,967 | c8dd47bac2ccf84063ca624c1868815061f73f4c0e17734df9b3d796abdb0a8a | gate (diagnostic-strength) |
| threshold_subject.json | 1,296 | 90f2b1fa3fdffb62abd84e9b5e55dc95952035a2670ff5b91c5b0f1e107e8796 | registration + gate record |
| wave34_fixture_verification.json | 1,839 | 5c5dce465134d648d0868a09ce7bbda5b27e8c34f7861993a4660556f1edca17 | numerics verification (1e-16 protocol) |
| negative_control_llama4.json | 3,747 | a63f2788f4afdf8ac77f0375106b3ea01e720e7801eb86b988b5b484ac89fb5c | negative-control pre-registration + timing audit |
| negative_control_llama4_expectation_check.json | 2,721 | 74d5eba8500e12fcdcc522b6d1c17178a782c2823cfd0e0750c1f76760b35f9d | negative-control expectation check (all hold) |
| tensorlock_negative_control_scout.json | 64,322 | f2425b887378e1c2c505b38129708653860b3243952b0772a896d05572fb136c | calibration-anchor (negative control) |
| threshold_negative_control_scout.json | 1,338 | b4450a5d58f29a1d4b7070f874ec8f2209fb4cd860cebd37a83ca73d7b12b3f3 | calibration-anchor (negative-control gate τ) |
| experts_rest_fetch.json | 3,522 | bf367d6e58839a7fec159184720677d8086bb0763065570dd2efa7749b865c55 | Wave-5 full-coverage fetch/merge verification |
| expert_pilot.json | 75,480 | 61e2faee232da1f49178391f344ed5bd865ba95670db91cdbc7d1297e3351e3a | exploratory/corroboration-context (48/48 real coverage) |
| witness_calibration_pangu.json | 8,974 | 6a02aea48a67591f5ad51cb73b4fbf8c259693dc2de4588d98ae13d874a10921 | calibration-anchor (orientation) |
| witness_orientation_pangu.json | 7,847 | 21f8f7d821d59c3494d17d14a9c1a859fe68037896cbe496161120129db2913a | secondary gate |

Plus `expert_pilot.json` (Wave-5, 75,480 bytes, sha256 `61e2faee232da1f49178391f344ed5bd865ba95670db91cdbc7d1297e3351e3a`, sidecar verified; complete, see §4) and the pilot's `pilot_scores_blind.json` + `pilot_key.json` (round-1), `real_scores.json` (round-2 real 6-layer comparison) and `real_scores_full.json` (round-3 real 48-layer comparison) in `wave5/expert_pilot/`, plus the round-3 fetch plan `wave5/plan_subject_experts_rest.json` and merge report `store/reports/experts_rest_fetch.json` (+ `.sha256` sidecar).

### 5.2 Feature store (`store/features/`, 18 GB; 3,093 per-tensor JSONs)

Content-addressed per checkpoint (`<tensor-name>__<feature-sha256>.json`), extracted by `wave1/extract/extract_features.py` (ledger: `store/ledger/extract_ledger.jsonl`, 9 runs, all complete): subject 483 tensors; each Qwen-side checkpoint 435 tensors (6 checkpoints: base, Instruct, 4 witnesses). Roles: q/k/v/o weights+biases, norms, embed/lm_head.

### 5.3 Blob store (`store/blobs/`, 227 GiB on disk, 354,430,844,477 bytes apparent)

| Repo @ revision | Files | On-disk | Notes |
|---|---|---|---|
| IntervitensInc/pangu-pro-moe-model @ de0cda65 | 96 | 30.7 GiB | 29 shards as per-window sha256-verified sparse ranged copies (33.0 GB downloaded of 144.0 GB declared) + headers/window journals |
| Qwen/Qwen2.5-14B @ 97e1e763 | 15 | 28 GiB | full 8 shards + tokenizer files |
| Qwen/Qwen2.5-14B-Instruct @ cf98f3b3 | 15 | 28 GiB | full 8 shards |
| deepcogito/cogito-v1-preview-qwen-14B @ b5a6c9ab | 14 | 28 GiB | 6 shards |
| nvidia/OpenMath-Nemotron-14B-Kaggle @ 735d7fa | 15 | 28 GiB | 6 shards |
| arcee-ai/Virtuoso-Small-v2 @ b1e0c424 | 15 | 28 GiB | 6 shards |
| legmlai/legml-v0.1 @ 8ede36da | 21 | 56 GiB | 12 shards, fp32 |
| AlexWortega/moe-600m-qwen3-upcycle @ 46d01a41 | 5 | 2.3 GiB | fixture, fp32 step_304999 |
| Qwen/Qwen3-0.6B-Base @ da87bfb | 7 | 1.2 GiB | fixture donor |

Fetch ledger (`store/ledger/fetch_ledger.jsonl`): 243 entries, 145 transfers, 241.5 GB transferred, all sha256 verifications true. Fetch backend decision (documented pre-run): `HF_HUB_DISABLE_XET=1` everywhere (hf_xet upstream stall, xet-core #1018). Extract ledger: 9 entries, all `complete`. Manifests (`store/manifests/`): 7 pinned-revision manifests.

### 5.4 Codes/scripts by wave (sha256; all in `.scratch/pangu/` unless noted)

- Wave 0 (Stage 0, laptop): `wave0/node_meta.py` f6071876…, `wave0/sweep.py` f66e698b…, `wave0/wave0-4_range_bench.py` ae07a8e2…, `wave0/fidelity/compare_official.py` 17f69742…, `wave0/fidelity/hash_rehost_small.py` 81726172… (plus fetched official-release evidence pages in `wave0/fidelity/`).
- Wave 1 (adapter + fetch + extract): `wave1/adapter/name_map.py` 68153eaf… (+ `name_map.json` 3e40de7d…), `wave1/adapter/build_comparability.py` d5c11bc9…, `wave1/adapter/kat.py` 5fa57fb8… (synthetic KATs, PASS), `wave1/adapter/kat_weight_backed.py` 41038cf6… (this session's deferred weight-backed KAT, PASS), `wave1/adapter/membench.py` b43bfbf8…, `wave1/fetch_tool.py` 02ee164a…, `wave1/build_plan.py` e1a303dd…, `wave1/extract/extract_features.py` 25a9e023…, `wave1/extract/blobs.py` cfddbd07…, `wave1/extract/_fast_lib.py` 217a0cb5….
- Wave 2 (probes + alignment): `wave2/probe_common.py` b92d10f2…, `wave2/bias_probe.py` 97315323…, `wave2/lni_probe.py` f513ccc6…, `wave2/align/align.py` 13e7127b… (final version; see §1.4 for the version-drift record).
- Waves 3–4 (scoring): `wave34/core.py` 960342b2…, `wave34/tensorlock.py` d93f1192…, `wave34/witness.py` 0e71e224…, `wave34/threshold.py` 18f3444f…, `wave34/fp_repro.py` bb6a9657…, `wave34/verify_fixtures.py` 690a5731…, `wave34/assemble_interim_verdict.py` 6e25a15f…, `wave34/witness_pool4.sh` dcd4f0db….
- Wave 5 (exploratory pilot): `wave5/expert_pilot/core.py` b940f4f3…, `wave5/expert_pilot/gen_fixtures.py` ad4e4068…, `wave5/expert_pilot/pilot_run.py` 1963f538… (round-2 update by the pilot node between the round-1 scoring and the final report; hashes are the on-disk final versions that produced `expert_pilot.json`).
- Registration docs: `preflight.md` 0fe797e2… (frozen decision contract), `GOAL.md` d4cd4304…, `witness_vetting.md` 17bb1528…, `dag_parallelism.md` a06d8b66…, `KICKOFF.md` 3953e147….

Numerics verification: every numerics-touching optimization was re-verified on synthetic fixtures at 5120 shape under the FastAnalysis 1e-16 / subspace-overlap-1.0 protocol (`wave34_fixture_verification.json`; port-vs-Bilge deviation 0.0, trace-vs-smoke ≤ 7.4 cos-ULPs, eigsh-vs-eigh overlap 1.0, gesvd/gesdd common-mode offset bounded and disclosed). Memory discipline re-benchmarked at 5120 scale before trusting parallelism (`membench.json`: 4 workers × 0.56 GB peak, safe).

---

## 6. Deletion schedule for the blob store (~227 GiB on disk)

- Who deletes: this campaign, on the approval of the case owner (the operator of the analysis machine), after the conditions below. No other party is authorized to delete anything in the store.
- When: after (1) the verdict is posted to issue #121 and its review period closes with no challenge that requires re-reading weight bytes, and (2) any fixture PR to `provenancebench/pairs.yaml` (per open PR #120; do not assume it merged) is either merged or closed without needing the fixture blobs. Estimated earliest: two weeks after the #121 post.
- What must be preserved (small; keep in the repo or archive): `store/features/` (18 GB; per-tensor feature JSONs, content-addressed), `store/reports/` (32 MB; everything in §5.1), `store/manifests/` (56 KB), `store/ledger/*.jsonl` (fetch/extract/align ledgers), the codes/scripts in §5.4, the registration docs, and the Wave-5 pilot artifacts. What may be deleted: everything under `store/blobs/` (227 GiB), including the subject's sparse ranged shard copies; they are re-fetchable from the pinned revisions, verified by the fetch ledger, and every derived feature and report that depends on them is preserved.
- Cost ledger: all work ran on the analysis machine (laptop-class, 36 GB); the cloud path was not provisioned, so the $150 cloud ceiling was never drawn against.

---

## 7. One-paragraph summary (for the issue thread)

Pangu Pro MoE 72B's attention weights are **consistent with independence from Qwen2.5-14B under the pre-registered probes and anchors** of this campaign: zero byte-identity anywhere (144/144 bias pairs, 97/97 norms, 33,308 embedding pairs max-cos 0.059), the hidden-permutation hypothesis (H1p) rejected on pre-registered held-out transfer (rho 0.13–0.26, at/below the null band; v/o permutation consistency at chance), all element-aligned correspondence statistics at zero (QPS 0.0067 vs anchor 0.8494) with Eq.7 marking base→subject an invalid parent→child direction, and the subject sitting far outside the Qwen-family finetune-delta subspace in witness orientation (s_A 0.027 vs the true child's 0.257). The same-geometry negative control (Llama 4 Scout, an independently trained from-scratch Meta MoE) reproduces the subject's independent signature on every instrument that applies to it, and s_MSA spans 0.24–0.74 among independent same-geometry pairs, so that statistic does not discriminate at this geometry while the correspondence-sensitive probes do. The allegation's headline figure (σ-curve 0.927) reproduces exactly (0.9271) and is quarantined as demonstration-only (the same instrument reads 0.99999998 on a true finetune and saturates at 0.85–0.95 for unrelated same-architecture pairs); it measures architecture geometry, not lineage. Matching dimensions are a comparison prerequisite, not evidence; the conceded transformers code reuse is not weight evidence. The subject rehost was verified faithful to Huawei's official release (30/30 LFS sha256, 10/10 small files, 4/4 shard range-samples), so the verdict attaches to Pangu Pro MoE itself. Caveats: no Pangu-family witness is discoverable, and two pre-registration qualifications (alignment code-version drift between calibration and subject runs; the Scout s_MSA prose expectation, independent-side but not literally "near ~0.74") are recorded in §1.4.

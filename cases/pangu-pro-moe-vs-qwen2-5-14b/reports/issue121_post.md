## TL;DR

Done: Pangu Pro MoE 72B's weights are consistent with independence from Qwen2.5-14B under the pre-registered probes and anchors in this case.
The identity, hidden-permutation, correspondence, and witness probes all read independent, while the official Qwen2.5-14B to Qwen2.5-14B-Instruct anchor reads derivation on the same pipeline.
The accusation's headline 0.927 σ-curve figure reproduces exactly at 0.9271, and the control runs show that it measures shared architecture geometry.
This is the Pangu entry for the field-case synthesis in #83: an unanchored statistic can reproduce perfectly and still carry no lineage information.
Full verdict: `.scratch/pangu/store/reports/final_verdict.md`.

## The pair

| Role | Checkpoint | Revision |
|---|---|---|
| Subject | [IntervitensInc/pangu-pro-moe-model](https://huggingface.co/IntervitensInc/pangu-pro-moe-model) | [`de0cda65`](https://huggingface.co/IntervitensInc/pangu-pro-moe-model/commit/de0cda650ed01675fbe689f9a525b6a8767981d5) |
| Reference | [Qwen/Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B) | [`97e1e763`](https://huggingface.co/Qwen/Qwen2.5-14B/commit/97e1e76335b7017d8f67c08a19d103c0504298c9) |
| True-child anchor | [Qwen/Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | [`cf98f3b3`](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/commit/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8) |
| Independent negative control | [meta-llama/Llama-4-Scout-17B-16E](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E) | [`14d516bd`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E/commit/14d516bdff6ac06cec40678529222f193386189c) |
| Frozen Qwen-side witnesses | [cogito-v1-preview-qwen-14B](https://huggingface.co/deepcogito/cogito-v1-preview-qwen-14B/commit/b5a6c9ab8fc8e5bc786ae88f66af479096367566), [OpenMath-Nemotron-14B-Kaggle](https://huggingface.co/nvidia/OpenMath-Nemotron-14B-Kaggle/commit/735d7fa01ed91486891fa10e27bdfe1085040071), [legml-v0.1](https://huggingface.co/legmlai/legml-v0.1/commit/8ede36da64eb65c83518ec396ba99520aefc6398), [Virtuoso-Small-v2](https://huggingface.co/arcee-ai/Virtuoso-Small-v2/commit/b1e0c424683cae4032aed31f43aa0cbda5255efb) | 4 independent training regimes |

The subject is an unofficial rehost. Its fidelity to Huawei's official `MindSpore-Lab/Pangu-Pro-MoE` release was verified by 30/30 LFS-object sha256 etags, 10/10 small files, and 4/4 sampled 2 MiB head-plus-tail shard range digests.
Only the rehost's README and regenerated `.gitattributes` differ; both are metadata.
The 29 subject shards were sparse ranged copies, so full-file digests were not computed. Within that stated scope, the verdict attaches to Pangu Pro MoE itself.

## Methods run and what they read

| Method family | What it measures | Subject reading | Anchor reading | Negative-control reading | Verdict contribution |
|---|---|---|---|---|---|
| [TensorLock](https://doi.org/10.1145/3832119) s_MSA, QPS, Eq.6, Eq.7; [smoke implementation](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/tensorlock) | Per-layer std/skew/kurtosis shape correlation, element-aligned histogram mutual information, Frobenius distance, full-spectrum entropy direction | s_MSA 0.7428 [0.6346, 0.8678], QPS 0.0067, Eq.6 87.51, Eq.7 direction invalid | s_MSA 0.9998, QPS 0.8494, Eq.6 1.064, Eq.7 direction valid | Scout: s_MSA 0.2369, QPS 0.0054, Eq.6 93.94, Eq.7 direction invalid | s_MSA passes its point gate but is diagnostic-strength. QPS, Eq.6 and Eq.7 carry correspondence evidence |
| Permutation alignment, H1p; repo-native assignment and Procrustes code, with an assignment baseline in [Independence Tests](https://arxiv.org/abs/2502.12292) and its [smoke](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/independence-tests); case code `.scratch/pangu/wave2/align/align.py` | Hungarian head/channel assignment plus per-head orthogonal Procrustes; consensus permutation fitted on layers 0 to 23 must transfer to layers 24 to 47 | Transfer rho 0.129 to 0.257 across roles, at or below null maxima; v/o permutation consistency 0.053/0.044. 192 tasks: 0 converged | Median aligned rho 0.9999 on every role | Not run on Scout; H1p concerns the accused Qwen copy | H1p rejected. Per-layer refits cannot establish a layer-independent permutation |
| Byte-identity probes, with the byte-identity tier in [Solar-vs-GLM](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/solar-vs-glm); case code `.scratch/pangu/wave2/bias_probe.py` and `lni_probe.py` | Raw tensor hashes, bias and norm comparison, token-string-aligned embedding cosine | 0/144 bias pairs exact or near, 0/97 norms exact, 33,308 embedding pairs with max cosine 0.059 | Official fine-tune pairs are not byte-identical to base; the identity self-pair reads s_MSA = 1.0 | Structurally inapplicable to Scout's absent biases and Llama-style norms | Corroborates independence; zero bias matches alone would not reject continued training |
| [Witness Overlap](https://arxiv.org/abs/2609.31784), [smoke implementation](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/witness-overlap) | Whether base→subject delta occupies the subspace of independent base→witness deltas, and whether orientation reverses from the subject endpoint | Pooled SVD s_A = 0.0267, s_B = 0.9774; every leave-one-out pool preserves the outlier signature | True-child triple: s_A = 0.257, s_B = 0.350; instrument did not invert | Scout: s_A = 0.0233, s_B = 0.9809 | Secondary gate: Pangu sits outside the Qwen-family finetune cluster, like the independent control |
| Expert subspace pilot, derived from the repo-native [MoE expert-lineage smoke](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/moe-expert-lineage); case code `.scratch/pangu/wave5/expert_pilot/` | Many-to-one matching of 13,824 Qwen neurons per layer to 91,392 Pangu child slots, with gate/up/down triplet consistency | All 48 layers: zero cosines ≥ 0.999, zero triplet matches, zero child slots hit; grand max cosine 0.0897 | Blinded synthetic exact/split copies recover 13,824/13,824 at cosine ≥ 0.9999; 30%-drift median is 0.9578 | Synthetic independent arm: 0/13,824 above 0.999, median 0.0438, max 0.0781 | Exploratory corroboration, inside the Gaussian extreme-value null |
| σ-curve reproduction from the withdrawn [intrinsic fingerprint paper](https://arxiv.org/abs/2507.03014), [smoke implementation](https://github.com/RedHatResearch/aibom-security/tree/main/smokes/intrinsic-fingerprint) | Pearson correlation of z-scored per-layer attention-weight standard deviations | Overall 0.9271 [0.8849, 0.9628]; q/k/v/o = 0.867/0.929/0.938/0.974 | 0.99999998 | Bilge independent pair: 0.515 at 8B; unrelated pairs saturate at 0.85 to 0.95 | Demonstration only, quarantined before scoring; the figure measures architecture geometry |

All bootstrap intervals use B = 1000, seed 20251229, 95% level. The σ-curve and s_MSA belong to one correlated layer-statistic family and count as one architecture-inflation class.

### Per-role s_MSA calibration

| Role | Subject | True-child anchor | Scout negative control |
|---|---|---|---|
| q | 0.598 | 0.9999 | −0.010 |
| k | 0.708 | 0.9999 | 0.181 |
| v | 0.744 | 0.9996 | 0.408 |
| o | 0.921 | 0.9999 | 0.369 |
| 4-role mean | 0.7428 [0.6346, 0.8678] | 0.9998 | 0.2369 [0.0845, 0.3886] |

The pre-registered subject threshold is τ = anchor − 0.33 = 0.6698. The point estimate passes, the bootstrap lower bound 0.635 and per-role q 0.598 fall below it.

### Correspondence calibration

| Statistic | Subject | True-child anchor | Scout negative control |
|---|---|---|---|
| Element-aligned QPS | 0.0067 [0.0058, 0.0080], n = 48 | 0.8494 [0.8446, 0.8548], n = 48 | 0.0054 [0.0049, 0.0058], n = 48 |
| Eq.6 A_dis | 87.51 | 1.064 | 93.94 |
| Eq.7 S(a→b) | −0.048, invalid parent→child direction | +2.46e-05, valid | −0.0640, invalid |
| Witness orientation s_A | 0.0267 [0.0206, 0.0350], n = 4 | 0.257 [0.0841, 0.5249], n = 4 | 0.0233 [0.0182, 0.0304], n = 4 |
| Witness orientation s_B | 0.9774 [0.9345, 0.9998], n = 4 | 0.350 [0.0893, 0.6098], n = 4 | 0.9809 [0.9446, 0.9998], n = 4 |

Leave-one-out witness pools give s_A 0.022 to 0.029 and s_B 0.970 to 0.999.

### Alignment and identity checks

| Check | Subject | Anchor or null | Reading |
|---|---|---|---|
| Held-out transfer rho, q/k/v/o | 0.230/0.257/0.131/0.129 | Anchor median 0.9999 on every role; null maxima 0.267/0.325/0.294/0.254 | No transferable hidden permutation |
| Permutation consistency, v/o | 0.053/0.044 | Chance level | H1p rejected |
| Per-layer verdicts, 192 tasks | 77 weakly converged, 115 not converged, 0 converged | Anchor converged at identity level; null at or below its bar | Refit-only lifts do not establish convergence |
| Attention-bias byte identity | 0/144 exact, 0/144 near | Self-pair identity is the control | No copied bias tensors |
| Norm byte identity | 0/97 exact | 48 Pangu-only `o_proj.bias` tensors excluded as structurally inapplicable | No copied norm tensors |
| Token-string embedding cosine | n = 33,308; median 9.4e-5; mean 4.3e-5; max 0.059; 0 above 0.5 | Token IDs differ across the two vocabularies | No copied embedding rows |

The expert pilot compared 663,552 parent neurons, 48 layers × 13,824, against 91,392 child slots per layer. Its per-layer best-cosine medians span 0.033 to 0.049 against the independent-null median 0.0438. The grand max 0.0897 sits inside the Gaussian extreme-value expectation: 0.0905 per layer for 1.26e9 comparisons and 0.0985 for the grand max over 48 layers, 6.1e10 comparisons.

## Verdict logic

```mermaid
flowchart TD
  A["Frozen contract: H0, H1, H1p; anchor-relative thresholds"] --> B["Qwen base to Instruct anchor through the identical pipeline"]
  B --> C{"Identity, permutation transfer, correspondence, orientation"}
  C -->|"Zero identity; transfer at null; QPS and direction independent; witnesses outside cluster"| D["consistent-with-independence"]
  C -->|"Decisive identity or converged correspondence, clean anchors, required evidence classes"| E["consistent-with-derivation"]
  C -->|"Anchor failure, inversion, or unresolved discordance"| F["inconclusive"]
```

The independence outcome rests on the correspondence-sensitive probes, the H1p held-out transfer test, and the secondary witness orientation gate.
A derivation-consistent publication also required at least two independent evidence classes and Pangu-side witness consistency; that witness class is empty.

## Method-quality findings for #26

1. Layer-statistic correlations cannot gate lineage alone.
   - Independent same-geometry pairs read s_MSA 0.2369 on Scout and 0.7428 on Pangu, while the true-child anchor reads 0.9998.
   - The σ-curve has the same architecture-inflation mode. QPS, Eq.7 direction, permutation transfer, and witness delta overlap discriminate where s_MSA does not.
2. Every statistic needs an anchor from the same pipeline.
   - The true-child anchor reads 0.9998 on s_MSA and 0.99999998 on the σ-curve. Independent s_MSA readings span 0.2369 to 0.7428, and the Bilge independent σ-curve reads 0.515.
   - The Bilge calibration lesson reproduces at 14B/72B scale: absolute high values have no verdict meaning without the anchor and the independent control.
3. The negative-control search found no ungated independent model with the exact 48-layer, 5120-hidden, 40-Q-head, 8-KV-head geometry in 114 direct candidates plus the bounded top-1500 config sweep.
   - Scout is gated and tagged image-text-to-text, placing it outside that sweep population by design. It is the only same-geometry independent model found.
   - Its independent signature on every applicable instrument checks the instrument design: a pipeline that rejects every pair would also have rejected Pangu.
4. Ranged analysis changes the product economics.
   - The subject adjudication used 33.0 GB of ranged reads across 29 sparse shards against 144.0 GB declared, on a laptop without cloud compute.
   - Every window was sha256-verified against its LFS oid, and headers plus window journals preserve the verification record.
   - This is the cost profile needed by the verifier work in #117 and #118.
5. Four implementation deviations from the published or smoke paths matter for reuse:
   - Witness delta cosines use trace-term decomposition instead of materializing raw delta inner products. The 5120-shape fixture check measured port-versus-Bilge deviation 0.0 and trace-versus-smoke agreement within 7.4 cos-ULPs, under the FastAnalysis 1e-16 protocol in `.scratch/pangu/store/reports/wave34_fixture_verification.json`.
   - Witness delta bases use Gram plus `eigsh` top-k with a full-`eigh` fallback, overlap 1.0 against the full computation. TensorLock Eq.7 reads the full `svdvals` spectrum, because truncated spectra change entropy.
   - Expert matching uses many-to-one assignment with a Rademacher JL sketch at d = 256, top-100 shortlists, and exact fp64 rescoring. The naive comparison is about 1.19 billion pairs per layer; the sketch scans 1.263e9 candidates and exactly rescores 13,824 × 100 per layer.
   - Embedding alignment uses token strings, never token IDs. Pangu has a 153,376-entry SentencePiece vocabulary and Qwen has 152,064 BPE entries, so equal IDs do not imply equal tokens.

## Caveats

- No Pangu-side witness exists on any reachable platform: HuggingFace plus a two-agent sweep of ModelScope, Modelers.cn, OpenI, GitCode/Gitee, the Ascend model zoos, Ollama, the GGUF/quantization trail (llama.cpp registers only the Embedded line; no PanguProMoE GGUF conversion exists), GitHub/Gitee code search for the PanguProMoEForCausalLM class fingerprint, and Chinese-language discourse (Zhihu, CSDN, WeChat, Bilibili). Zero finetunes, LoRAs, merges, or continuation checkpoints: the only artifacts are rehosts of the base weights (two on ModelScope) plus one W4 quantized conversion, excluded as a witness by the pre-registered SOP because a quantization carries no new lineage information. Orientation rests on the four-model Qwen-side pool plus the Scout null check; OpenI direct, OpenXLab, and WiseModel were unreachable from this host, and web indexes show no Pro-MoE derivatives there.
- [openPangu-R-72B-2512](https://huggingface.co/openpangu/openPangu-R-72B-2512) is a same-scale sibling, not a descendant: its card states from-scratch Ascend training on about 24T tokens with a fully different geometry (50 layers, hidden 4608, 64 Q / 4 KV, 80 experts), and [FreedomIntelligence](https://huggingface.co/FreedomIntelligence), Benyou Wang's CUHK-Shenzhen lab with a documented Huawei Ascend collaboration, mirrors it ungated with byte-identical shards. Its training claim is unverified at the weight level and it cannot serve as a witness, but it is a candidate follow-up case for this methodology.
- The expert pilot is element-aligned. It cannot detect a permutation-hidden copy. Cosine reads amplitude-scaled copies as exact matches and cannot distinguish orthogonal splits from strong drift.
  It remains exploratory and never gates the verdict.
- Alignment code changed between calibration and subject runs: anchor and null used `a164bfd2…`, and the final subject run used `13e7127b…`.
  The subject rerun reproduced the earlier verdict counts within one task, 77/115 versus 76/116 weakly/not-converged. The H1p rejection sits at or below the null band, so the drift is recorded as a pre-registration qualification.
- Scout's pre-registered s_MSA prose expected a value near the Pangu reading of about 0.74. The observed 0.2369 is on the independent side and passes the checker's mechanical midpoint rule, but it does not satisfy that prose literally.
  The qualification is disclosed instead of rewriting the expectation.
- s_MSA does not discriminate at this geometry. The subject point estimate passes τ, while its 95% CI lower bound is 0.635 and per-role q is 0.598; Scout's 0.2369 and Pangu's 0.7428 are both independent readings.

## Artifacts

| Artifact | Location and content address |
|---|---|
| Full verdict | `.scratch/pangu/store/reports/final_verdict.md`; sha256 `f53d9ad0e3b84fd883b40d7606a6cd9138c8f2da97423cdebd378bcba395ba9f` |
| Machine-readable verdict | `.scratch/pangu/store/reports/final_verdict.json`; sha256 `dbe4721f934e75d849c43eff9c60fe36cec9a1f8d4c21809113f835b412f38ec` |
| Interim assembly | `.scratch/pangu/store/reports/interim_verdict.json`; sha256 `b7242080faca1e0ae372a4e6255e147f2897aa2296435f71fe2b3c82c7f695b4` |
| TensorLock subject report | `.scratch/pangu/store/reports/tensorlock_subject.json`; sha256 `c8dd47bac2ccf84063ca624c1868815061f73f4c0e17734df9b3d796abdb0a8a` |
| Alignment subject report | `.scratch/pangu/store/reports/align_subject.json`; sha256 `aa237c1567edee4328520f105f2cbec397fe4932e0e9477fba44500d6198d0b5` |
| σ-curve demonstration | `.scratch/pangu/store/reports/sigma_curve.json`; sha256 `a884de3dc95e25eec1ce16895f9f8710db8e79dc00304b2980bbf4306d690b40` |
| Expert pilot | `.scratch/pangu/store/reports/expert_pilot.json`; sha256 `61e2faee232da1f49178391f344ed5bd865ba95670db91cdbc7d1297e3351e3a` |
| Fidelity report | `.scratch/pangu/store/reports/fidelity.json`; sha256 `e770d8672a708a0cdd34f982aa9a5c14cb6029e99c8fb6d9541286ecaa0d5d5b` |
| Feature store | `.scratch/pangu/store/features/`: 3,093 content-addressed per-tensor JSONs, 18 GB; 483 subject tensors and 435 tensors for each of six Qwen-side checkpoints |
| Fetch ledger | `.scratch/pangu/store/ledger/fetch_ledger.jsonl`; sha256 `bd7b2de6e238036e4509bd0ec2cb2a56907d0294f2dffd1f12d9e5fc80640d01`; 243 entries, 145 transfers, 241.5 GB, all sha256 verifications true |
| Extract ledger | `.scratch/pangu/store/ledger/extract_ledger.jsonl`; sha256 `300e39cae32575490379bbdfee7efaf956d6f3bd5a5db58219809ed631138f1c`; 9 runs, all complete |
| Witness hunt: Chinese model hubs | `.scratch/pangu/store/reports/pangu_witness_hunt_china.json`; sha256 `333afeb23f6948583e3bdbc4d3a7aca13995e1b68d888fb7ea14abcd55fc6fd6` |
| Witness hunt: non-HF hosts, GGUF/quant trail, and discourse | `.scratch/pangu/store/reports/pangu_witness_hunt_longtail.json`; sha256 `00a7debcf88618c4a3c26c0e9f18a2384e628826cd451a44fd3e65923b16795e` |

The remaining reports carry per-file sha256 sidecars, inventoried in §5 of the full verdict. The 227 GiB blob store is deleted per the verdict's schedule; features, reports, and ledgers are preserved.
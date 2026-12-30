# Pangu Pro MoE 72B vs Qwen2.5-14B

## Verdict

Pangu Pro MoE 72B's attention weights are consistent with independence from Qwen2.5-14B under the pre-registered probes and anchors of this campaign: zero byte-identity anywhere (144/144 bias pairs, 97/97 norms, 33,308 embedding pairs max-cos 0.059), the hidden-permutation hypothesis (H1p) rejected on pre-registered held-out transfer (rho 0.13–0.26, at/below the null band; v/o permutation consistency at chance), all element-aligned correspondence statistics at zero (QPS 0.0067 vs anchor 0.8494) with Eq.7 marking base→subject an invalid parent→child direction, and the subject sitting far outside the Qwen-family finetune-delta subspace in witness orientation (s_A 0.027 vs the true child's 0.257). The same-geometry negative control (Llama 4 Scout, an independently trained from-scratch Meta MoE) reproduces the subject's independent signature on every instrument that applies to it, and s_MSA spans 0.24–0.74 among independent same-geometry pairs, so that statistic does not discriminate at this geometry while the correspondence-sensitive probes do. The allegation's headline figure (σ-curve 0.927) reproduces exactly (0.9271) and is quarantined as demonstration-only (the same instrument reads 0.99999998 on a true finetune and saturates at 0.85–0.95 for unrelated same-architecture pairs); it measures architecture geometry, not lineage. Matching dimensions are a comparison prerequisite, not evidence; the conceded transformers code reuse is not weight evidence. The subject rehost was verified faithful to Huawei's official release (30/30 LFS sha256, 10/10 small files, 4/4 shard range-samples), so the verdict attaches to Pangu Pro MoE itself. Caveats: no Pangu-family witness is discoverable, and two pre-registration qualifications (alignment code-version drift between calibration and subject runs; the Scout s_MSA prose expectation, independent-side but not literally "near ~0.74") are recorded in [§1.4 of the full verdict](reports/final_verdict.md#14-pre-registration-deviations-found-and-reported-not-silently-fixed).

## The pair

| Role | Checkpoint | Revision |
|---|---|---|
| Subject | [IntervitensInc/pangu-pro-moe-model](https://huggingface.co/IntervitensInc/pangu-pro-moe-model) | [`de0cda65`](https://huggingface.co/IntervitensInc/pangu-pro-moe-model/commit/de0cda650ed01675fbe689f9a525b6a8767981d5) |
| Reference | [Qwen/Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B) | [`97e1e763`](https://huggingface.co/Qwen/Qwen2.5-14B/commit/97e1e76335b7017d8f67c08a19d103c0504298c9) |
| True-child anchor | [Qwen/Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | [`cf98f3b3`](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/commit/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8) |
| Independent negative control | [meta-llama/Llama-4-Scout-17B-16E](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E) | [`14d516bd`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E/commit/14d516bdff6ac06cec40678529222f193386189c) |
| Frozen Qwen-side witnesses | [cogito-v1-preview-qwen-14B](https://huggingface.co/deepcogito/cogito-v1-preview-qwen-14B/commit/b5a6c9ab8fc8e5bc786ae88f66af479096367566), [OpenMath-Nemotron-14B-Kaggle](https://huggingface.co/nvidia/OpenMath-Nemotron-14B-Kaggle/commit/735d7fa01ed91486891fa10e27bdfe1085040071), [legml-v0.1](https://huggingface.co/legmlai/legml-v0.1/commit/8ede36da64eb65c83518ec396ba99520aefc6398), [Virtuoso-Small-v2](https://huggingface.co/arcee-ai/Virtuoso-Small-v2/commit/b1e0c424683cae4032aed31f43aa0cbda5255efb) | 4 independent training regimes |

## Where the evidence lives

- Registration: [registration/](registration/) keeps the frozen decision contract, campaign goal, witness vetting, parallelism plan, and kickoff together, separate from the results.
- Gate evidence: [alignment](reports/align.json), [TensorLock](reports/tensorlock_subject.json), and [witness orientation](reports/witness_orientation_pangu.json) record the subject readings and how they enter the decision.
- Calibration: the [finetune anchor](reports/tensorlock_ft_anchor.json), [alignment null](reports/align_null.json), and [Scout negative control](reports/negative_control_llama4.json) show how the instruments read with and without correspondence.
- Corroboration and context: [bias](reports/bias.json), [norm and embedding](reports/lni.json), and [fidelity](reports/fidelity.json) reports cover identity and release provenance, and the [expert pilot](reports/expert_pilot.json) is exploratory only.
- Demonstration only: the [σ-curve reproduction](reports/sigma_curve.json) reproduces the headline statistic but does not enter the verdict.

The [full verdict](reports/final_verdict.md) and its [JSON companion](reports/final_verdict.json) explain the decision and its limits.

The [expert-pilot scores and key](reports/expert_pilot/) are results; the frozen scripts still use the original adjacent-file layout. For replay, copy the results alongside those scripts in a scratch workspace.

Four reports are included beyond the original migration table:

- [issue121_post.md](reports/issue121_post.md) preserves the posted comment counterpart for comparison with the corrected verdict.
- [verdict_review.md](reports/verdict_review.md) records the independent referee's gate review.
- [r72b_donor_analysis.json](reports/r72b_donor_analysis.json) preserves the machine-readable follow-up analysis behind the R-72B caveat below.
- [r72b_donor_analysis.md](reports/r72b_donor_analysis.md) explains the follow-up analysis and its limits.

## Corrections

2026-12-29: The [posted #121 comment](https://github.com/RedHatResearch/aibom-security/issues/121#issuecomment-8201887238) cites the earlier hashes. The preserved verdict adds the [R-72B caveat](reports/r72b_donor_analysis.md) and the verified multi-platform witness-absence caveat after publication. No gate number changed.

| File | Posted SHA-256 | Preserved SHA-256 |
|---|---|---|
| `final_verdict.md` | `f53d9ad0e3b84fd883b40d7606a6cd9138c8f2da97423cdebd378bcba395ba9f` | `311e2d144165ff80c7d789cd513280ff9088648630fa7b28a529c983bb547d36` |
| `final_verdict.json` | `dbe4721f934e75d849c43eff9c60fe36cec9a1f8d4c21809113f835b412f38ec` | `b35bf7c265d1e1a3e77197a914437aa9bea7b3137aa7ebbaf2fe0b0d7b81c075` |

## Registration status

`historical-unverified`. The session record witnesses that [preflight.md](registration/preflight.md) was written before any weight byte was read, but no public preregistration permalink establishes that ordering.

## Replay

Start with the [wave scripts](code/), [run ledgers](ledger/), and [external inventory](EXTERNAL.md). The exact anchor and null alignment code version `a164bfd2` was not preserved. The committed copy is the subject version `13e7127b`, so this case cannot replay the calibration verbatim. See [final verdict §1.4](reports/final_verdict.md#14-pre-registration-deviations-found-and-reported-not-silently-fixed) for the deviation and its scope.

## Teardown status

Deleted 2026-12-30 with owner approval, superseding the schedule below. Before deletion both case packages were re-verified against SHA256SUMS on merged main. The blob store (~336 GB) and the feature store (3,382 JSONs, 21.8 GB) were deleted outright rather than archived, on the owner's explicit instruction; the owner accepted that any future challenge re-derives from the pinned revisions (re-fetch and re-extract) instead of reading preserved features. This disposition amends the verdict's retention promise (§6): the preserved record is the committed reports, ledgers, manifests, and feature inventory (features.txt), not the feature bytes themselves.

Blobs are on hold under [verdict §6](reports/final_verdict.md#6-deletion-schedule-for-the-blob-store-227-gib-on-disk), with an estimated earliest deletion date of 2027-01-12. The feature store remains in `.scratch` pending verified archival. See [EXTERNAL.md](EXTERNAL.md) for all archive-before-delete conditions.

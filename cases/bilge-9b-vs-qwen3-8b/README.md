# Bilge-9B-base vs Qwen3-8B-Base

## Verdict

Under the eight probes summarized in the [verdict record](reports/STATUS.md), Bilge-9B-base's weights are consistent with independent pretraining rather than derivation from Qwen3-8B-Base. TensorLock rejected the critical pair (`s_MSA = 0.310`, below the 0.6 gate, `correct_rejection`) and passed the finetune anchor (`0.9807`); CRS scored `0.0049` and GATE spectral CKA `0.188` on the critical pair. Intrinsic fingerprinting returned `r = 0.515` versus `0.990` for the finetune anchor: a demonstration of architecture inflation, not evidence of descent, and the reason the [Pangu case](../pangu-pro-moe-vs-qwen2-5-14b/README.md#where-the-evidence-lives) kept the σ-curve out of its verdict. Witnesses voted along family lines rather than identifying a parent: Qwen3-side `rho = 0.10–0.19` was below the calibrated shared-delta band (`0.40–1.00`), while Bilge-side Talimat returned `0.9999`. The true-child calibration inverted because all three calibration witnesses were SFTs of the child-side checkpoint; that trap informed Pangu's witness-vetting procedure.

## The pair

| Role | Checkpoint | Revision |
|---|---|---|
| Subject | BILGEM-AI/Bilge-9B-base | [`e7579703`](https://huggingface.co/BILGEM-AI/Bilge-9B-base/commit/e7579703dd60b6ad3b97630560cc4840f7ba755b) (gated; access required) |
| Reference | Qwen/Qwen3-8B-Base | [`49e3418f`](https://huggingface.co/Qwen/Qwen3-8B-Base/commit/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) |
| Finetune anchor; Qwen-side and calibration witness | EleutherAI/qwen3-8b-djinnsdf-dolci | [`1da40ca2`](https://huggingface.co/EleutherAI/qwen3-8b-djinnsdf-dolci/commit/1da40ca2782e9ed8df0fae08235b27831a87075b) |
| Qwen-side witness; true child in witness calibration | Qwen/Qwen3-8B | [`b968826d`](https://huggingface.co/Qwen/Qwen3-8B/commit/b968826d9c46dd6066d109eabc6255188de91218) |
| Qwen-side and calibration witness | SUSTech-NLP/UniRRM-8B | [`fe12f0bf`](https://huggingface.co/SUSTech-NLP/UniRRM-8B/commit/fe12f0bfed59594f2d8ab8d4c7f6a0e742909042) |
| Qwen-side and calibration witness | t-tech/T-lite-it-2.1 | [`d125c970`](https://huggingface.co/t-tech/T-lite-it-2.1/commit/d125c970c553de58fcee3c937d5e4867d4a448d8) |
| Bilge-side witness | DenizDius/Bilge-9B-Talimat | [`71b96b56`](https://huggingface.co/DenizDius/Bilge-9B-Talimat/commit/71b96b560808b0582b3b06260999a98ca990b235) |

These are Hub `main` revisions resolved at packaging, not a contemporaneous ledger of the weight bytes used. The anchor designation describes its role in the original analysis; its model card declares `Qwen/Qwen3-8B` (the post-trained checkpoint), not `Qwen/Qwen3-8B-Base`, as its direct parent.

## Where the evidence lives

- [STATUS.md](reports/STATUS.md) is the primary verdict record, including the critical-pair TensorLock and CRS results banked in #26. The public deep dive counts a broader set of checks; the eight-probe description here follows STATUS.md.
- [TensorLock anchor](reports/tensorlock_anchor.json), [GATE spectral](reports/gate_spectral.json), and [intrinsic fingerprint](reports/intrinsic.json) preserve the calibration and probe results. GATE's rank-128 setting missed the finetune anchor at its 0.9 threshold (`0.870`).
- [Witness overlap](reports/witness.json) and [true-child calibration](reports/witness_calibration.json) preserve the per-witness results behind the family split and inversion.
- [Field notes](reports/FINDINGS.md), the [architecture sweep](reports/arch_sweep.md), [aggregate configs](reports/configs_all.json), [tokenizer findings](reports/tokenizer_findings.md), and the [same-ID](reports/cos_same_id.npy) and [shifted](reports/cos_shifted.npy) cosine arrays preserve the supporting analyses. Run logs in [reports/](reports/) record timings and peak RSS where available.

## Corrections

None. No hashes were published with the original results; the #26 comments remain the public record.

## Registration status

`retrospective`. The analysis predates the field-case convention; no pre-registration or preflight exists. The [Bilge deep dive in #26](https://github.com/RedHatResearch/aibom-security/issues/26#issuecomment-8108125822) is the contemporaneous public record. The [Pangu follow-up in #26](https://github.com/RedHatResearch/aibom-security/issues/26#issuecomment-8168841076) records how the case informed the next study.

## Replay

The twelve [scripts](code/) are preserved byte-for-byte as run. Copy them to `.scratch/bilge/` in a replay checkout with the repository's `smokes/` cores and create `.scratch/bilge/results/` for outputs. The scripts assume the original layout and may resolve model names through the Hub cache; populate an isolated cache from the pinned revisions above and check revision resolution before running them. There are no fetch or extract ledgers: the runs read from the HF cache, and the packaging-time pins do not establish byte-exact historical replay. [SHA256SUMS](SHA256SUMS) verifies the preserved case files (`shasum -a 256 -c SHA256SUMS` from this directory). There is no external content-addressed feature store or `features.txt`.

The critical-pair witness run dropped 108 MLP tensors by shape (Bilge intermediate width 14336 vs Qwen 12288), leaving 144 attention tensors and a degraded gate. The runs used a MacBook M3 Pro with 36 GB RAM; streaming and scoring optimizations were verified against the smoke cores on synthetic fixtures, with maximum deviation `1e-16` and subspace overlap `1.0`.

## Teardown status

Deleted 2026-12-30 with owner approval, after re-verifying the committed case package against SHA256SUMS on merged main. The embedding binaries (qwen_embed.bin, bilge_embed.bin), the three local snapshot directories, and the cache were deleted outright rather than archived; they are re-derivable from the pinned revisions in the pair table. See [EXTERNAL.md](EXTERNAL.md) for recovery details.

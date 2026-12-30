# Tokenizer & Embedding Lineage Probe: BILGEM-AI/Bilge-9B-base vs Qwen3

Date: 2026-12-26. All artifacts under `.scratch/bilge/`. Gated repo accessed with HF_TOKEN.

## 1. Developer provenance claims (verbatim)

From `README.md` (`.scratch/bilge/bilge_repo/README.md`):

> **Bilge-9B-Base** is a foundation model trained from scratch using Turkish, English, Math and Code data.

Full sentence, README line 29. No other training/provenance statement exists in the README; there is **no mention of Qwen, distillation, or any parent model anywhere** in README.md, LICENSE, or NOTICE. From `NOTICE`:

> Bilge-9B-Base
> Copyright © 2026 TÜBİTAK BİLGEM
>
> This model is made available under the TÜBİTAK Bilge Community License Agreement (identifier: bilge-community-1.0). [...]

The README benchmark table does list Qwen3-8B-Base as a comparison point (AVG 58.45 vs Bilge 59.29), which is the only Qwen reference in the repo.

## 2. Tokenizer comparison — NOT a Qwen3 tokenizer

| Property | Bilge-9B-base | Qwen3-8B-Base / Qwen3-8B |
|---|---|---|
| model type | BPE, byte-level | BPE, byte-level |
| model.vocab size | 144,000 | 151,643 |
| merges | 143,488 | 151,387 |
| added_tokens | 256 | 22 (base) / 26 (instruct) |
| vocab layout | IDs 0–255 = specials (`<|im_start|>`=0, `<|im_end|>`=1, `<|pad|>`=2, `<|bilge_reserved_special_token_N|>` 8–255), byte-alphabet begins at ID 256 | IDs 0–151642 = byte-level BPE vocab; specials appended at end (`<|endoftext|>`=151643, `<|im_start|>`=151644, …) |
| normalizer | **None** | **NFC** |
| pre-tokenizer regex | `[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` (Llama-3-family pattern; digits split in 1–3 groups; **no** contraction rules) | `(?i:'s|'t|'re|'ve|'m|'ll|'d)|…|\p{N}|…` (GPT-4o-style; single digits; contraction split rules) |
| decoder | ByteLevel, `add_prefix_space: true`, `trim_offsets: true`, `use_regex: true` | ByteLevel, `add_prefix_space: false`, `trim_offsets: false`, `use_regex: false` |
| post_processor | Sequence with ByteLevel(`add_prefix_space: true`) + TemplateProcessing (wraps single/pair input in `<|im_start|>` template) | plain ByteLevel only |

### Exact-match statistics (corrected comparison; earlier same-ID numbers using string-keyed dicts were a bug)

- **Same-ID exact string match, IDs 0–143,999: 2 / 144,000 (0.0014%)** — the only agreements are coincidental (`'ĠĠ'` type collisions at … none structural; effectively zero). First IDs diverge immediately: Bilge ID 0 = `<|im_start|>` vs Qwen ID 0 = `!`.
- **Shifted hypothesis** (Bilge base token at ID 256+i vs Qwen base token at ID i, 143,744 pairs): 262/143,744 exact string matches (0.18%), no order preservation.
- **String-set overlap irrespective of ID:** 60,785 of Bilge's 144,000 token strings (42.2%) also exist somewhere in the Qwen3 vocab — consistent with two byte-level BPEs trained on different corpora sharing common subwords, nothing more.
- **Merges:** 0 identical prefix; set overlap 47,721/143,488 (33.3%); only 1/143,488 Bilge merges appears in Qwen's merge list in the same relative order. **Not a trimmed/reordered Qwen vocab.**

## 3. Generation config & special tokens

| | Bilge | Qwen3-8B-Base |
|---|---|---|
| bos_token_id | 0 | 151643 |
| eos_token_id | [1] | 151643 |
| pad_token_id | 2 | (absent) |
| sampling | do_sample, T=0.6, top_p=0.9, rep_pen=1.1 | greedy (do_sample=false, max_new_tokens 2048) |

Special-token layouts are entirely different: Bilge front-loads 256 Llama-3-style chat/reserved tokens (`<|im_start|>`, `<|start_header_id|>`, `<|eot_id|>`, `ĊĊ`, `ĊĊĊĊ`, `<|bilge_reserved_special_token_N|>`); Qwen appends its 22 specials after the byte-level vocab. Bilge's tokenizer_config: bos `<|im_start|>`, eos `<|im_end|>`, pad `<|pad|>`.

Bilge shares **only token names** with Qwen (`<|im_start|>`/`<|im_end|>`) — and those names are also Llama/Qwen chat-format conventions; the rest of the special layout (header tokens, eot_id, reserved block) is Llama-3-style.

### Architecture config note (context)
Bilge's config (`Qwen3ForCausalLM`) matches **Qwen3-8B instruct**, not the base: `max_position_embeddings` 40960 (instruct; base = 32768) and `intermediate_size` 14336 (instruct; base = 12288). Layer count/widths (36 layers, 4096 hidden, 32/8 heads, head_dim 128, rope_theta 1e6) match both. So the architecture hyperparameters were cloned from the Qwen3-8B *instruct* config, but `layer_types` all-`full_attention` matches base behavior.

## 4. Embedding comparison — near-orthogonal, no lineage

Method: HTTP range fetch of the `model.embed_tokens.weight` byte ranges from `BILGEM-AI/Bilge-9B-base/model.safetensors` (offset 1,179,648,000–2,359,296,000; 1.18 GB bf16) and `Qwen/Qwen3-8B-Base/model-00001-of-00005.safetensors` (offsets 0–1,244,659,712; 1.24 GB bf16), decoded bf16→fp32. Files: `bilge_embed.bin`, `qwen_embed.bin`. Header metadata on both files: `{'format': 'pt'}` only — no tool/author trace.

| Statistic | Value |
|---|---|
| cos(Bilge[i], Qwen[i]), i < 144,000 (same-ID) | **mean 0.0005, median 0.0005, max 0.0666**, p99 0.0364 |
| frac same-ID cos > 0.9 / > 0.99 | **0.0000% / 0.0000%** |
| frac same-ID cos < 0.1 | 100.0000% |
| shifted (Bilge[256+i] vs Qwen[i]) | mean 0.0004, max 0.0683, frac > 0.9 = 0% |
| best-match: 2,000 random Bilge rows vs ALL 151,643 Qwen rows | mean max-|cos| **0.072** (null vs random Gaussian dirs: 0.047), 0 rows > 0.9, absolute max 0.0985 |
| cos(mean embedding vectors) | 0.025 |
| top-10 principal directions, mean \|cos\| between models | 0.013 (diagonal 0.000–0.026) |
| Bilge row norms | mean 1.830, std 0.258, min 0.243, max 2.365 (specials block 0–255 mean 0.262; base tokens mean 1.833) |
| Qwen row norms | mean 1.392, std 0.318, min 0.0002, max 1.975 (base tokens mean 1.394) |
| Top covariance eigenvalues (first 20k rows) | Bilge [0.044, 0.028, 0.023, 0.020, 0.020] vs Qwen [0.014, 0.013, 0.011, 0.010, 0.009] |

No Bilge embedding row has cosine > 0.07 with its same-ID Qwen counterpart, and even the *best* match over the entire Qwen vocab never exceeds 0.099 — barely above the random-Gaussian null of ~0.047. Row-norm scale (1.83 vs 1.39) and covariance spectra differ substantially. **The embedding matrices share no geometry: no initialization-from, no continued-pretraining-from, no distillation of the unembedding.**

## 5. Verdict for this slice

- **Tokenizer:** independently designed/trained. Not a trimmed Qwen3 vocab, not a re-mapped one; different special-token layout (Llama-3-style front-loaded block), no NFC normalizer, different pre-tokenizer regex (Llama-3-family vs GPT-4o-family), different merge list. Only 42% string overlap = ordinary byte-level BPE convergence.
- **Embeddings:** near-orthogonal under every alignment hypothesis (same-ID, shifted, best-match, subspace). Strong evidence **against** any weight-level derivation from Qwen3-8B.
- **Architecture config:** cloned Qwen3 hyperparameters (from the *instruct* variant: 40960 ctx, intermediate 14336) — consistent with using Qwen3 as an architecture template only.
- The "trained from scratch" claim survives this probe. Residual caveat: these tests cannot rule out sophisticated distillation with re-initialized embeddings or output-layer-only transfer; but no positive derivation signal was found in tokenizer or embedding space.

**Headline numbers:** same-ID tokenizer match 2/144,000 (0.0014%); same-ID embedding cosine mean 0.0005, max 0.0666, 0% > 0.9; best-match-over-full-vocab max |cos| 0.0985.

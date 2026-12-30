# Bilge-9B-base architecture sweep (HF enumeration) — 2026-12-26

Bilge-9B-base fingerprint: `Qwen3ForCausalLM`, hidden 4096, layers 36, heads 32, kv-heads 8, head_dim 128, **intermediate_size 14336**, **vocab 144000**, bf16 (single `model.safetensors`, 18,063,433,152 bytes ≈ 9.03B params; repo is gated `auto`, accessible with HF_TOKEN). The 14336 MLP width matches Llama-3.1-8B, not any stock Qwen3 (Qwen3-8B uses 12288).

## 1. Exact-fingerprint matches

Queried pools: BILGEM-AI author listing, `Bilge-9B` search (~50 repos), `turkish qwen3` (~50), `turkce qwen` (~50), `qwen3 9b` search + `qwen3` tag filtered to 9B (~50). Configs fetched & cached in `.scratch/bilge/cache/`, summary in `configs_all.json`.

Every model matching {4096/36/32/8/128 + intermediate 14336 + vocab 144000} is a **Bilge-9B derivative** — no outside model shares the full fingerprint:

| repo | int | vocab |
|---|---|---|
| DenizDius/Bilge-9B-Talimat | 14336 | 144000 |
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | 14336 | 144000 |
| OPENZEKA/OpenZeka-Bilge-9B-V1.0 | 14336 | 144000 |
| tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2 | 14336 | 144000 |
| ardacik/Bitig-Bilge-9B-Instruct-Tools | 14336 | 144000 |
| Databeeg/Beegy-Bilge-9B-Instruct-BF16 | 14336 | 144000 |
| aydndglr/aydn-Bilge-9B-Instruct-TR | 14336 | 144000 |
| risorc/risorc-Bilge-9B-FP8 (quant) | 14336 | 144000 |

Close-but-not candidates:
- Turkish Qwen3 finetunes (Huseyin/turkish_qwen38b_teknofest2025 config 404s but lineage known; engomeryasir/Jarvis-Qwen3-8B-Turkish-v2, IcosaComputingHF/qwen3_turkishLawLM): stock Qwen3-8B shape — **12288 / 151936**, not Bilge.
- Qwen/Qwen3.5-9B(-Base) and all its 9B ecosystem (Tess-4-9B, Turca-TurkishLLM, CyberOps-9B, turkce merges): `Qwen3_5ForConditionalGeneration`, 4096/32 layers/16 heads/head_dim 256/12288/vocab 248320 — different generation, not comparable.
- meta-llama/Llama-3.1-8B: 14336 MLP but 32 layers, LlamaForCausalLM, vocab 128256 — only the MLP width coincides.
- BILGEM-AI has only 3 public models: Bilge-9B-base, Bilge-embedding-1B (403 even with token — fully private/restricted), Bilge-gemma3-27b-translate (Gemma3 VLM). No public Bilge-1B-base exists.

**No third-party parent/sibling with the hybrid shape exists on HF.** Bilge-9B-base is the sole origin of the 14336-MLP Qwen3 shape; all matches are its own finetunes.

## 2. Molmo3-8B vetting (allenai/Molmo3-8B)

**Verdict: YES — its language tower is a Qwen3-8B weight descendant and is element-comparable to both Qwen3-8B-Base and Bilge's attention block, after splitting fused projections.**

`text_config` (`molmo3_text`): hidden 4096, num_hidden_layers 36, num_attention_heads 32, num_key_value_heads 8, head_dim 128, intermediate_size **12288**, `qk_norm_type: "qwen3"`, rope_theta 1e6, rms_norm_eps 1e-6, tie_word_embeddings false — i.e. Qwen3-8B shape. Vocab **152064** = Qwen3's 151936 + 128 special/image tokens.

Verified tensor shapes from safetensors header (shard 1):
- `model.transformer.blocks.0.att_proj.weight [6144, 4096]` — fused QKV (Qwen3: q 4096 + k 1024 + v 1024 rows). F32 dtype.
- `attn_out.weight [4096, 4096]`, `q_norm/k_norm.weight [128]`, `ff_norm/attn_norm.weight [4096]`
- `ff_proj.weight [24576, 4096]` — fused gate+up (12288+12288); `ff_out.weight [4096, 12288]`
- Embedding is split: `model.transformer.wte.embedding` + `model.transformer.wte.new_embedding` (vocab-extension tensors).

Naming scheme is **Molmo-native, not HF-Qwen3**: `model.transformer.blocks.N.att_proj/attn_out/ff_proj/...` vs Bilge/Qwen3's `model.layers.N.self_attn.q_proj/...`. Comparison mapping: att_proj rows [0:4096]→q_proj, [4096:5120]→k_proj, [5120:6144]→v_proj; ff_proj rows [0:12288]→gate_proj, [12288:24576]→up_proj. Attention/norm tensors are directly element-comparable to Qwen3-8B-Base and to Bilge (Bilge's attention block has identical shapes; only embed_tokens/lm_head differ by vocab 144000 vs 152064/151936).

Weights: 8 shards, `metadata.total_size` 34,780,712,960 bytes (**~34.8 GB, F32** — the config says `dtype: float32`), shards 2.7–4.9 GB each (X-Linked-Size confirmed via HEAD).

## 3. Bilge-family witnesses (bf16 safetensors, non-quantized)

All full-precision finetunes total ~18.06 GB (bf16, 9.03B params) and use stock Qwen3 tensor naming (`model.layers.N.self_attn.q_proj.weight`, etc. — verified from AlicanKiraz0 index):

| repo | format | size |
|---|---|---|
| **DenizDius/Bilge-9B-Talimat** | single `model.safetensors` | 18.06 GB |
| **OPENZEKA/OpenZeka-Bilge-9B-V1.0** | single `model.safetensors` | 18.06 GB |
| **Databeeg/Beegy-Bilge-9B-Instruct-BF16** | single `model.safetensors` | 18.06 GB |
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | 5 shards + index | 18.06 GB |
| aydndglr/aydn-Bilge-9B-Instruct-TR | 5 shards + index | 18.06 GB |
| tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2 | 4 shards + index | 18.06 GB |
| ardacik/Bitig-Bilge-9B-Instruct-Tools | 4 shards + index | 18.06 GB |
| risorc/risorc-Bilge-9B-FP8 | single F8 safetensors | 10.21 GB |

GGUF-only repos (semihbceylan/SBC, AlperKTS/KTS Sohbet+Reasoning) also carry **BF16 GGUF** files (~18.07 GB) if raw-GGUF ever needed. Base repo BILGEM-AI/Bilge-9B-base itself: gated `auto`, single 18.06 GB `model.safetensors`, downloadable with HF_TOKEN.

## Bottom line for the witness-overlap smoke
- **Bilge witnesses**: DenizDius/Bilge-9B-Talimat, OPENZEKA/OpenZeka-Bilge-9B-V1.0, Databeeg/Beegy-Bilge-9B-Instruct-BF16 (easiest: single-file bf16, ungated).
- **Same-lineage third-party witness**: allenai/Molmo3-8B — Qwen3-8B text tower, comparable to Bilge's attention block via fused-projection split; ~35 GB F32 download, no vocab rows shared.
- **No hidden parent**: nothing outside the Bilge family has the 14336-MLP Qwen3 shape.

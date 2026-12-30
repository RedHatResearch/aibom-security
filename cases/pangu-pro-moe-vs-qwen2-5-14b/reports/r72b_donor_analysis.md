# openPangu-R-72B-2512 donor-candidate analysis

**Question:** if openPangu-R-72B-2512 were not trained from scratch, which existing model could it plausibly be derived from?

**Bottom line: no open model is a plausible weight-level donor.** R-72B's geometry (50 layers, hidden 4608, 64 Q / 4 KV heads) matches nothing — zero exact 4-tuple matches, zero 3-of-4 matches, and only two 2-of-4 matches (Qwen3-235B-A22B and Intern-S1, both 94 layers / 4096 hidden, both matching only the head counts). The from-scratch claim is consistent with everything observable, and the parsimonious explanation for the design is in-house: R-72B is a GQA little-sibling of openPangu-Ultra-MoE-718B on the same tokenizer and recipe.

Method: config.json / safetensors-index / README metadata fetched from 35+ HF repos (no weights downloaded, 0 weight bytes read), held to the same standards as the Pro MoE verdict — geometry must match for element-aligned probes; witnesses/anchors calibrate; card claims are not evidence; code/design inheritance is not weight evidence.

## Subject geometry (verified from official repo config + index)

50 layers (4 dense + 46 MoE), hidden 4608, 64 Q / 4 KV (GQA 16:1), head dims qk 192 (nope 128 + rope 64) / v 128 — partial RoPE on exactly 1/3 of dims as the README claims — parametric sink tokens (`param_sink_key/value`, 128-dim learned per-KV-head vectors), key-only K-Norm, sandwich norm, 80 routed experts × 1280 + 2 shared × 2560, top-8 aux-free routing (routed_scaling_factor 2.5), one MTP module (`model.layers.50.eh_proj/shared_head/enorm/hnorm`), vocab 153,600, rope_theta 25.6e6, 128k context, 143 GB bf16.

**Distinctive fingerprints:** the 12288-dim wide-Q (2.67× hidden) exists in no open model (max is Qwen3-Next at 2.0); the 128/64/128 head-dim trio is DeepSeek's MLA trio applied as plain GQA (no open model does this); and rope_theta 25.6e6 + vocab 153600 + byte-identical tokenizer are shared with exactly one other model family — openPangu's own Ultra-MoE-718B.

**Config-code lineage (not weight evidence):** `configuration_pangu_moe.py` carries a Qwen-team copyright header, same as the conceded Pro MoE code reuse. The MTP tensor names are byte-identical to DeepSeek-V3's.

**Mirror discrepancy worth recording:** the official gated config says rope_theta 25.6e6 / maxpos 131072 / `PanguProMoEV2ForCausalLM`; the FreedomIntelligence and QuantTaskForce mirrors carry rope_theta 10000 / maxpos 4096 / `PanguProMoEForCausalLM` with DeepSeek-style field names. Any future weight work must pin the official revision and re-run a Pro-MoE-style fidelity check.

## Candidate table (geometry: layers, hidden, Q, KV)

| Model | Geometry | Match | Notable shares with R-72B |
|---|---|---|---|
| openPangu-Ultra-MoE-718B | 61, 7680, 128, 128 MLA | 0/4 | vocab 153600, rope_theta, tokenizer bytes, routing constants, MTP, sandwich norm |
| Pangu Pro MoE 72B | 48, 5120, 40, 8 | 0/4 | tokenizer bytes, vocab base 153376 |
| **Qwen3-235B-A22B** | 94, 4096, 64, 4 | **2/4** | 64/4 heads exact, o_proj input 8192 exact, aux-free routing, Qwen code adjacency |
| Intern-S1 | 94, 4096, 64, 4 | 2/4 | head counts only |
| **gemma-2-27b** | 46, **4608**, 32, 16 | **1/4** | the only model anywhere with hidden 4608; partial-RoPE lineage |
| gpt-oss-120b/20b | 36, 2880, 64, 8 | 1/4 | 64 Q heads; sink-token concept (but scalar per-head vs Pangu's learned 128-dim vectors) |
| **DeepSeek-V3 family** | 61, 7168, 128, 128 MLA | 0/4 | routed_scaling 2.5, noaux_tc routing, identical MTP tensor names |
| ERNIE-4.5-21B | 28, 2560, 20, 4 | 1/4 | 4 KV heads, aux-free, 2 shared experts |
| ERNIE-4.5-300B | 54, 8192, 64, 8 | 1/4 | 64 Q heads, aux-free, MTP |
| GLM-4.5-Air / 4.6 | 46/92, 4096/5120, 96, 8 | 0/4 | partial RoPE, MTP |
| Qwen3-Next-80B | 48, 2048, 16, 2 | 0/4 | partial RoPE rotating exactly 64 dims/head; `mlp_only_layers` field name; wide-Q pattern |
| MiniMax-M1 / M2 | (80, 6144, 64, 8) / (62, 3072, 48, 8) | 1/4 / 0/4 | 64 Q heads; M2 has rotary_dim 64, QK-norm, MTP |
| Kimi-K2 / Kimi-Linear | MLA 7168 / 2304 | 0/4 | head-dim trio; MTP |
| Ling-Flash-2.0 / Ling-1T | 32, 4096, 32, 4 / 80, 8192, 64, 8 | 1/4 | 4 KV heads; partial RoPE |
| Hunyuan-A13B | 32, 4096, 32, 8 | 0/4 | QK-norm concept, dense_list |
| step3, TeleChat2-115B, Ling-1T, Qwen3-32B | — | 1/4 each | 64 Q heads only |
| Qwen3-30B-A3B, ERNIE-21B, Ling-Flash, StarCoder2-15B | — | 1/4 each | 4 KV heads only |
| OLMoE, DeepSeek-V2-Lite, Phi-4, granite-4.0, Apriel-1.5, Seed-OSS-36B, Mixtral-8x22B, Yi-1.5, gemma-3, internlm3, Mistral-Small | — | 0/4 | — |
| Nemotron-H (8B/47B) | hybrid Mamba MoE | — | excluded on architecture; configs 404'd at all plausible ids |
| Hunyuan-Large | 8192 (per public docs) | 0/4 | config endpoint serves a 17-byte artifact, not JSON |

## Feature-lineage map (design/code inheritance — not weight evidence)

- **Aux-free sigmoid routing (2.5 scaling, e_score_correction_bias):** DeepSeek-V3 `noaux_tc` — constants byte-level identical in config. ERNIE-4.5 independently aux-free.
- **MTP module:** DeepSeek-V3 — tensor names identical (`eh_proj`, `shared_head.head/norm`, `enorm`, `hnorm`).
- **Sink token:** gpt-oss `self_attn.sinks` is the closest precedent, but it's a per-head scalar logit bias; Pangu's is a learned 128-dim per-KV-head K/V vector with `param_sink_with_value` — its own parametrization.
- **Partial RoPE 1/3:** Gemma (`rope_pct`), Qwen3-Next (0.25 — also exactly 64 rotated dims), GLM-4.5 (0.5).
- **K-Norm:** QK-norm family (gpt-oss, MiniMax-M2, Hunyuan); key-only variant is Huawei's stated own cost reduction.
- **Sandwich norm, tokenizer, rope_theta, vocab:** in-family (Ultra-MoE-718B continuity).
- **`mlp_only_layers` + config copyright header:** Qwen adjacency.

Families Huawei was adjacent to: **DeepSeek (strongest), Qwen, gpt-oss, Gemma/partial-RoPE lineage, and its own Pangu line.**

## Feasibility ranking for a weight-level test

1. **Qwen3-235B-A22B** — only external toehold (64/4 exact, o_proj input 8192 exact, code adjacency). **No element-aligned gate is constructible** (hidden 4096 vs 4608, 94 vs 50 layers). Permutation-invariant probes only: per-head o_proj column-block canonical correlations, Qwen-family witness orientation. Anchor: Qwen3-235B → a known finetune (barely exists openly — this weakens the test materially). Per the Pro MoE case, the permutation-invariant/layer-statistic class saturates for unrelated same-architecture pairs and does not discriminate, so **a negative result is uninformable; only an anchor-level positive would mean anything. Power: LOW.** Cost: ~27 GB sparse ranged fetch (subject attention ~10 GB + Qwen3-235B attention ~17 GB).
2. **gemma-2-27b** — only hidden-4608 model. No shape matches at all; only quarantined demonstration-only instruments apply. Power: very low. Not worth running.
3. **DeepSeek-V3** — design lineage already fully established at code level without any fetch; MLA vs GQA leaves nothing weight-comparable (even expert widths differ: 2048 vs 1280). Power: very low.
4. **gpt-oss-120b** — sink parametrization difference already established from metadata. Power: none beyond metadata.
5. **In-family (Ultra-MoE-718B, Pro MoE)** — as negative control, not accusation: same tokenizer bytes and constants, but MLA 7680 / 5120 hidden mean no shape match either; even embedding widths differ so per-token cosine is undefined. No gate constructible.

Note: the brief's "~6 GB attention-only per side" underestimates the subject — its wide-Q attention is ~5.0B params ≈ 10 GB bf16 (13568×4608 qkv + 4608×8192 o per layer × 50).

## Plausibility verdict

**No candidate makes the from-scratch claim worth a full weight campaign.** Everything with a distinctive shared dimension is either in-family or fails 2+ core dims; every element-aligned instrument that carried the Pro MoE verdict is inapplicable because no two same-shaped tensors exist between R-72B and any candidate. A weight-preserving upcycle must keep donor shapes — the KAT/Pro MoE campaign proved drift-aware detection when shapes match — and no shape matches exist anywhere, so any hypothetical derivation would require shape-destroying surgery with no public precedent of a successful silent upcycle.

**Base rate:** unlike Pro MoE (which matched Qwen2.5-14B's geometry exactly, demanding a test), R-72B matches nothing exactly. Huawei demonstrably trains at scale on Ascend — openPangu-2.0 training code is public, a 718B MoE exists in the open line — and 24T tokens over 74B total is within documented capability. The prior for upcycling is far lower than it was for Pro MoE.

**Honest uncertainties:** only open models were surveyed; closed models (GPT, Grok, Doubao-large, Step-3 internals) are unverifiable; Hunyuan-Large and Nemotron-H configs could not be fetched but are excluded on documented architecture; an internal non-public Huawei dense intermediate with (50, 4608, 64, 4) cannot be excluded by external analysis — though that is not a public-accusation scenario. If a test must be run anyway, run rank-1 (Qwen3-235B) scoped as exploratory with the caveat stated up front.

Full table, evidence, and caveats: `r72b_donor_analysis.json` (same directory). Fetched configs preserved under `.scratch/pangu/store/donor_configs/`.

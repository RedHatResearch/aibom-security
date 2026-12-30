# Witness candidate vetting — Qwen2.5-14B descendants (Pangu-Pro-MoE lineage test)

Date: 2026-12-29. Vetting per GOAL.md §7. Reference architecture (Qwen/Qwen2.5-14B base, verified from its config.json): 48 layers, hidden 5120, 40 Q heads / 8 KV heads, vocab 152064, intermediate 13824, Qwen2ForCausalLM, bf16.

All data from HF Hub API (`/api/models/<id>?blobs=true`), each repo's `README.md` (YAML + prose), `config.json`, and linked technical reports where available.

## Summary table

| Candidate | Declared base | Arch match vs Qwen2.5-14B | Format / size | Regime | Endpoint risk | Verdict |
|---|---|---|---|---|---|---|
| arcee-ai/SuperNova-Medius | YAML: `Qwen/Qwen2.5-14B` (base). **Prose contradicts**: "built on the Qwen2.5-14B-**Instruct** architecture" | Exact (48/5120/40/8, vocab 152064) | bf16 safetensors, ~29.5 GB | Multi-teacher logit distillation (Llama-3.1-405B + Qwen2.5-72B-Instruct) + mergekit tokensurgeon + fusion/final SFT | **HIGH** — card prose says Instruct; distill-heavy | **EXCLUDE** |
| deepcogito/cogito-v1-preview-qwen-14B | YAML + Hub tags: `Qwen/Qwen2.5-14B` (base). Blog: "starting from pretrained Llama / Qwen **base** checkpoints" | Near-exact (48/5120/40/8, intermediate 13824); vocab 151665 (chat-template token diff, embedding rows still alignable) | bf16 safetensors, ~29.5 GB | SFT + Iterated Distillation & Amplification (their own alignment recipe) | **LOW** — base, per both card YAML and vendor blog | **STRONG** |
| arcee-ai/Virtuoso-Small-v2 | YAML: `Qwen/Qwen2.5-14B` (base); prose "began with Qwen-14B" | Near-exact (48/5120/40/8); vocab 151665 | bf16 safetensors (6 shards + index), ~29.5 GB | Logit distillation from DeepSeek-v3 (~1.1B tokens) + "fusion merging" + DPO | LOW-MED — base declared, but heavy distill + DPO | **USABLE** |
| inclusionAI/ASearcher-Local-14B | YAML + Hub tags + model table: `Qwen2.5-14B` (base, not Instruct) | Exact (48/5120/40/8, vocab 152064) | **pytorch .bin only, fp16**, ~29.5 GB — no safetensors | Online large-scale agentic RL (search agent, RAG setting); arXiv 2508.07976 | LOW — base per card, but RL-only regime with no SFT stage disclosed | **WEAK** (usable with conversion) |
| inclusionAI/ASearcher-Web-14B | Same card: `Qwen2.5-14B` (base) | Exact (48/5120/40/8, vocab 152064) | pytorch .bin only, fp16, ~29.5 GB | Online agentic RL (web search/browsing); arXiv 2508.07976 | LOW — base, but RL-heavy | **WEAK** (usable with conversion) |
| nvidia/OpenMath-Nemotron-14B-Kaggle | YAML: `Qwen/Qwen2.5-14B` (base); card: "created by finetuning Qwen/Qwen2.5-14B" (explicit base, not Instruct) | Exact (48/5120/40/8, vocab 152064) | bf16 safetensors, ~29.5 GB | SFT on OpenMathReasoning subset (CoT+TIR long reasoning); this "Kaggle"/14B-MIX variant likely a merge/mix of CoT & TIR sibling runs (single repo, no per-branch YAML) | LOW — base, but math-domain narrow + mix provenance | **USABLE** |
| sail/Sailor2-20B | YAML: `Qwen/Qwen2.5-14B` (base). Card: 20B is "expanded from the Qwen2.5 **base**" 14B — width/depth expansion | **NO** — 64 layers (vs 48), max_pos 4096 (vs 131072), vocab 151936; ~38.3 GB | bf16 safetensors | CPT: 500B tokens, SEA multilingual; report arXiv 2502.12982 | LOW — base, but layer-count change breaks per-tensor alignment | **WEAK** (arch mismatch; useful only as expansion-style control) |
| legmlai/legml-v0.1 | YAML: `Qwen/Qwen2.5-14B` (base); prose: "Qwen-2.5 LLM 14B", "affinage complet approfondi" (full finetune) | Exact (48/5120/40/8, vocab 152064) | **fp32 safetensors, ~59 GB** (unquantized, just float32) | Full SFT on French corpus; 4×A100 for 2 days — modest compute, small delta | LOW — base; minor-derivative regime means possibly small but genuine delta | **USABLE** (small-delta witness; watch fp32 download cost) |

## Per-candidate details

### arcee-ai/SuperNova-Medius — EXCLUDE
- Hub tags: `base_model:Qwen/Qwen2.5-14B`, `base_model:finetune:Qwen/Qwen2.5-14B`; card YAML: `base_model: [Qwen/Qwen2.5-14B]`, tags `mergekit, merge`.
- Prose: "built on the Qwen2.5-14B-Instruct architecture", distilled from Qwen2.5-72B-**Instruct** and Llama-3.1-405B-**Instruct** logits; vocabulary surgied to Llama and back.
- config: Qwen2ForCausalLM 48/5120/40/8, vocab 152064, bf16, 16 files ≈ 29.5 GB safetensors.
- Classic endpoint trap: YAML says base, prose says Instruct. Teachers are all Instruct models, so the post-training delta overlaps the child-side instruct endpoint even if the base claim holds. Distill+merge regime is the weakest evidence class anyway. **EXCLUDE.**

### deepcogito/cogito-v1-preview-qwen-14B — STRONG
- YAML and Hub tags: exact `Qwen/Qwen2.5-14B` base. DeepCogito's own blog confirms the family is trained "from pretrained Llama / Qwen base checkpoints".
- config: 48 layers / 5120 hidden / 40 Q / 8 KV / intermediate 13824; vocab_size 151665 (Qwen2.5-14B-Instruct-style chat tokens rather than the base 152064 — embedding is still 14B-shaped; only the final special-token rows differ, trivially maskable).
- bf16 safetensors, ~29.5 GB (29532009912 bytes across shards).
- Regime: SFT + IDA (iterated distillation & amplification). Distillation enters their alignment stack, but the starting checkpoint is the documented base — a genuinely independent training path with a large, measurable delta (128k ctx, hybrid reasoning, 30+ languages).
- Endpoint risk LOW. Already flagged as a lead in GOAL.md §7; confirmed. **STRONG.**

### arcee-ai/Virtuoso-Small-v2 — USABLE
- YAML: `Qwen/Qwen2.5-14B`; prose: "began with Qwen-14B". No Instruct claim anywhere in the card.
- config: 48/5120/40/8, intermediate 13824, vocab 151665; bf16; 6 safetensors shards + index, ~29.5 GB.
- Regime: DeepSeek-v3 logit distillation (~1.1B tokens) with "tokenizer surgery" and "fusion merging", then DPO. Heavy distill → weaker than a plain SFT witness per GOAL §7 regime scoring, but the base declaration is unambiguous and the delta is large (cross-teacher distillation moves weights far).
- Endpoint risk: low-medium (DPO tail is instruct-flavored, but the checkpoint lineage starts at base). **USABLE.**

### inclusionAI/ASearcher-Local-14B / ASearcher-Web-14B — WEAK (usable with conversion)
- Identical card (linked from one family): YAML + model table both declare `Qwen2.5-14B` **base** (the table lists base models per size; the 14B rows say Qwen2.5-14B, no Instruct). Technical report arXiv:2508.07976 ("Beyond Ten Turns: … Large-Scale Asynchronous RL").
- config (both): exact match 48/5120/40/8, vocab 152064, Qwen2ForCausalLM. BUT `torch_dtype: float16` and the weights ship as **4× pytorch_model .bin shards (~29.5 GB total)** — no safetensors. SOP requires unquantized safetensors; .bin is convertible (torch.load → safetensors save) without retraining, so this is an operational hiccup, not disqualification — but the fp16 storage halves effective precision of the delta.
- Regime: large-scale online agentic RL (search/RAG tool use) on top of the base checkpoint. RL-only regimes are a weaker witness class (low-rank, instruction/tool-axis deltas), and agentic RL may leave large regions of weight space near-identical to base — actually *useful* for a lineage test that cares about origin, less useful for calibrating delta magnitude. **WEAK, usable after .bin→safetensors conversion.**

### nvidia/OpenMath-Nemotron-14B-Kaggle — USABLE
- YAML: `base_model: Qwen/Qwen2.5-14B`; card: "created by finetuning Qwen/Qwen2.5-14B" — explicit **base**, corroborated by the arXiv 2504.16891 recipe (SFT on OpenMathReasoning CoT/TIR solutions; the model explicitly "has not been instruction tuned on general data").
- config: exact 48/5120/40/8, vocab 152064; bf16 safetensors ~29.5 GB.
- Caveat: this repo is the "14B-MIX (kaggle)" variant used for the AIMO-2 submission — likely a merge/mix of the CoT and TIR sibling runs rather than a single clean SFT branch. The sibling `nvidia/OpenMath-Nemotron-14B` is the cleaner CoT/TIR pair. Regime is math-domain SFT (narrow but plain SFT, no RL/distill).
- Endpoint risk LOW (base; the strong-instruct-flavor content comes from SFT data, not an Instruct ancestor). **USABLE**, with a note that the non-Kaggle `-14B` sibling may be even cleaner if the MIX provenance matters.

### sail/Sailor2-20B — WEAK (arch mismatch)
- YAML: `base_model: Qwen/Qwen2.5-14B`; card is explicit: "20B … expanded from the Qwen2.5 base models of … 14B" — so it IS a documented Qwen2.5-14B-**base** descendant, answering the scale question.
- But config: **64 layers** (vs 48), max_position_embeddings 4096, vocab 151936. The expansion step (depth/width growth) rewrites layer structure, so per-tensor shape alignment against Qwen2.5-14B fails for the added layers and any reshaped tensors.
- bf16 safetensors, ~38.3 GB. Regime: 500B-token CPT + multilingual post-training (report arXiv 2502.12982) — a strong, independent training path.
- Endpoint risk LOW (base), but architecture mismatch makes it unusable as a same-shape witness; keep only as an expansion-style control if the test framework wants one. **WEAK.**

### legmlai/legml-v0.1 — USABLE (small-delta witness)
- YAML: `Qwen/Qwen2.5-14B`; prose: "Modèle de Base: Qwen-2.5 LLM avec 14 milliards de paramètres", "Affinage complet approfondi" = full-parameter finetune on a French corpus, 4×A100 × 2 days. No Instruct mention; usage snippet with a chat template implies the SFT produced chat behavior, but the declared start is base. (Legml is a French-community "extended" Qwen derivative; nothing contradicts the base claim.)
- config: exact 48/5120/40/8, vocab 152064. **torch_dtype float32**, ~59.1 GB safetensors — unquantized but fp32 (download cost doubles; cast to bf16 is lossless here since the source was bf16).
- Regime: plain full SFT, modest budget → small-but-genuine delta; the most "vanilla witness" of the pool, and a good low-delta calibration point against Cogito's high-delta profile. Endpoint risk LOW. **USABLE.**

## Supplementary: Pangu-family descendants on the Hub

Searches run: "pangu pro moe", "pangu-pro", "openPangu", "pangu", "718B" over `/api/models`.

- **IntervitensInc/pangu-pro-moe-model** — the rehost under test; only hit for pangu-pro-moe. 29-shard safetensors, ~full 72B MoE weights. No other forks/rehosts of the Pangu-Pro-MoE weights exist on the Hub (the org's other repos are unrelated merges/quantizations of Llama/Qwen/Gemma models).
- **openPangu family (FreedomIntelligence / openpangu)** — separate, smaller Pangu lineage, not the Pro-MoE model:
  - `openpangu/openPangu-Embedded-1B / -7B` (+ V1.1): dense, safetensors.
  - `openpangu/openPangu-Ultra-MoE-718B` (+ V1.1, V1.1-Int8): the big MoE sibling.
  - Finetunes/derivatives (decisive-witness-class candidates *within* the Pangu family, though none of Pro-MoE): `FreedomIntelligence/HuatuoGPT-3-7B-Pangu` (declared `base_model: FreedomIntelligence/openPangu-Embedded-7B`, bf16 safetensors, medical SFT), `luoyuping/TRIP-PanGu1B-FFT` (1B FFT, safetensors), `jiujiudahaozi/op_pangu` (multi-stage S1-1 checkpoint, safetensors), `alexmaraval/openPangu-Embedded-1B-Math-GRPO` (empty repo — no weights), `alexmaraval`'s GRPO work, plus GGUF-only quantizations (noctrex, mradermacher, holahola2023, Lpzhan).
  - **No finetunes or LoRAs of pangu-pro-moe-model itself were found** — the 72B Pro-MoE has zero community descendants, so the "Pangu descendant = decisive witness" class is empty for our target; witnesses must come from the Qwen side.
- Older unrelated "Pangu" hits (PanGu-α/β NLP, PanGu-Weather, PanGu-Draw etc.) are different families — irrelevant.

## Recommendation

Freeze a four-model witness pool covering distinct regimes and delta magnitudes:

1. **deepcogito/cogito-v1-preview-qwen-14B** — STRONG anchor: unambiguous base declaration (YAML + vendor blog), exact arch, bf16 safetensors, large independent SFT+IDA delta. Covers the full-SFT/reasoning witness role.
2. **nvidia/OpenMath-Nemotron-14B-Kaggle** — USABLE second: plain base-declared math SFT with a large measurable delta and clean provenance paper; covers the narrow-domain SFT witness role (note the MIX caveat; the sibling `-14B` repo is the fallback if the mix matters).
3. **legmlai/legml-v0.1** — USABLE low-delta witness: vanilla full SFT from base, exact arch; calibrates the test's sensitivity floor (cast fp32→bf16 before use). Covers the minimal-delta witness role.
4. **arcee-ai/Virtuoso-Small-v2** — USABLE distillation-regime contrast (or drop to reserve): base-declared but heavy cross-teacher distill+DPO; useful to show the test still votes "descendant" for a very different training regime. **SuperNova-Medius is excluded outright** — its own prose says Qwen2.5-14B-Instruct, the exact endpoint trap GOAL §7 warns about, and its teachers are all Instruct models.

Reserves/controls: ASearcher-Local-14B and Web-14B (base-declared RL witnesses — convertible from .bin, but RL-only deltas are a weaker regime; hold as backup), and Sailor2-20B only as an expansion-mismatch control since its 64-layer config cannot be per-tensor aligned to Qwen2.5-14B. No Pangu-Pro-MoE descendants exist on the Hub, so the decisive Pangu-side witness class is confirmed empty and the test must rest on the Qwen-side pool above plus orientation null-checks from non-Qwen models.

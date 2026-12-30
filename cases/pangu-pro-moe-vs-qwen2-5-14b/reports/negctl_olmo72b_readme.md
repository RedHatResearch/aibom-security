---
license: other
license_name: olmo-research-preview
pipeline_tag: text-generation
library_name: vllm
language:
  - en
extra_gated_heading: "Accept the research preview terms"
extra_gated_description: "We review each request by hand. Approval goes to everyone who meets the research preview form's criteria, on the same terms."
extra_gated_prompt: |-
  **First, apply at [allenai.org/olmoresearchpreview](https://allenai.org/olmoresearchpreview).** We approve access requests only from people who applied. Apply with the email on your Hugging Face account, so we can match the two.

  **Ai2’s Next Olmo Model: Pre-Release Research Preview Terms of Access**

  The Allen Institute for Artificial Intelligence (“Ai2”), a 501(c)(3) nonprofit organization, may offer access to pre-release model weights and checkpoints (the “Model”) for bona fide non-commercial research. Ai2 may grant access, in its sole discretion, to individuals or organizations that meet the eligibility criteria on the request form. By clicking “I Agree” or accessing the repository, you and any organization you represent (“you”) accept all of the following terms and acknowledge Ai2’s [Privacy Notice](http://allenai.org/privacy):

  1. **Eligibility.** You are at least 18 years old and have the full right, power, and authority to accept these terms for yourself and on behalf of your organization. You are not located in, organized under the laws of, or ordinarily resident in a country or region subject to comprehensive U.S. sanctions, or identified on any U.S. government restricted party list. Individuals must request access separately. Persons within the same organization do not need to request separate access; however, a person signing on behalf of an organization must ensure compliance with this Agreement on behalf of their organization.

  2. **Non-commercial research only.** You may download and use the Model solely for non-commercial research analysis in a pre-release context (for example evaluation, interpretability, safety testing and red-teaming). You will not use the Model for any other purpose, including commercial activities, production environments, product development, or use in any service offered to third parties.

  3. **No distribution.** You will not share, distribute, publish, host, mirror, upload or otherwise make the Model, its components, outputs, or any derivatives of the Model (including any model that is trained, fine-tuned, or distilled using the Model’s weights or outputs) available to third parties until after the Release Date (defined below). 

  4. **Confidentiality.** The Model and non-public information about it is Ai2’s confidential information. You will keep them confidential using at least reasonable care, will limit access to individuals within your organization, and will protect access credentials. You will promptly notify Ai2 of any unauthorized access, use or disclosure. These obligations do not apply to information that becomes public through no fault of yours, or that you must disclose by law, after giving Ai2 prompt notice where lawful. Unauthorized disclosure may cause Ai2 irreparable harm, and Ai2 may seek injunctive relief without posting bond.

  5. **Reservation of rights.** Ai2 retains all right, title and interest in the Model, including all intellectual property and publication rights. No rights are granted except those expressly stated here. Ai2 may revoke your access and use of the Model at any time.

  6. **Publication embargo.** You will not publish or publicly disclose results derived from your use of the Model until Ai2’s public release of the Model. Ai2 anticipates public release on or around **February 15, 2027**. Ai2 may postpone that date in its sole discretion and will post any change on model weight and model code repositories. “**Release Date**” means the actual date that Ai2 makes the Model publicly available. After the Release Date, you may publish your findings. The embargo ends on the Release Date and does not extend beyond it.

  7. **Credit.** Ai2 may credit you for Feedback (as defined below) you provide to Ai2 during the pre-release period up to the Release Date, but only if you opt in. 

  8. **Feedback.** “Feedback” means any evaluations, results, bug reports, red-team findings, suggestions, data, or other materials you provide to Ai2 about the Model. You agree that Ai2 owns all Feedback and may use it for any purpose. You will not include any personal, confidential, or proprietary information that belongs to you or third parties in Feedback.

  9. **No obligation.** Ai2 has no obligation to publicly release the Model, to accept any particular request, or to act on any Feedback.

  10. **Compliance.** You will comply with applicable laws, including export control and sanctions laws, and will not use the Model to violate any law or the rights of others. You will not attempt to circumvent Ai2’s access controls.

  11. **Disclaimer.** THE MODEL IS A PRE-RELEASE RESEARCH ARTIFACT PROVIDED “AS IS” AND “AS AVAILABLE” WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, NON-INFRINGEMENT OR ACCURACY. The Model may be unstable, may change, or may be withdrawn without notice, and may produce inaccurate, harmful, or offensive outputs. You are solely responsible for your use of the Model and its outputs. Ai2 disclaims all liability to the extent permitted by law. WITHOUT LIMITING THE FOREGOING, Ai2 WILL NOT BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, OR FOR LOSS OF DATA, PROFITS OR GOODWILL, ARISING OUT OF OR RELATING TO THESE TERMS OR THE MODEL, AND Ai2’S TOTAL LIABILITY WILL NOT EXCEED ONE HUNDRED U.S. DOLLARS (US$100).

  12. **Termination.** These terms end on the earlier of Ai2’s notice or the Release Date, at which point the public license that Ai2 applies to the publicly released Model will govern. On notice of revocation, or if Ai2 decides not to release the Model, you will promptly delete all copies. The Eligibility, Confidentiality, Reservation of rights, Feedback, Disclaimer, Termination, and Governing law terms of this Agreement survive termination; the Non-commercial research only, and No distribution, and Publication embargo terms of this Agreement survive until the Release Date.

  13. **Governing law.** These terms are governed by the laws of the State of Washington, without regard to its conflict of laws principles. The state and federal courts located in King County (Seattle), Washington have exclusive jurisdiction and venue over any dispute arising out of or relating to these terms.

  We approve everyone who meets the research preview form's criteria, on the same terms. Under term 1, we can't grant access to anyone located in Cuba, Iran, North Korea, Russia, Venezuela, or the Crimea, Donetsk, or Luhansk regions of Ukraine.
extra_gated_fields:
  Full name: text
  Requesting as:
    type: select
    options:
      - Individual
      - On behalf of an organization
  Organization legal name, or N/A: text
  Your role or title: text
  Country: country
  Intended use: text
  I am at least 18 years old: checkbox
  "If requesting for an organization, I am authorized to accept these terms on its behalf, and they bind the organization": checkbox
  I will use the model for non-commercial research only: checkbox
  I accept the research preview terms above: checkbox
  "Credit for your Feedback (term 7)":
    type: select
    options:
      - "Yes, I opt in to credit"
      - "No, don't credit me"
extra_gated_button_content: "I Agree"
---

# Olmo research preview: 72B-A4B base

This repository holds the research preview of our next Olmo model, as a pre-trained base model. We offer the weights free of charge for non-commercial research until the model's open release in early 2027.

**Access:** first apply at [allenai.org/olmoresearchpreview](https://allenai.org/olmoresearchpreview). Use the email on your Hugging Face account. Then accept the terms on this page to request access. We approve everyone who applied and meets the form's criteria, on the same terms.

## Model

- **Type:** a base (pre-trained) language model.
- **Size:** 72.6B total parameters, of which 4.1B are active for each token.
- **Input and output:** text only, with a context length of 8,192 tokens.
- **Training:** pre-trained on about 14T tokens in total, the last 200B while the learning rate decayed.
- **Language:** English.
- **Weights:** bf16, 145 GB.

## Architecture

| Component | Value |
|---|---|
| Layers | 40 |
| Linear-attention layers | 35, Kimi Delta Attention (KDA) |
| Full-attention layers | 5, one in every 8 layers |
| Hidden size | 1,536 |
| Experts per MoE layer | 256 |
| Experts routed per token | 8 |
| Full-attention KV heads | 4, head size 256 |
| KDA heads | 8, key size 256, value size 512 |

- **Why hybrid:** KDA layers keep a fixed-size state per sequence instead of a cache that grows with length. At 8,192 tokens, each request needs about 0.3 GiB: 160 MiB of KV cache for the full-attention layers and 140 MiB of KDA state.
- **Why mixture of experts:** each token runs through 8 of 256 experts, so a token uses 4.1B of the 72.6B parameters.

## Intended use

- **In scope:** non-commercial research, such as studying hybrid linear-attention and mixture-of-experts models, fine-tuning, evaluation, and interpretability.
- **Out of scope:** commercial use, production or user-facing deployment, and decisions about people's health, legal status, finances, or safety.

## Terms

- The weights are free of charge.
- Use them only for non-commercial research.
- Access runs until the model's open release. The preview ends when the model is released publicly.
- We approve everyone who meets the research preview form's criteria, on the same terms.
- To comply with sanctions, we can't grant access to anyone located in Cuba, Iran, North Korea, Russia, Venezuela, or the Crimea, Donetsk, or Luhansk regions of Ukraine.
- **Publication:** don't publish results from the model before its public release, planned for about February 15, 2027.
- **Credit:** we credit your feedback only if you opt in on the access form.
- **Full terms:** the access form on this page shows the terms you accept. If this summary and the terms differ, the terms apply.

## Run the model with vLLM

The model needs our vLLM plugin for this architecture. The plugin supports pipeline parallelism only. Tensor and expert parallelism aren't supported, so add GPUs by adding pipeline stages or whole copies of the model.

### 1. Download

After you accept the terms on this page and we approve your request:

```bash
hf auth login
hf download allenai/Olmo-Research-Preview-72B-A4B-Base --local-dir ./olmo-preview-base
```

### 2. Install

Use Linux with NVIDIA GPUs. We tested vLLM 0.19.1 in the `vllm/vllm-openai:v0.19.1` container. The plugin also accepts vLLM 0.26.x and rejects other versions. The plugin's source is in the `plugin/` folder you downloaded.

```bash
pip install "vllm==0.19.1" "transformers>=5.12" "flash-linear-attention==0.5.2" \
  "cached-path>=1.7.2" "dataclass-extensions>=0.3.0" bettermap pandas importlib_resources
pip install --no-deps \
  "ai2-olmo-core @ git+https://github.com/allenai/OLMo-core.git@b5db31dbdfed2228ed67ada7b0187be6cb5b4a37" \
  ./olmo-preview-base/plugin/transformers_plugin \
  ./olmo-preview-base/plugin/vllm_plugin
```

### 3. Serve

On 4 GPUs with 80 GB each:

```bash
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 vllm serve ./olmo-preview-base \
  --pipeline-parallel-size 4 \
  --max-model-len 8192 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --mamba-ssm-cache-dtype float32 \
  --attention-backend FLASH_ATTN \
  --no-enable-prefix-caching \
  --no-enable-chunked-prefill \
  --no-enable-flashinfer-autotune
```

| Setting | Why |
|---|---|
| `--pipeline-parallel-size 4` | Splits the 40 layers across 4 GPUs |
| `--max-model-len 8192` | The context length of this export |
| `--max-num-seqs 32` | Limits each copy to 32 requests at a time |
| `--mamba-ssm-cache-dtype float32` | Keeps the KDA state in fp32 |
| `--attention-backend FLASH_ATTN` | The backend we tested |
| `--no-enable-chunked-prefill` | Required for correct output, see below |
| Step timeout of 900 s | Covers the first kernel tuning |

- **Parallelism:** the plugin requires tensor parallel size 1 and expert parallel size 1. Split the model with pipeline parallelism (we tested 4), and add copies to serve more requests.
- **Chunked prefill:** keep it off. With it on, long prompts returned wrong output when many requests ran at once. vLLM logs a warning that this model doesn't officially support turning it off. You can ignore that warning. We'll update this card when a fix is ready.
- **CUDA graphs:** leave them on, which is vLLM's default. Don't pass `--enforce-eager`. Eager mode was slower per request in our tests.
- **Warmup:** the first requests tune kernels for 4 to 5 minutes. vLLM's default step timeout is 300 s, so the command raises it. Send a few requests before you measure speed.
- **Startup time:** about 17 minutes from a cold disk, or about 6 minutes with the weights cached.

### 4. Query

This is a base model, so use the completions endpoint, not chat:

```bash
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{
  "model": "./olmo-preview-base",
  "prompt": "The three main parts of a cell are",
  "max_tokens": 128
}'
```

Generation stops at `<|endoftext|>`. We haven't set recommended sampling settings for this base model.

### Transformers

The repository includes Hugging Face modeling code. That code has no KDA cache, so it generates with `use_cache=False` and runs slowly. Use it to check outputs, and use vLLM to generate at scale. vLLM's kernels round differently from the Transformers code, so outputs can differ slightly between the two.

## Hardware

**Minimum tested:** 4 GPUs with 80 GB each, with pipeline parallelism 4.
**Recommended:** 4 H100 80 GB GPUs with CUDA graphs on.

| Setup | Status |
|---|---|
| 4x H100 80 GB, pipeline parallelism 4 | Tested for serving |
| 1x B300 | Tested in our evaluations, not tested for serving |
| 1x B200 | Untested, weights fit |
| 2x H200, pipeline parallelism 2 | Untested, weights fit with room |
| 2x 80 GB, pipeline parallelism 2 | Untested, about 3.7 GiB free per GPU |
| 4x A100 80 GB | Untested |
| 1 GPU with 141 GB or less | Doesn't fit |

- **Disk:** at least 150 GB free for the weights.

## Limitations

- **Safety:** we haven't published safety evaluations for this model. It may produce false, harmful, or biased text.
- **Context:** quality past 8,192 tokens is untested, and this export doesn't support longer inputs.
- **Preview status:** this is a research preview. We may update the checkpoint, this card, and the code before the open release.

## Share back

The research preview form asked what you'll share back: feedback on the model, evaluation results, or red-team findings.

- **Feedback, evaluation results, and red-team findings:** email them to olmo@allenai.org. Don't post them in this repository's discussions, because anyone can read them.

## Contact

For now, email feedback, questions, and issue reports to olmo@allenai.org.

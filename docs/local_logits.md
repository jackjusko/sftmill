# Local llama.cpp trace generation and token probabilities

The local workflow adds GGUF-based trace generation while keeping sftmill tasks and the existing teacher-backed sftmill generate command unchanged.

## Install and run

Install sftmill as usual. The llama.cpp source is pinned inside the package; its server is compiled into the user cache only when generate-local is run for the first time. A CMake installation and C++ compiler are required. CPU is the default build. Use --gpu-backend cuda, hip, metal, or vulkan when the matching build toolchain is installed.

~~~bash
pip install -e .

sftmill generate-local \
  --tasks tasks.jsonl \
  --model /models/model.gguf \
  --out local_sft/
~~~

This writes ordinary SFT JSONL rows for accepted trace tasks. Trajectory tasks are skipped. One rollout is generated per task, and multi-turn traces receive one assistant response per user turn.

Add --probs-out to write a linked Parquet sidecar. Install its optional dependency first:

~~~bash
pip install -e '.[logits]'

sftmill generate-local \
  --tasks tasks.jsonl \
  --model /models/model.gguf \
  --out local_sft/ \
  --probs-out local_probabilities.parquet \
  --temperature 0.8 \
  --top-p 0.95 \
  --seed 17
~~~

Use a GGUF-embedded chat template by default. For a model without one, pass a built-in llama.cpp template name or a Jinja template file with --chat-template. Generation fails with a clear error if no template is available.

## Probability sidecar

Each Parquet row represents one assistant response turn and links to its SFT example by example_id; task_id, group_id, and turn_index are also recorded. The row stores the serialized context, raw generated text, the assistant text saved into SFT, and token-position records.

Each token position contains:

- The generated target token_id and its full-vocabulary target_logprob as FP32.
- Up to 256 candidate top_token_ids and their full-vocabulary probabilities as FP16.
- tail_mass as FP32. It is the residual after FP16 encoding, so top candidates plus tail sum to one. The target score is annotation and is not added again to the distribution.

The server is asked for probabilities before sampling filters. Temperature, top-p, and seed control answer generation but do not change the saved probability distribution. EOS is retained when llama.cpp returns it in the generated token-probability sequence.

The adjacent .manifest.json records the run ID, GGUF filename and SHA-256, llama.cpp commit/build information, vocabulary size, chat-template fingerprint, build backend, and decoding settings.

## Setup prompt

See [AGENT_SETUP_PROMPT.md](../AGENT_SETUP_PROMPT.md) for a copy-ready interactive setup prompt covering the whole repository and its optional local workflow.

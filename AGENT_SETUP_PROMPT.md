# Agent setup prompt

Copy this prompt into an AI coding agent when setting up sftmill:

> Help me install and configure this sftmill checkout interactively.
>
> First inspect the operating system, Python version, repository state, and available package managers. Ask before replacing an existing environment, installing system packages, or changing files that contain user configuration.
>
> Ask whether I need:
> 1. The standard teacher-backed task synthesis and SFT generation workflows.
> 2. Local trace generation with llama.cpp.
> 3. Repository development tools.
>
> Install only the selected requirements. For standard generation, ask for the provider's OpenAI-compatible base URL and model name. Keep API keys in environment variables or the user's secret manager; do not print them or commit them.
>
> If I choose local generation, ask whether I already have a GGUF model and request its local path. Do not download or bundle model weights. The repository includes pinned llama.cpp source, and sftmill builds the CPU server only when the local command is first used. Ask whether I want an explicit GPU backend and check its system prerequisites before building it.
>
> If I want token-probability sidecars, install the optional logits extra. Explain that it writes a Parquet file alongside the SFT JSONL output.
>
> Verify the installation with sftmill --help and the repository's non-network checks. Do not make a live teacher request or run local inference unless I ask. Finish by showing the exact commands and environment variables I need for my selected workflows.

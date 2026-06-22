---
title: PromptCanvas
emoji: 🎨
colorFrom: indigo
colorTo: teal
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

# PromptCanvas

PromptCanvas is an agent-assisted generative AI application that turns a short Chinese or English idea into an improved text-to-image prompt and then generates an image with a Diffusers pipeline. It combines an LLM-compatible prompt engineering layer, an offline fallback, and an interactive Gradio interface.

![PromptCanvas SD-Turbo example](examples/promptcanvas_sd_turbo_seed42.png)

The example above was generated locally with `stabilityai/sd-turbo`, seed 42, at 512 × 512 resolution.

## Demo workflow

### Step 1 — Enter an image idea

Write a short idea in Chinese or English, choose a visual style, and select a prompt enhancer.

![Step 1: Enter an image idea in PromptCanvas](picture/step1.png)

### Step 2 — Refine it with the local LLM

Local Qwen transforms the original idea into a detailed English diffusion prompt without requiring an API key.

![Step 2: Local Qwen prompt enhancement](picture/step2.png)

### Step 3 — Generate the image

The refined prompt is sent to the real Diffusers backend. This demonstration uses `stabilityai/sd-turbo` on an NVIDIA GPU with seed 42.

![Step 3: SD-Turbo image generation result](picture/step3.png)

## Features

- Credential-free local Qwen GPU inference plus OpenRouter, OpenAI-compatible, and Ollama prompt enhancement
- Credential-free rule-based prompt enhancement fallback
- Real local text-to-image generation through Hugging Face Diffusers
- Fast default `stabilityai/sd-turbo` pipeline for NVIDIA GPUs
- Seed, step, resolution, style, and model controls
- Explicitly labeled demo backend for UI testing without model weights
- Lazy model loading and one-click GPU memory release

## System architecture

```mermaid
flowchart LR
    U[User idea] --> UI[Gradio UI]
    UI --> PE{Prompt enhancer}
    PE -->|API available| LLM[OpenRouter / OpenAI / Ollama]
    PE -->|Offline or API error| RULES[Rule-based enhancer]
    LLM --> P[Refined prompt]
    RULES --> P
    P --> B{Image backend}
    B --> DIFF[Diffusers / SD-Turbo]
    B --> DEMO[Labeled demo preview]
    DIFF --> UI
    DEMO --> UI
```

The UI calls plain Python service functions. The LLM layer uses the OpenAI-compatible chat-completions data format and automatically falls back to deterministic prompt rules. The image layer loads model weights only on the first real generation, keeping startup lightweight.

## Local installation (recommended)

An NVIDIA GPU with approximately 8 GB or more VRAM is recommended. The submitted project was designed for an RTX 3090 and Python 3.11.

```bash
git clone https://github.com/ron941/PromptCanvas.git
cd PromptCanvas
conda create -n promptcanvas python=3.11 -y
conda activate promptcanvas
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:7860>. On first use, Diffusers downloads the selected model from Hugging Face. Later runs use the local cache.

The explicit CUDA 12.4 PyTorch command is compatible with the tested lab driver. If your machine uses a different CUDA version, select the matching command from the official PyTorch installer. The version constraint in `requirements.txt` prevents an accidental upgrade to a wheel requiring a newer driver.

To use an LLM, either paste an API key into the optional UI field or export an environment variable:

```bash
export OPENROUTER_API_KEY="your-key"
export OPENROUTER_MODEL="openai/gpt-4o-mini"
python app.py
```

No API key is required for Local Qwen or the offline prompt enhancer. Local Qwen downloads `Qwen/Qwen2.5-1.5B-Instruct` on first use and then runs on the available GPU. API keys entered in the interface are used for that request only and are not written to disk.

## Running modes

| Mode | Purpose | Model required? | Valid diffusion result? |
|---|---|---:|---:|
| Diffusers (real model) | Final demonstration and normal use | Yes | Yes |
| Demo preview (no model) | Test UI and fallback behavior | No | No |

The demo preview is visibly watermarked to avoid presenting it as model inference. Use the Diffusers backend in the assignment recording.

## Model notes

The default `stabilityai/sd-turbo` model is configured for 1–4 steps and guidance scale 0. For a regular Stable Diffusion model, PromptCanvas automatically uses guidance scale 7.5 and the negative prompt. Model licenses and access requirements are governed by their respective Hugging Face model pages.

If GPU 0 is busy, select another GPU before launching:

```bash
CUDA_VISIBLE_DEVICES=3 python app.py
```

## Tests

Core tests do not download model weights:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Hugging Face Spaces

Create a Gradio Space and upload this repository. The included README metadata identifies `app.py` as the entry point. CPU Spaces can run the UI and demo backend, but practical Diffusers generation should use a GPU Space. Add API keys only through Space secrets.

## Submission checklist

- [ ] Run the real Diffusers backend successfully
- [ ] Record a short interaction or capture a clear screenshot
- [ ] Replace repository placeholders with the public GitHub URL
- [ ] Keep `WORKFLOW_LOG.md` in the repository
- [ ] Submit `<StudentID>_HW7.txt` and `<StudentID>_HW7.mp4` or `.png`

## Responsible use

Do not generate unlawful, deceptive, privacy-invasive, or harmful content. Generated results can contain model biases and artifacts and should be reviewed before publication.

## Acknowledgements

Built with Gradio, Hugging Face Diffusers, PyTorch, and an AI-agent-assisted development workflow for the Deep Generative Models final assignment.

# Agent Collaboration Workflow Log

## Project summary

**Project:** PromptCanvas — LLM-assisted prompt refinement and diffusion image generation  
**Development date:** 2026-06-22  
**Agent tool:** OpenAI Codex in an IDE/CLI workspace  
**Human role:** Product owner, system architect, runtime verifier, and final reviewer  
**Agent role:** Requirements analysis, architecture proposal, code generation, documentation, and test assistance

This file records the AI-assisted workflow required by the assignment. It intentionally summarizes key prompts instead of including secrets, machine-specific credentials, or an unedited full transcript.

## Phase 1 — Ideation and planning

### Human context / key prompt

> Review the final homework requirements and help choose a reliable implementation and deployment strategy. Development can use a local RTX 3090; source code will be on GitHub; Gradio may be deployed to Hugging Face Spaces, but the submission must not depend entirely on free cloud GPU availability.

### Agent contribution

Codex extracted the required deliverables: a functional interactive application, source and dependency files, README, independent workflow log, and a demonstration video or screenshot. It proposed **PromptCanvas**, combining LLM prompt engineering with text-to-image diffusion. The plan prioritized a reproducible local demo because online deployment was optional and subject to cold starts and GPU quotas.

### Human decision

The scope was constrained to inference rather than training or fine-tuning. A local GPU demonstration is the primary deliverable; Hugging Face Spaces is an optional deployment target.

## Phase 2 — Architecture and task decomposition

### Key prompt

> Implement it quickly as a complete assignment project. It should remain demonstrable if an API or image model is temporarily unavailable.

### Agent-generated architecture

1. Gradio receives a short Chinese or English idea.
2. A selected OpenAI-compatible LLM rewrites it into an English diffusion prompt.
3. If credentials, network, or the API are unavailable, deterministic style-aware rules perform the enhancement.
4. A lazy-loaded Diffusers pipeline generates the final image on GPU.
5. A visibly labeled non-diffusion preview keeps UI paths testable without downloading weights.

### API data exchange

The LLM integration uses an OpenAI-compatible request:

```json
{
  "model": "provider-specific-model",
  "messages": [
    {"role": "system", "content": "image prompt design instructions"},
    {"role": "user", "content": "style and original idea"}
  ],
  "temperature": 0.7,
  "max_tokens": 180
}
```

The internal image service accepts a refined prompt, model ID, seed, inference steps, width, and height and returns a PIL image plus backend metadata.

## Phase 3 — Code generation and implementation

### Agent-generated components

- `prompt_enhancer.py`: provider selection, chat-completions request, timeout/error handling, and offline fallback
- Local `Qwen/Qwen2.5-1.5B-Instruct` inference for credential-free LLM prompt enhancement
- `image_generator.py`: lazy pipeline cache, CUDA/CPU selection, deterministic seeding, turbo-model settings, demo preview, and memory release
- `app.py`: Gradio interface and event wiring
- `tests/test_core.py`: offline prompt and deterministic preview tests
- Dependency and environment definitions for Python 3.11

### Technical bottlenecks and resolutions

| Bottleneck | Agent-assisted resolution |
|---|---|
| System Python was 3.13, which can be incompatible with parts of the ML stack | Use an isolated Python 3.11 Conda environment |
| Loading a diffusion model at import time makes startup fragile | Lazy-load and cache the pipeline on the first generation |
| LLM credentials may be missing during grading | Provide a style-aware offline enhancer and automatic API-error fallback |
| Free CPU deployment is too slow for practical diffusion | Keep local GPU as the verified path and make Spaces optional |
| A fallback image might be mistaken for AI inference | Label and watermark the preview explicitly as “NOT DIFFUSION” |
| Turbo and standard diffusion pipelines require different guidance behavior | Detect `turbo` model IDs; use guidance 0 for turbo and 7.5 plus a negative prompt otherwise |
| Unbounded PyTorch installation selected a CUDA 13 wheel unsupported by the lab's CUDA 12.4 driver | Cap PyTorch below 2.7 and install the official PyTorch 2.6 CUDA 12.4 wheel |

### Debugging and verification actions

The agent checked available GPUs and found multiple 24 GB RTX 3090 devices. It inspected Conda availability, selected Python 3.11, compiled the Python sources, ran offline unit tests, and launched the Gradio app for a startup smoke test. A final real-model run is recorded below when performed.

## Phase 4 — Interface and documentation

Codex generated a two-column Gradio interface with separate prompt and image stages, optional provider configuration, examples, reproducibility controls, status messages, and model-memory release. It also drafted installation, architecture, deployment, testing, safety, and submission instructions in `README.md`.

## Final verification record

Fill or update this table after the final demonstration run:

| Check | Result |
|---|---|
| Offline prompt enhancement | Passed (`pytest`) |
| Demo preview determinism | Passed (`pytest`) |
| Gradio startup | Passed on `127.0.0.1:7867`; config exposed 37 UI components |
| Real `stabilityai/sd-turbo` generation | Passed on RTX 3090, CUDA 12.4, 512 × 512, seed 42, 2 steps |
| Demonstration material | Completed: three workflow screenshots in `picture/` |
| Public GitHub URL | `https://github.com/ron941/PromptCanvas` |

## Reflection

The agent accelerated scaffolding and defensive integration, while the human retained control over scope, runtime resources, provider credentials, output review, and submission. The most useful design decision was separating the prompt and image backends behind fallbacks: failures remain visible and understandable instead of crashing the complete application.

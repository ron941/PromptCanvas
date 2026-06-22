"""Prompt enhancement with OpenAI-compatible APIs and an offline fallback."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import requests


STYLE_HINTS = {
    "Photorealistic": "photorealistic, natural skin and materials, cinematic lighting, realistic depth of field",
    "Digital Art": "highly detailed digital art, expressive composition, polished concept art",
    "Anime": "anime illustration, clean linework, vivid colors, expressive visual storytelling",
    "Watercolor": "delicate watercolor painting, textured paper, soft pigment blooms, elegant brushwork",
    "3D Render": "high-end 3D render, physically based materials, global illumination, crisp details",
}

SYSTEM_PROMPT = """You are an expert prompt designer for text-to-image diffusion models.
Rewrite the user's idea as one concise English image prompt. Preserve the subject and intent,
then add concrete details about composition, environment, lighting, color, camera/viewpoint,
and visual quality. Do not add explanations, labels, quotation marks, or safety commentary.
Return only the final prompt, under 90 words."""

LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_LOCAL_MODELS: dict[str, tuple[object, object]] = {}
_LOCAL_LOCK = threading.Lock()


@dataclass(frozen=True)
class EnhancementResult:
    prompt: str
    source: str
    note: str


def rule_based_enhance(idea: str, style: str) -> str:
    """Create a useful prompt without network access or credentials."""
    clean = " ".join(idea.strip().split())
    if not clean:
        raise ValueError("Please enter an image idea first.")
    style_hint = STYLE_HINTS.get(style, STYLE_HINTS["Digital Art"])
    return (
        f"{clean}, {style_hint}, balanced composition, clear focal subject, "
        "rich environmental details, harmonious color palette, professional lighting, "
        "high visual clarity, no text, no watermark"
    )


def _provider_config(provider: str, api_key: str, model: str) -> tuple[str, str, str]:
    provider = provider.lower()
    if provider == "openrouter":
        return (
            "https://openrouter.ai/api/v1/chat/completions",
            api_key or os.getenv("OPENROUTER_API_KEY", ""),
            model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        )
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
        return f"{base}/chat/completions", api_key or "ollama", model or os.getenv("OLLAMA_MODEL", "llama3.2")
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    return (
        f"{base}/chat/completions",
        api_key or os.getenv("OPENAI_API_KEY", ""),
        model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


def _local_llm_enhance(idea: str, style: str, model: str) -> EnhancementResult:
    """Run a small instruction-tuned LLM locally without API credentials."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model or os.getenv("LOCAL_LLM_MODEL", LOCAL_MODEL)
    if model_id not in _LOCAL_MODELS:
        with _LOCAL_LOCK:
            if model_id not in _LOCAL_MODELS:
                tokenizer = AutoTokenizer.from_pretrained(model_id)
                llm = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto",
                )
                _LOCAL_MODELS[model_id] = (tokenizer, llm)
    tokenizer, llm = _LOCAL_MODELS[model_id]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Style: {style}\nIdea: {idea.strip()}"},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt").to(llm.device)
    with torch.inference_mode():
        output = llm.generate(
            **inputs,
            max_new_tokens=140,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    content = tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip().strip('"')
    if not content:
        raise ValueError("The local LLM returned an empty prompt.")
    return EnhancementResult(content, f"local LLM: {model_id}", "Local GPU prompt enhancement succeeded.")


def enhance_prompt(
    idea: str,
    style: str = "Digital Art",
    provider: str = "Rule-based (offline)",
    api_key: str = "",
    model: str = "",
) -> EnhancementResult:
    """Enhance an idea, falling back safely if an API is unavailable."""
    fallback = rule_based_enhance(idea, style)
    normalized = provider.lower()
    if normalized.startswith("rule"):
        return EnhancementResult(fallback, "offline rules", "No API was used.")
    if normalized.startswith("local"):
        try:
            return _local_llm_enhance(idea, style, model.strip())
        except Exception as exc:
            return EnhancementResult(fallback, "offline fallback", f"Local LLM unavailable ({type(exc).__name__}); rules were used.")

    provider_id = "openrouter" if "openrouter" in normalized else "ollama" if "ollama" in normalized else "openai"
    url, resolved_key, resolved_model = _provider_config(provider_id, api_key.strip(), model.strip())
    if provider_id != "ollama" and not resolved_key:
        return EnhancementResult(fallback, "offline fallback", f"No {provider_id} API key was found.")

    headers = {"Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}
    if provider_id == "openrouter":
        headers.update({"HTTP-Referer": "https://github.com/", "X-Title": "PromptCanvas"})
    payload = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Style: {style}\nIdea: {idea.strip()}"},
        ],
        "temperature": 0.7,
        "max_tokens": 180,
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip().strip('"')
        if not content:
            raise ValueError("The API returned an empty prompt.")
        return EnhancementResult(content, f"{provider_id}: {resolved_model}", "LLM enhancement succeeded.")
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        return EnhancementResult(fallback, "offline fallback", f"LLM unavailable ({type(exc).__name__}); rules were used.")

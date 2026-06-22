"""PromptCanvas Gradio application."""

from __future__ import annotations

import os
import random

import gradio as gr

from image_generator import DEFAULT_MODEL, clear_model_cache, generate_demo, generate_diffusion
from prompt_enhancer import enhance_prompt


EXAMPLES = [
    ["一隻穿著太空衣的橘貓，在月球咖啡店沖咖啡", "Digital Art"],
    ["A quiet Taiwanese alley after summer rain, scooters and warm shop lights", "Photorealistic"],
    ["漂浮在雲海上的古老圖書館，鯨魚從窗外游過", "Anime"],
]


def do_enhance(idea, style, provider, api_key, model):
    try:
        result = enhance_prompt(idea, style, provider, api_key, model)
        return result.prompt, f"✅ **Prompt source:** {result.source}  \n{result.note}"
    except Exception as exc:
        return "", f"❌ {exc}"


def do_generate(prompt, backend, model_id, seed, steps, width, height):
    try:
        actual_seed = random.randint(0, 2**31 - 1) if int(seed) < 0 else int(seed)
        if backend == "Diffusers (real model)":
            result = generate_diffusion(prompt, model_id, actual_seed, steps, width, height)
        else:
            result = generate_demo(prompt, actual_seed, width, height)
        status = f"✅ **{result.backend}**  \nSeed: `{result.seed}` · {result.note}"
        return result.image, status, result.seed
    except Exception as exc:
        return None, f"❌ **Generation failed:** {type(exc).__name__}: {exc}", seed


CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
.hero {padding: 26px; border-radius: 22px; background: linear-gradient(125deg,#111827,#312e81 58%,#0f766e); color: white; margin-bottom: 18px;}
.hero h1 {font-size: 2.3rem; margin: 0 0 6px 0;}
.hero p {opacity: .86; margin: 0;}
.status {min-height: 58px;}
"""


with gr.Blocks(css=CSS, title="PromptCanvas") as demo:
    gr.HTML("<div class='hero'><h1>🎨 PromptCanvas</h1><p>From a rough idea to an AI-refined prompt and a generated image.</p></div>")
    with gr.Row():
        with gr.Column(scale=5):
            idea = gr.Textbox(label="1 · Your idea", lines=4, placeholder="Describe the image you want—in Chinese or English…")
            with gr.Row():
                style = gr.Dropdown(["Photorealistic", "Digital Art", "Anime", "Watercolor", "3D Render"], value="Digital Art", label="Visual style")
                provider = gr.Dropdown(["Local Qwen (GPU, no API key)", "Rule-based (offline)", "OpenRouter", "OpenAI-compatible", "Ollama (local)"], value="Local Qwen (GPU, no API key)", label="Prompt enhancer")
            with gr.Accordion("Optional LLM settings", open=False):
                api_key = gr.Textbox(label="API key (never saved)", type="password")
                llm_model = gr.Textbox(label="Model override", placeholder="Leave empty for provider default")
            enhance_btn = gr.Button("✨ Enhance prompt", variant="primary")
            refined = gr.Textbox(label="2 · Refined diffusion prompt", lines=6)
            prompt_status = gr.Markdown(elem_classes="status")
            gr.Examples(EXAMPLES, inputs=[idea, style], label="Try an example")

        with gr.Column(scale=5):
            output = gr.Image(label="3 · Generated image", type="pil", height=520)
            with gr.Row():
                backend = gr.Radio(["Diffusers (real model)", "Demo preview (no model)"], value="Diffusers (real model)", label="Image backend")
                model_id = gr.Textbox(value=os.getenv("DIFFUSION_MODEL", DEFAULT_MODEL), label="Hugging Face model ID")
            with gr.Accordion("Generation settings", open=False):
                with gr.Row():
                    seed = gr.Number(value=42, precision=0, label="Seed (-1 = random)")
                    steps = gr.Slider(1, 30, value=2, step=1, label="Inference steps")
                with gr.Row():
                    width = gr.Dropdown([512, 768], value=512, label="Width")
                    height = gr.Dropdown([512, 768], value=512, label="Height")
            with gr.Row():
                generate_btn = gr.Button("🚀 Generate image", variant="primary")
                clear_btn = gr.Button("Release model memory")
            image_status = gr.Markdown("Ready. The first real generation downloads model weights.", elem_classes="status")

    enhance_btn.click(do_enhance, [idea, style, provider, api_key, llm_model], [refined, prompt_status])
    generate_btn.click(do_generate, [refined, backend, model_id, seed, steps, width, height], [output, image_status, seed])
    clear_btn.click(clear_model_cache, outputs=image_status)


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )

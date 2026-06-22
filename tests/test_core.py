from image_generator import generate_demo
from prompt_enhancer import enhance_prompt, rule_based_enhance


def test_rule_based_prompt_preserves_idea():
    result = rule_based_enhance("a red fox", "Watercolor")
    assert "a red fox" in result
    assert "watercolor" in result.lower()


def test_offline_enhancer_metadata():
    result = enhance_prompt("a city in the clouds", provider="Rule-based (offline)")
    assert result.source == "offline rules"
    assert len(result.prompt) > 30


def test_demo_backend_is_deterministic():
    first = generate_demo("a tiny moon", seed=7, width=512, height=512)
    second = generate_demo("a tiny moon", seed=7, width=512, height=512)
    assert first.image.tobytes() == second.image.tobytes()
    assert first.image.size == (512, 512)
    assert "no diffusion" in first.note.lower()

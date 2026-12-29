from __future__ import annotations

from persona_distiller.config import default_channel_id
from persona_distiller.llm import resolve_channel_for_request


def _config(default_channel: str = "auto", *, include_ai_key: bool = True) -> dict:
    deepseek = {
        "type": "openai_compatible",
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_required": True,
    }
    if include_ai_key:
        deepseek["api_key"] = "test-deepseek-key"
    return {
        "app": {"default_channel": default_channel},
        "channels": {
            "local": {
                "type": "heuristic",
                "label": "Local rules",
                "model": "rule-based",
            },
            "openai": {
                "type": "openai_compatible",
                "label": "OpenAI",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4.1-mini",
                "api_key_required": True,
            },
            "deepseek": deepseek,
        },
    }


def test_auto_default_prefers_configured_ai_over_local() -> None:
    config = _config("auto")
    assert default_channel_id(config) == "deepseek"
    channel_id, channel = resolve_channel_for_request(config, None)
    assert channel_id == "deepseek"
    assert channel["model"] == "deepseek-chat"


def test_auto_default_falls_back_to_local_without_configured_ai() -> None:
    config = _config("auto", include_ai_key=False)
    assert default_channel_id(config) == "local"
    channel_id, _ = resolve_channel_for_request(config, None)
    assert channel_id == "local"


def test_explicit_channel_is_respected_and_unconfigured_ai_falls_back() -> None:
    config = _config("local")
    assert default_channel_id(config) == "local"

    config["app"]["default_channel"] = "deepseek"
    assert default_channel_id(config) == "deepseek"

    config["app"]["default_channel"] = "openai"
    assert default_channel_id(config) == "deepseek"

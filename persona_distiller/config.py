from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "api.yaml"
ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_PATTERN.sub(lambda match: os.environ.get(match.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if path is None and not config_path.exists():
        example_path = config_path.with_name("api.example.yaml")
        if example_path.exists():
            config_path = example_path
    if not config_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("配置文件顶层必须是 YAML 映射")
    config = _expand_env(raw)
    config.setdefault("app", {})
    config.setdefault("llm", {})
    channels = config.setdefault("channels", {})
    if not isinstance(channels, dict) or not channels:
        raise ValueError("配置文件中至少需要一个 channels 渠道")
    if "local" not in channels:
        channels["local"] = {
            "type": "heuristic",
            "label": "本地规则（无需 API）",
            "model": "rule-based",
        }
    config["_config_path"] = str(config_path.resolve())
    return config


def resolve_api_key(channel: dict[str, Any]) -> str:
    env_name = channel.get("api_key_env")
    if env_name and ENV_NAME_PATTERN.fullmatch(str(env_name)):
        if os.environ.get(str(env_name)):
            return str(os.environ[str(env_name)]).strip()
    inline = channel.get("api_key")
    if inline:
        return str(inline).strip()
    # 兼容用户在 api_key_env 中误填真实密钥的情况；只在值明显不是环境变量名时启用。
    if env_name and not ENV_NAME_PATTERN.fullmatch(str(env_name)) and _looks_like_literal_key(str(env_name)):
        return str(env_name).strip()
    return ""


def _looks_like_literal_key(value: str) -> bool:
    clean = value.strip()
    if len(clean) < 16 or any(char.isspace() for char in clean) or "/" in clean:
        return False
    if clean.startswith(("sk-", "sk_", "AIza", "gsk_", "xai-")):
        return True
    return any(char.isdigit() for char in clean) and any(char in "-_" for char in clean)


def is_channel_configured(channel: dict[str, Any]) -> bool:
    channel_type = str(channel.get("type", "openai_compatible"))
    if channel_type == "heuristic":
        return True
    if channel.get("api_key_required", True) is False:
        return bool(channel.get("base_url") and channel.get("model"))
    return bool(resolve_api_key(channel))


def public_channels(config: dict[str, Any]) -> list[dict[str, Any]]:
    channels: list[dict[str, Any]] = []
    for channel_id, channel in config.get("channels", {}).items():
        if not isinstance(channel, dict):
            continue
        raw_env = str(channel.get("api_key_env") or "")
        safe_key_env = raw_env if ENV_NAME_PATTERN.fullmatch(raw_env) else ""
        channels.append(
            {
                "id": channel_id,
                "label": channel.get("label", channel_id),
                "type": channel.get("type", "openai_compatible"),
                "model": channel.get("model", ""),
                "base_url": channel.get("base_url", ""),
                "description": channel.get("description", ""),
                "configured": is_channel_configured(channel),
                "key_env": safe_key_env,
            }
        )
    return channels


def default_channel_id(config: dict[str, Any]) -> str:
    channels = config.get("channels", {})
    if not isinstance(channels, dict) or not channels:
        return "local"
    requested = str((config.get("app") or {}).get("default_channel") or "auto").strip()
    if requested.lower() != "auto" and requested in channels:
        channel = channels[requested]
        if isinstance(channel, dict):
            channel_type = str(channel.get("type", "openai_compatible")).lower()
            if channel_type == "heuristic" or is_channel_configured(channel):
                return requested
    for channel_id, channel in channels.items():
        if not isinstance(channel, dict):
            continue
        channel_type = str(channel.get("type", "openai_compatible")).lower()
        if channel_type == "heuristic" or str(channel_id) == "local":
            continue
        if is_channel_configured(channel):
            return str(channel_id)
    return "local"

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .config import default_channel_id, resolve_api_key


class LLMError(RuntimeError):
    """User-facing error raised by an AI channel."""


def call_chat(
    channel_id: str,
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    *,
    history: Optional[list[dict[str, str]]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    channels = config.get("channels", {})
    if channel_id not in channels:
        raise LLMError(f"未知的 API 渠道：{channel_id}")
    channel = channels[channel_id]
    channel_type = str(channel.get("type", "openai_compatible")).lower()
    if channel_type == "heuristic":
        raise LLMError("本地规则渠道不调用远程 API")

    api_key = resolve_api_key(channel)
    if channel.get("api_key_required", True) and not api_key:
        env_name = channel.get("api_key_env") or "API_KEY"
        raise LLMError(f"渠道 {channel_id} 未配置密钥，请设置环境变量 {env_name}")

    llm_config = config.get("llm", {})
    timeout = float(channel.get("timeout_seconds", llm_config.get("timeout_seconds", 90)))
    temperature_value = float(
        temperature
        if temperature is not None
        else channel.get("temperature", llm_config.get("temperature", 0.2))
    )
    max_tokens_value = int(
        max_tokens
        if max_tokens is not None
        else channel.get("max_tokens", llm_config.get("max_tokens", 4096))
    )
    model = str(channel.get("model") or "")
    label = str(channel.get("label") or channel_id)
    conversation = _normalize_history(history)
    conversation.append({"role": "user", "content": user_prompt})

    if channel_type == "openai_compatible":
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}, *conversation],
            "temperature": temperature_value,
            "max_tokens": max_tokens_value,
        }
        payload = _merge_extra_body(payload, channel.get("extra_body"))
        headers = _channel_headers(channel, {"Content-Type": "application/json"})
        if api_key:
            header_name = str(channel.get("api_key_header") or "Authorization")
            prefix = str(channel.get("api_key_prefix", "Bearer "))
            headers[header_name] = f"{prefix}{api_key}" if prefix else api_key
        url = _openai_url(str(channel.get("base_url") or "https://api.openai.com/v1"))
        response = _request_json(url, payload, headers, timeout, label, api_key)
        return _extract_openai_text(response, label)

    if channel_type == "anthropic":
        anthropic_messages = _coalesce_conversation(conversation)
        payload = {
            "model": model,
            "max_tokens": max_tokens_value,
            "temperature": temperature_value,
            "system": system_prompt,
            "messages": anthropic_messages,
        }
        payload = _merge_extra_body(payload, channel.get("extra_body"))
        headers = _channel_headers(
            channel,
            {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": str(channel.get("anthropic_version") or "2023-06-01"),
            },
        )
        url = _anthropic_url(str(channel.get("base_url") or "https://api.anthropic.com"))
        response = _request_json(url, payload, headers, timeout, label, api_key)
        return _extract_anthropic_text(response, label)

    if channel_type == "gemini":
        contents = [
            {
                "role": "model" if item["role"] == "assistant" else "user",
                "parts": [{"text": item["content"]}],
            }
            for item in _coalesce_conversation(conversation)
        ]
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature_value,
                "maxOutputTokens": max_tokens_value,
            },
        }
        payload = _merge_extra_body(payload, channel.get("extra_body"))
        headers = _channel_headers(channel, {"Content-Type": "application/json"})
        url = _gemini_url(
            str(channel.get("base_url") or "https://generativelanguage.googleapis.com/v1beta"),
            model,
            api_key,
        )
        response = _request_json(url, payload, headers, timeout, label, api_key)
        return _extract_gemini_text(response, label)

    raise LLMError(f"不支持的渠道类型：{channel_type}")


def _normalize_history(history: Optional[list[dict[str, str]]]) -> list[dict[str, str]]:
    if not isinstance(history, list):
        return []
    result: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            result.append({"role": role, "content": content})
    return result


def _coalesce_conversation(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for item in messages:
        if result and result[-1]["role"] == item["role"]:
            result[-1]["content"] = result[-1]["content"] + "\n\n" + item["content"]
        else:
            result.append(dict(item))
    return result


def _channel_headers(
    channel: dict[str, Any], base_headers: dict[str, str]
) -> dict[str, str]:
    headers = dict(base_headers)
    custom = channel.get("headers")
    if isinstance(custom, dict):
        for key, value in custom.items():
            if value is not None:
                headers[str(key)] = str(value)
    return headers


def _merge_extra_body(
    payload: dict[str, Any], extra: Any
) -> dict[str, Any]:
    if not isinstance(extra, dict):
        return payload
    merged = dict(payload)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def _openai_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if re.search(r"/v\d+(?:beta)?$", base):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _anthropic_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/messages"):
        return base
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


def _gemini_url(base_url: str, model: str, api_key: str) -> str:
    base = base_url.rstrip("/")
    if ":generateContent" in base:
        url = base
    else:
        safe_model = urllib.parse.quote(model, safe=":.-_")
        url = f"{base}/models/{safe_model}:generateContent"
    if api_key:
        separator = "&" if "?" in url else "?"
        url += f"{separator}key={urllib.parse.quote(api_key, safe='')}"
    return url


def _request_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    label: str,
    api_key: str,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = _read_http_error(exc)
        detail = detail.replace(api_key, "***") if api_key else detail
        raise LLMError(f"{label} 返回 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        reason = str(exc.reason)
        if api_key:
            reason = reason.replace(api_key, "***")
        raise LLMError(f"无法连接 {label}: {reason}") from exc
    except TimeoutError as exc:
        raise LLMError(f"{label} 请求超时（{timeout:.0f}s）") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{label} 返回了非 JSON 响应") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"{label} 返回结构异常")
    return parsed


def _read_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:
        return exc.reason or "请求失败"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:400].strip() or str(exc.reason)
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)[:400]
    if isinstance(error, str):
        return error[:400]
    return str(payload)[:400]


def _extract_openai_text(response: dict[str, Any], label: str) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError(f"{label} 响应中没有 choices")
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        content = "".join(parts)
    if not content:
        raise LLMError(f"{label} 返回内容为空")
    return str(content)


def _extract_anthropic_text(response: dict[str, Any], label: str) -> str:
    blocks = response.get("content")
    if not isinstance(blocks, list):
        raise LLMError(f"{label} 响应中没有 content")
    parts = [
        str(block.get("text"))
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
    ]
    if not parts:
        raise LLMError(f"{label} 返回内容为空")
    return "\n".join(parts)


def _extract_gemini_text(response: dict[str, Any], label: str) -> str:
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LLMError(f"{label} 响应中没有 candidates")
    candidate = candidates[0]
    content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
    parts = content.get("parts", []) if isinstance(content, dict) else []
    texts = [str(part.get("text")) for part in parts if isinstance(part, dict) and part.get("text")]
    if not texts:
        raise LLMError(f"{label} 返回内容为空")
    return "".join(texts)


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for start_match in re.finditer(r"\{", cleaned):
        start = start_match.start()
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError("模型响应不是有效的 JSON 对象")


def resolve_channel_for_request(
    config: dict[str, Any], channel_id: Optional[str]
) -> tuple[str, dict[str, Any]]:
    channels = config.get("channels", {})
    selected = channel_id or default_channel_id(config)
    if selected not in channels:
        raise LLMError(f"未知的 API 渠道：{selected}")
    return selected, channels[selected]


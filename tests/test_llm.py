from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from persona_distiller.analyzer import distill_chat, merge_ai_profile
from persona_distiller.config import load_config
from persona_distiller.config import public_channels, resolve_api_key
from persona_distiller.llm import (
    LLMError,
    call_chat,
    extract_json_object,
)
from persona_distiller.parsers import parse_chat_text


def _ai_profile_payload(target: str) -> dict[str, Any]:
    attributes = {
        "name": {"value": target, "confidence": 0.85, "evidence": [f"我叫{target}"]},
        "gender": {"value": "男", "confidence": 0.9, "evidence": ["我是男生"]},
        "age": {"value": "27 岁", "confidence": 0.9, "evidence": ["我今年27岁"]},
        "identity": {"value": "独立开发者", "confidence": 0.8, "evidence": ["我是独立开发者"]},
        "occupation": {"value": "独立开发者", "confidence": 0.82, "evidence": ["我是独立开发者"]},
        "location": {"value": "成都", "confidence": 0.8, "evidence": ["我住在成都"]},
        "education": {"value": "本科", "confidence": 0.7, "evidence": ["我本科毕业"]},
        "family": {"value": "独生子", "confidence": 0.8, "evidence": ["我是独生子"]},
        "relationship": {"value": "单身", "confidence": 0.85, "evidence": ["我目前单身"]},
        "sexual_orientation": {"value": "未明确提及", "confidence": 0.1, "evidence": []},
        "personality": {"value": "偏内向、直接", "confidence": 0.75, "evidence": ["我比较内向"]},
        "hobbies": {"value": "写代码、看纪录片", "confidence": 0.8, "evidence": ["我平时喜欢看纪录片"]},
        "lifestyle": {"value": "经常熬夜", "confidence": 0.75, "evidence": ["我经常熬夜"]},
        "routine": {"value": "晚间活跃", "confidence": 0.65, "evidence": ["晚上精神比较好"]},
        "values": {"value": "看重自由", "confidence": 0.7, "evidence": ["我觉得自由最重要"]},
        "social_style": {"value": "慢热", "confidence": 0.7, "evidence": ["我比较慢热"]},
    }
    return {
        "display_name": target,
        "overview": "一位偏内向、直接的独立开发者，喜欢在晚上工作。",
        "attributes": attributes,
        "speech_style": {
            "summary": "短句为主，语气直接，偶尔自嘲。",
            "tone_tags": ["直接", "冷静", "偶尔幽默"],
            "catchphrases": ["写代码去了", "确实"],
            "sentence_patterns": ["短句为主", "少用感叹号"],
            "punctuation_habits": ["句末常不加标点"],
            "laughing_style": ["hhh"],
            "vocabulary": ["部署", "重构"],
            "example_quotes": ["写代码去了", "这个方案确实可以"],
        },
        "sticker_style": {
            "summary": "偶尔用猫猫表情包缓解严肃语气。",
            "emoji_usage": ["很少用 Emoji"],
            "favorite_emojis": ["[旺柴]"],
            "sticker_habit": ["在吐槽后发表情包"],
            "sticker_triggers": ["自嘲或结束话题时"],
        },
    }


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    mode = "ok"
    captured: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).captured.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "custom": self.headers.get("X-Custom-Header"),
                "body": body,
            }
        )
        if type(self).mode == "error":
            self._send(500, {"error": {"message": "fake upstream failure"}})
            return
        prompt = body["messages"][-1]["content"]
        target = "张三" if "请蒸馏聊天对象：张三" in prompt else "李四"
        profile = _ai_profile_payload(target)
        if type(self).mode == "malformed":
            content = "这不是 JSON"
        else:
            content = "```json\n" + json.dumps(profile, ensure_ascii=False) + "\n```"
        self._send(
            200,
            {
                "id": "chatcmpl-test",
                "choices": [{"message": {"role": "assistant", "content": content}}],
            },
        )

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start_fake_server() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}/v1"


def _chat_text() -> str:
    return """2025-01-01 21:00:00 张三
我叫张三，我是独立开发者
2025-01-01 21:01:00 李四
好厉害
2025-01-01 21:02:00 张三
我今年27岁，我目前单身，我住在成都
2025-01-01 21:03:00 张三
我平时喜欢看纪录片，我经常熬夜
2025-01-01 21:04:00 张三
[动画表情]
"""


def test_call_chat_openai_compatible() -> None:
    server, base_url = _start_fake_server()
    _FakeOpenAIHandler.captured.clear()
    _FakeOpenAIHandler.mode = "ok"
    try:
        config = load_config()
        config["channels"]["fake"] = {
            "type": "openai_compatible",
            "label": "Fake",
            "base_url": base_url,
            "model": "fake-model",
            "api_key": "test-secret",
            "api_key_required": True,
            "headers": {"X-Custom-Header": "persona-test"},
            "extra_body": {"top_p": 0.8},
        }
        response = call_chat("fake", config, "system", "请蒸馏聊天对象：张三")
        assert "张三" in response
        captured = _FakeOpenAIHandler.captured[0]
        assert captured["path"] == "/v1/chat/completions"
        assert captured["auth"] == "Bearer test-secret"
        assert captured["custom"] == "persona-test"
        assert captured["body"]["model"] == "fake-model"
        assert captured["body"]["top_p"] == 0.8
        assert captured["body"]["messages"][0]["role"] == "system"
    finally:
        server.shutdown()
        server.server_close()


def test_distill_chat_with_ai_merges_local_stats_and_parallelizes() -> None:
    server, base_url = _start_fake_server()
    _FakeOpenAIHandler.captured.clear()
    _FakeOpenAIHandler.mode = "ok"
    try:
        config = load_config()
        config["channels"]["fake"] = {
            "type": "openai_compatible",
            "label": "Fake AI",
            "base_url": base_url,
            "model": "fake-model",
            "api_key": "test-secret",
            "api_key_required": True,
        }
        result = parse_chat_text(_chat_text())
        output = distill_chat(result, ["张三", "李四"], "fake", config)
        assert output["meta"]["ai_used"] is True
        assert output["meta"]["ai_success_count"] == 2
        assert len(_FakeOpenAIHandler.captured) == 2
        profiles = {profile["speaker"]: profile for profile in output["profiles"]}
        zhang = profiles["张三"]
        assert zhang["source"] == "ai"
        assert zhang["display_name"] == "张三"
        assert zhang["attributes"]["age"]["value"] == "27 岁"
        assert zhang["attributes"]["occupation"]["value"] == "独立开发者"
        assert zhang["attributes"]["sexual_orientation"]["value"] == "未明确提及"
        assert zhang["stats"]["total_messages"] == 4
        assert zhang["stats"]["hourly_activity"][21] == 4
        assert zhang["speech_style"]["sticker_habit"]["count"] == 1
        assert zhang["speech_style"]["catchphrases"][0]["text"] == "写代码去了"
        assert any(item["text"] == "[动画表情]" for item in zhang["speech_style"]["sticker_habit"]["favorites"])
        assert "你现在扮演「张三」" in zhang["system_prompt"]
    finally:
        server.shutdown()
        server.server_close()


def test_ai_failure_falls_back_to_local() -> None:
    server, base_url = _start_fake_server()
    _FakeOpenAIHandler.mode = "error"
    try:
        config = load_config()
        config["channels"]["fake"] = {
            "type": "openai_compatible",
            "label": "Fake AI",
            "base_url": base_url,
            "model": "fake-model",
            "api_key": "test-secret",
            "api_key_required": True,
        }
        result = parse_chat_text(_chat_text())
        output = distill_chat(result, ["张三"], "fake", config)
        assert output["meta"]["ai_used"] is False
        assert output["profiles"][0]["source"] == "heuristic_fallback"
        assert output["meta"]["warnings"]
        assert "fake upstream failure" in output["profiles"][0]["fallback_reason"]
    finally:
        server.shutdown()
        server.server_close()


def test_malformed_ai_json_falls_back_to_local() -> None:
    server, base_url = _start_fake_server()
    _FakeOpenAIHandler.mode = "malformed"
    try:
        config = load_config()
        config["channels"]["fake"] = {
            "type": "openai_compatible",
            "label": "Fake AI",
            "base_url": base_url,
            "model": "fake-model",
            "api_key": "test-secret",
            "api_key_required": True,
        }
        result = parse_chat_text(_chat_text())
        output = distill_chat(result, ["张三"], "fake", config)
        assert output["profiles"][0]["source"] == "heuristic_fallback"
        assert output["profiles"][0]["fallback_reason"]
    finally:
        server.shutdown()
        server.server_close()


def test_extract_json_object_handles_fences_and_prose() -> None:
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('结果如下：{"a": {"b": 2}} 希望有帮助') == {"a": {"b": 2}}


def test_merge_ai_profile_requires_evidence_for_sensitive_fields() -> None:
    local = distill_chat(
        parse_chat_text(_chat_text()), ["李四"], "local", load_config()
    )["profiles"][0]
    ai = _ai_profile_payload("李四")
    ai["attributes"]["sexual_orientation"] = {
        "value": "同性恋",
        "confidence": 0.95,
        "evidence": [],
    }
    merged = merge_ai_profile(ai, local)
    assert merged["attributes"]["sexual_orientation"]["value"] == "未明确提及"


def test_missing_api_key_raises_clear_error() -> None:
    config = load_config()
    config["channels"]["no_key"] = {
        "type": "openai_compatible",
        "label": "No Key",
        "base_url": "http://127.0.0.1:9/v1",
        "model": "x",
        "api_key_env": "PERSONA_DISTILLER_TEST_MISSING_KEY",
        "api_key_required": True,
    }
    try:
        call_chat("no_key", config, "s", "u")
        raise AssertionError("should have raised")
    except LLMError as exc:
        assert "PERSONA_DISTILLER_TEST_MISSING_KEY" in str(exc)


def test_literal_key_in_api_key_env_is_used_but_never_exposed() -> None:
    secret = "sk-test-inline-key-1234567890"
    config = load_config()
    config["channels"]["inline_case"] = {
        "type": "openai_compatible",
        "label": "Inline",
        "base_url": "http://127.0.0.1:9/v1",
        "model": "x",
        "api_key_env": secret,
        "api_key_required": True,
    }
    assert resolve_api_key(config["channels"]["inline_case"]) == secret
    public = next(item for item in public_channels(config) if item["id"] == "inline_case")
    assert public["configured"] is True
    assert public["key_env"] == ""
    assert secret not in json.dumps(public, ensure_ascii=False)


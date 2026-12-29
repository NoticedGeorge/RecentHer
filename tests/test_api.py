from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

from persona_distiller.config import (
    is_channel_configured,
    load_config,
    public_channels,
    resolve_api_key,
)
from persona_distiller.server import create_server


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def running_server():
    config = load_config()
    server = create_server(config, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _request(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _json_request(
    url: str,
    payload: dict[str, Any] | None = None,
    method: str = "POST",
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8") if payload is not None else None
    status, _, raw = _request(
        url,
        method=method,
        data=body,
        headers={"Content-Type": "application/json"} if body else {},
    )
    return status, json.loads(raw.decode("utf-8"))


def test_static_frontend_and_channels_api(running_server: str) -> None:
    status, headers, html_body = _request(f"{running_server}/")
    assert status == 200
    assert "text/html" in headers["Content-Type"]
    assert "聊天人格蒸馏器" in html_body.decode("utf-8")
    assert "RecentHer" in html_body.decode("utf-8")

    status, headers, js_body = _request(f"{running_server}/dist/main.js")
    assert status == 200
    assert "javascript" in headers["Content-Type"]
    assert len(js_body) > 1000

    status, headers, css_body = _request(f"{running_server}/styles.css")
    assert status == 200
    assert "text/css" in headers["Content-Type"]
    assert b"--accent" in css_body

    status, headers, head_body = _request(f"{running_server}/dist/main.js", method="HEAD")
    assert status == 200
    assert "javascript" in headers["Content-Type"]
    assert head_body == b""

    status, payload = _json_request(f"{running_server}/api/channels", method="GET")
    assert status == 200
    channel_ids = {channel["id"] for channel in payload["channels"]}
    assert payload["default_channel"] in channel_ids
    assert payload["config_path"] == "config/api.yaml"
    assert any(channel["id"] == "local" for channel in payload["channels"])
    serialized = json.dumps(payload)
    assert "api_key\"" not in serialized
    assert "sk-" not in serialized


def test_parse_analyze_and_export_flow(running_server: str) -> None:
    sample = (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes()
    status, _, raw = _request(
        f"{running_server}/api/parse?filename=chat_demo.txt",
        method="POST",
        data=sample,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert status == 200
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["parse_id"]
    assert parsed["total_messages"] == 38
    assert parsed["sample_size"] == 38
    assert parsed["sample_threshold"] == 1000
    assert parsed["sample_low"] is True
    assert any("样本量偏低" in warning for warning in parsed["warnings"])
    assert {item["name"] for item in parsed["participants"]} == {"陈默", "林夏"}
    assert "parse_id" in parsed

    status, analysis = _json_request(
        f"{running_server}/api/analyze",
        {
            "parse_id": parsed["parse_id"],
            "speakers": ["陈默", "林夏"],
            "channel": "local",
        },
    )
    assert status == 200
    assert analysis["analysis_id"]
    assert len(analysis["profiles"]) == 2
    assert analysis["meta"]["ai_used"] is False
    assert analysis["meta"]["sample_low"] is True
    assert analysis["meta"]["sample_threshold"] == 1000
    assert analysis["profiles"][0]["speaker"] == "陈默"

    profile = analysis["profiles"][0]
    assert profile["confidence_factors"]["sample_low"] is True
    assert profile["confidence_factors"]["adjusted_score"] == profile["confidence"]
    status, _, raw = _request(
        f"{running_server}/api/export",
        method="POST",
        data=json.dumps({"profile": profile, "format": "md"}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    text = raw.decode("utf-8")
    assert "# 陈默 人物画像" in text
    assert "## 心理画像" in text
    assert "依恋模式" in text
    assert "荣格八维功能倾向" in text
    assert "近三周每日第一印象" in text
    assert "按周重要记忆" in text
    assert "说话方式" in text
    assert "表情包与 Emoji" in text

    status, _, raw = _request(
        f"{running_server}/api/export",
        method="POST",
        data=json.dumps({"profile": profile, "format": "yaml"}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    assert yaml.safe_load(raw.decode("utf-8"))["speaker"] == "陈默"


def test_paste_json_parse_and_error_handling(running_server: str) -> None:
    content = "张三：你好\n李四：你好呀\n张三：今天吃什么\n"
    status, parsed = _json_request(
        f"{running_server}/api/parse",
        {"content": content, "filename": "pasted.txt"},
    )
    assert status == 200
    assert parsed["total_messages"] == 3
    assert parsed["encoding"] == "utf-8 (pasted)"

    status, error = _json_request(
        f"{running_server}/api/analyze",
        {"parse_id": parsed["parse_id"], "speakers": ["不存在"], "channel": "local"},
    )
    assert status == 400
    assert "不在聊天记录中" in error["error"]

    status, error = _json_request(f"{running_server}/api/parse", {"content": "   "})
    assert status == 400
    assert "空" in error["error"]

    status, error = _json_request(
        f"{running_server}/api/analyze",
        {"parse_id": "expired-id", "speakers": ["张三"], "channel": "local"},
    )
    assert status == 400
    assert "过期" in error["error"]


def test_sample_endpoint_and_health(running_server: str) -> None:
    status, health = _json_request(f"{running_server}/api/health", method="GET")
    assert status == 200
    assert health["status"] == "ok"
    assert health["name"] == "RecentHer"

    status, sample = _json_request(f"{running_server}/api/sample", method="GET")
    assert status == 200
    assert "陈默" in sample["content"]
    assert sample["filename"] == "chat_demo.txt"


def test_config_uses_environment_variables_for_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECENTHER_TEST_API_KEY", "test-secret")
    config = {
        "app": {"min_sample_messages": 1000},
        "channels": {
            "local": {"type": "heuristic"},
            "deepseek": {
                "type": "openai_compatible",
                "label": "DeepSeek",
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key_env": "RECENTHER_TEST_API_KEY",
            },
        },
    }
    deepseek = config["channels"]["deepseek"]
    assert config["app"]["min_sample_messages"] == 1000
    assert is_channel_configured(deepseek) is True
    assert resolve_api_key(deepseek) == "test-secret"
    public = next(item for item in public_channels(config) if item["id"] == "deepseek")
    assert public["configured"] is True
    assert public["key_env"] == "RECENTHER_TEST_API_KEY"
    assert "test-secret" not in json.dumps(public)


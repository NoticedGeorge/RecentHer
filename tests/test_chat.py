from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from persona_distiller.config import load_config
from persona_distiller.server import create_server


ROOT = Path(__file__).resolve().parents[1]


class _FakeChatHandler(BaseHTTPRequestHandler):
    mode = "ok"
    captured: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).captured.append(body)
        if type(self).mode == "error":
            self._send(500, {"error": {"message": "fake chat upstream failure"}})
            return
        last_user = body["messages"][-1]["content"]
        self._send(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"记得，我们说过：{last_user}",
                        }
                    }
                ]
            },
        )

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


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
    url: str, payload: dict[str, Any] | None = None, method: str = "POST"
) -> tuple[int, dict[str, Any]]:
    body = (
        json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    status, _, raw = _request(
        url,
        method=method,
        data=body,
        headers={"Content-Type": "application/json"} if body else {},
    )
    return status, json.loads(raw.decode("utf-8"))


@pytest.fixture()
def chat_environment():
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeChatHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    upstream_host, upstream_port = upstream.server_address[:2]

    config = load_config()
    config["app"]["default_channel"] = "local"
    config["channels"]["fake_chat"] = {
        "type": "openai_compatible",
        "label": "Fake Chat",
        "base_url": f"http://{upstream_host}:{upstream_port}/v1",
        "model": "fake-chat-model",
        "api_key": "test-secret",
        "api_key_required": True,
    }
    app_server = create_server(config, host="127.0.0.1", port=0)
    app_thread = threading.Thread(target=app_server.serve_forever, daemon=True)
    app_thread.start()
    app_host, app_port = app_server.server_address[:2]
    _FakeChatHandler.mode = "ok"
    _FakeChatHandler.captured.clear()
    try:
        yield f"http://{app_host}:{app_port}"
    finally:
        app_server.shutdown()
        app_server.server_close()
        app_thread.join(timeout=3)
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=3)


def _analyze_sample(base_url: str) -> tuple[str, str]:
    sample = (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes()
    status, _, raw = _request(
        f"{base_url}/api/parse?filename=chat_demo.txt",
        method="POST",
        data=sample,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert status == 200
    parsed = json.loads(raw.decode("utf-8"))
    status, analysis = _json_request(
        f"{base_url}/api/analyze",
        {
            "parse_id": parsed["parse_id"],
            "speakers": ["陈默"],
            "channel": "local",
        },
    )
    assert status == 200
    return analysis["analysis_id"], analysis["profiles"][0]["speaker"]


def test_multi_turn_chat_uses_memories_and_keeps_history(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, first = _json_request(
        f"{chat_environment}/api/chat",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "message": "还记得我们周末约了什么吗？",
        },
    )
    assert status == 200
    assert first["session_id"]
    assert first["channel_id"] == "fake_chat"
    assert "周末约了什么" in first["reply"]
    assert len(first["history"]) == 2
    assert first["memories_used"]

    assert len(_FakeChatHandler.captured) == 1
    first_body = _FakeChatHandler.captured[0]
    assert first_body["messages"][0]["role"] == "system"
    system_prompt = first_body["messages"][0]["content"]
    assert "共同记忆与重要经历" in system_prompt
    assert "周末去爬山" in system_prompt
    assert "【情绪模式（开心 / 难过 / 愤怒 / 兴奋 / 平稳）】" in system_prompt
    assert "不要机械按平均句长回复" in system_prompt
    assert first_body["messages"][-1] == {
        "role": "user",
        "content": "还记得我们周末约了什么吗？",
    }
    assert first_body["temperature"] == 0.85

    status, second = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": first["session_id"], "message": "那你一般几点睡？"},
    )
    assert status == 200
    assert len(second["history"]) == 4
    assert second["history"][1]["role"] == "assistant"
    assert second["history"][1]["content"] == first["reply"]
    assert second["history"][-1]["content"] == second["reply"]

    assert len(_FakeChatHandler.captured) == 2
    second_body = _FakeChatHandler.captured[1]
    assert len(second_body["messages"]) == 4
    assert second_body["messages"][1]["role"] == "user"
    assert second_body["messages"][2]["role"] == "assistant"
    assert second_body["messages"][2]["content"] == first["reply"]
    assert "共同记忆与重要经历" in second_body["messages"][0]["content"]


def test_explicit_chat_session_endpoint_and_errors(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, session = _json_request(
        f"{chat_environment}/api/chat/session",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
        },
    )
    assert status == 200
    assert session["session_id"]
    assert session["history"] == []

    status, reply = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": session["session_id"], "message": "在吗"},
    )
    assert status == 200
    assert len(reply["history"]) == 2

    status, error = _json_request(
        f"{chat_environment}/api/chat",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "local",
            "message": "你好",
        },
    )
    assert status == 400
    assert "本地规则" in error["error"]

    status, error = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": "expired-session", "message": "你好"},
    )
    assert status == 400
    assert "过期" in error["error"]

    status, error = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": session["session_id"], "message": "   "},
    )
    assert status == 400
    assert "不能为空" in error["error"]


def test_upstream_chat_failure_does_not_pollute_history(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, first = _json_request(
        f"{chat_environment}/api/chat",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "message": "第一句",
        },
    )
    assert status == 200

    _FakeChatHandler.mode = "error"
    status, error = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": first["session_id"], "message": "这次会失败"},
    )
    assert status == 502
    assert "fake chat upstream failure" in error["error"]

    _FakeChatHandler.mode = "ok"
    status, recovered = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": first["session_id"], "message": "恢复后继续"},
    )
    assert status == 200
    assert len(recovered["history"]) == 4
    assert recovered["history"][0]["content"] == "第一句"
    assert recovered["history"][2]["content"] == "恢复后继续"


def test_profile_update_is_used_by_existing_chat_session(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, session = _json_request(
        f"{chat_environment}/api/chat/session",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
        },
    )
    assert status == 200

    status, updated = _json_request(
        f"{chat_environment}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "attribute_key": "hobbies",
            "value": "摄影、徒步",
            "confidence": 0.9,
            "details": ["周末喜欢带相机徒步"],
        },
    )
    assert status == 200
    assert "摄影、徒步" in updated["system_prompt"]

    status, reply = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": session["session_id"], "message": "你周末喜欢做什么？"},
    )
    assert status == 200
    assert reply["reply"]

    last_body = _FakeChatHandler.captured[-1]
    system_prompt = last_body["messages"][0]["content"]
    assert "摄影、徒步" in system_prompt
    assert "周末喜欢带相机徒步" in system_prompt
    assert "今天是" in system_prompt


def test_chat_ignores_typo_input_without_polluting_history(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, first = _json_request(
        f"{chat_environment}/api/chat",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "message": "你好",
        },
    )
    assert status == 200
    assert len(_FakeChatHandler.captured) == 1
    history_before = first["history"]

    status, ignored = _json_request(
        f"{chat_environment}/api/chat",
        {"session_id": first["session_id"], "message": "asdfgh"},
    )
    assert status == 200
    assert ignored["ignored_input"] is True
    assert ignored["did_reply"] is False
    assert ignored["history"] == history_before
    assert len(_FakeChatHandler.captured) == 1

    status, ignored_first = _json_request(
        f"{chat_environment}/api/chat",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "message": "qwerty",
        },
    )
    assert status == 200
    assert ignored_first["ignored_input"] is True
    assert ignored_first["session_id"] == ""
    assert len(_FakeChatHandler.captured) == 1


def test_emotion_mode_controls_real_silence_and_can_be_disabled(chat_environment: str) -> None:
    analysis_id, speaker = _analyze_sample(chat_environment)
    status, disabled_session = _json_request(
        f"{chat_environment}/api/chat/session",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "emotion_mode": False,
        },
    )
    assert status == 200

    status, disabled_reply = _json_request(
        f"{chat_environment}/api/chat",
        {
            "session_id": disabled_session["session_id"],
            "message": "你是不是已读不回我，一直在敷衍我",
        },
    )
    assert status == 200
    assert disabled_reply["did_reply"] is True
    assert disabled_reply["emotion_state"]["mode"] is False
    assert disabled_reply["emotion_state"]["emotion"] == "平稳"
    assert disabled_reply["emotion_state"]["scores"]["平稳"] == 1.0

    status, active_session = _json_request(
        f"{chat_environment}/api/chat/session",
        {
            "analysis_id": analysis_id,
            "speaker": speaker,
            "channel": "fake_chat",
            "emotion_mode": True,
        },
    )
    assert status == 200
    captured_before = len(_FakeChatHandler.captured)
    responses = []
    for message in (
        "你是不是已读不回我，一直在敷衍我，随便你，呵呵",
        "你想多了，至于吗，小题大做，矫情",
        "你又想多了，至于吗，别烦，矫情",
    ):
        status, response = _json_request(
            f"{chat_environment}/api/chat",
            {"session_id": active_session["session_id"], "message": message},
        )
        assert status == 200
        responses.append(response)

    final = responses[-1]
    assert any(item["did_reply"] is False for item in responses)
    assert final["did_reply"] is False
    assert final["reply"] == ""
    assert final["emotion_state"]["emotion"] == "愤怒"
    assert final["history"][-1]["role"] == "assistant"
    assert final["history"][-1]["silent"] is True
    assert len(_FakeChatHandler.captured) - captured_before < 3

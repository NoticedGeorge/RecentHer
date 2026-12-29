from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from persona_distiller.analyzer import distill_chat
from persona_distiller.chat import build_time_query_context
from persona_distiller.config import load_config
from persona_distiller.parsers import parse_chat_bytes, parse_chat_text
from persona_distiller.server import create_server


ROOT = Path(__file__).resolve().parents[1]


def _sample_result():
    return parse_chat_bytes(
        (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes(),
        filename="chat_demo.txt",
    )


def test_timeline_tracks_time_emotion_recent_and_forgetting() -> None:
    text = """2024-09-01 10:00:00 甲
周末一起去爬山吧
2024-09-01 10:01:00 乙
行
2025-03-01 10:00:00 甲
我平时喜欢打游戏
2025-03-01 10:01:00 甲
笑死，今天太开心了！！！
"""
    profile = distill_chat(parse_chat_text(text), ["甲"], "local", load_config())["profiles"][0]
    memories = profile["memories"]
    timeline = memories["timeline"]

    old_event = next(point for point in timeline if point["type"] == "event")
    recent_peak = next(point for point in timeline if "笑死" in point["summary"])

    assert old_event["timestamp"].startswith("2024-09-01")
    assert old_event["age_days"] >= 180
    assert old_event["retention"] < recent_peak["retention"]
    assert old_event["memory_clarity"] == "很模糊"
    assert recent_peak["retention"] >= 0.8
    assert recent_peak["emotion"] == "开心"
    assert recent_peak["is_recent"] is True
    assert recent_peak["is_emotional_peak"] is True
    assert any("笑死" in point["summary"] for point in memories["emotional_peaks"])

    assert memories["recent_records"][0]["timestamp"] == "2025-03-01 10:01:00"
    assert "笑死" in memories["recent_records"][0]["content"]
    assert memories["stats"]["recent_record_count"] == 4
    assert memories["stats"]["total_points"] == len(timeline)
    assert memories["stats"]["emotional_peak_count"] == len(memories["emotional_peaks"])
    assert memories["emotion_stats"]["peak_count"] >= 1

    prompt = profile["system_prompt"]
    assert "【记忆时间轴与清晰度】" in prompt
    assert "（很模糊）" in prompt
    assert "笑死，今天太开心了" in prompt


def test_daily_distillation_judges_days_and_isolates_future_memory() -> None:
    text = """2025-01-01 10:00:00 甲
嗯
2025-01-01 10:01:00 乙
好
2025-01-02 10:00:00 甲
我是一名工程师，周末一起去看电影吗？
2025-01-02 10:01:00 乙
可以
2025-01-03 10:00:00 甲
哈哈哈哈我错了，下次一定早点睡
"""
    profile = distill_chat(parse_chat_text(text), ["甲"], "local", load_config())["profiles"][0]
    daily = profile["daily"]
    days = daily["days"]

    assert daily["total_days"] == 3
    assert [day["date"] for day in days] == ["2025-01-01", "2025-01-02", "2025-01-03"]
    assert days[0]["remember"] is False
    assert days[1]["remember"] is True
    assert days[2]["remember"] is True
    assert days[0]["future_leak_guard"] is True
    assert days[1]["memory_cutoff"] == "2025-01-02 10:01:00"
    assert "工程师" not in days[0]["reaction"]["text"]
    assert "下次一定" not in days[0]["reaction"]["text"]
    assert "下次一定" not in days[1]["reaction"]["text"]
    assert "下次一定" in days[2]["reaction"]["text"]
    assert days[1]["reaction"]["included_days"] == ["2025-01-01", "2025-01-02"]
    assert days[1]["reaction"]["uses_future_confirmed"] is False

    rescan = daily["overall_rescan"]
    assert rescan["days_scanned"] == 3
    assert rescan["remembered_days"] == 2
    assert rescan["memories_after_rescan"] == profile["memories"]["stats"]["total_points"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", profile["time_context"]["today"])
    assert profile["time_context"]["chat_last_at"] == "2025-01-03 10:00:00"


def test_persona_contour_has_17_detailed_editable_points() -> None:
    profile = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    contour = profile["contour"]

    assert len(contour) == 17
    assert {point["key"] for point in contour} == set(profile["attributes"].keys())
    assert "emotion_pattern" in profile["attributes"]
    for point in contour:
        assert point["editable"] is True
        assert 0 <= point["score"] <= 100
        assert len(point["details"]) >= 2
        assert point["details"] == profile["attributes"][point["key"]]["details"]
    hobbies = next(point for point in contour if point["key"] == "hobbies")
    assert "打游戏" in hobbies["value"]
    assert any("兴趣偏好" in detail for detail in hobbies["details"])


@pytest.fixture()
def running_server():
    server = create_server(load_config(), host="127.0.0.1", port=0)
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
) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _json_request(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    status, raw = _request(url, method="POST", data=body, headers={"Content-Type": "application/json"})
    return status, json.loads(raw.decode("utf-8"))


def test_profile_update_endpoint_rebuilds_contour_and_prompt(running_server: str) -> None:
    sample = (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes()
    status, raw = _request(
        f"{running_server}/api/parse?filename=chat_demo.txt",
        method="POST",
        data=sample,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert status == 200
    parsed = json.loads(raw.decode("utf-8"))
    status, analysis = _json_request(
        f"{running_server}/api/analyze",
        {"parse_id": parsed["parse_id"], "speakers": ["陈默"], "channel": "local"},
    )
    assert status == 200
    analysis_id = analysis["analysis_id"]

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "attribute_key": "hobbies",
            "value": "摄影、徒步、打游戏",
            "confidence": 91,
            "details": ["周末喜欢带相机徒步", "最近在学夜景摄影"],
        },
    )
    assert status == 200
    profile = updated["profile"]
    assert profile["attributes"]["hobbies"]["value"] == "摄影、徒步、打游戏"
    assert profile["attributes"]["hobbies"]["confidence"] == 0.91
    hobbies = next(point for point in profile["contour"] if point["key"] == "hobbies")
    assert hobbies["score"] == 91
    assert "周末喜欢带相机徒步" in hobbies["details"]
    assert "摄影、徒步、打游戏" in updated["system_prompt"]
    assert "周末喜欢带相机徒步" in updated["system_prompt"]

    status, error = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "attribute_key": "not_a_real_key",
            "value": "x",
        },
    )
    assert status == 400
    assert "未知" in error["error"]


def test_psychology_profile_hierarchy_and_time_queries() -> None:
    text = """2025-01-05 21:00:00 甲
我可能是回避型，不太习惯表达亲密
2025-01-05 21:01:00 乙
你是不是喜欢我
2025-01-05 21:02:00 甲
还好
2025-01-20 10:00:00 甲
今天真的太开心了，周末一起去看电影吧
2025-02-05 18:00:00 甲
周末一起去看电影吧，我升职了太开心了！！！
2025-02-08 23:00:00 甲
明天一定早点睡，哈哈哈哈
"""
    profile = distill_chat(parse_chat_text(text), ["甲"], "local", load_config())["profiles"][0]
    psychology = profile["psychology"]
    memories = profile["memories"]
    hierarchy = memories["hierarchy"]

    assert len(psychology["dimensions"]) == 10
    assert len(psychology["jungian_functions"]) == 8
    assert {item["key"] for item in psychology["jungian_functions"]} == {
        "Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"
    }
    functions = psychology["jungian_functions"]
    evaluation = psychology["jungian_evaluation"]
    assert len({item["score"] for item in functions}) >= 2
    assert evaluation["value"]
    assert evaluation["summary"]
    assert evaluation["type_tendency"]
    assert len(evaluation["stack"]) == 8
    assert evaluation["stack"][0] == max(functions, key=lambda item: item["score"])["key"]
    assert evaluation["differentiation"] == max(item["score"] for item in functions) - min(
        item["score"] for item in functions
    )
    assert psychology["dimensions"]["attachment_style"]["value"].startswith("偏回避")
    assert any("不要突然深情坦白" in rule for rule in psychology["roleplay_rules"])
    assert any("不能" in rule and "讨好用户" in rule for rule in psychology["roleplay_rules"])
    assert "【心理画像与行为一致性（最高优先级）】" in profile["system_prompt"]

    assert hierarchy["daily"]
    assert hierarchy["weekly"]
    assert hierarchy["monthly"]
    assert hierarchy["first_impressions"]
    assert hierarchy["recent_three_weeks"]["start_date"]
    assert hierarchy["recent_three_weeks"]["end_date"] == "2025-02-08"
    first_day = hierarchy["daily"][0]
    assert first_day["emotion_level"]
    assert first_day["remember_level"]
    assert first_day["first_impression"].startswith("2025-01-05")
    assert first_day["week_importance_level"]
    assert first_day["month_importance_level"]
    assert "【近三周每日第一印象】" in profile["system_prompt"]
    assert "【按周重要记忆】" in profile["system_prompt"]
    assert "【按月重要记忆】" in profile["system_prompt"]

    daily_day = profile["daily"]["days"][0]
    assert daily_day["emotion_level"]
    assert daily_day["remember_level"]
    assert daily_day["week_importance_level"]
    assert daily_day["month_importance_level"]
    assert daily_day["first_impression"]

    week_hits = build_time_query_context(
        profile, "上周发生什么了？", now=datetime(2025, 2, 12, 12, 0, 0)
    )
    assert any("时间范围命中：上周" in line for line in week_hits)
    assert any("直接回答要求" in line for line in week_hits)
    assert any("周末一起去看电影" in line for line in week_hits)

    recent_hits = build_time_query_context(profile, "最近三周发生了什么？")
    assert any("时间范围命中：最近三周" in line for line in recent_hits)
    assert any("每日第一印象" in line for line in recent_hits)


def test_profile_update_psychology_jungian_memory_and_overview(running_server: str) -> None:
    sample = (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes()
    status, raw = _request(
        f"{running_server}/api/parse?filename=chat_demo.txt",
        method="POST",
        data=sample,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert status == 200
    parsed = json.loads(raw.decode("utf-8"))
    status, analysis = _json_request(
        f"{running_server}/api/analyze",
        {"parse_id": parsed["parse_id"], "speakers": ["陈默"], "channel": "local"},
    )
    assert status == 200
    analysis_id = analysis["analysis_id"]
    profile = analysis["profiles"][0]
    assert profile["psychology"]["dimensions"]["attachment_style"]
    assert profile["memories"]["weekly_summaries"]
    assert profile["memories"]["monthly_summaries"]
    assert profile["memories"]["first_impressions"]

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "overview": "慢热克制，重视边界，回避冲突。",
            "updates": [
                {
                    "attribute_key": "personality",
                    "value": "慢热、克制、回避冲突",
                    "confidence": 88,
                    "details": ["被逼问时会先退开", "熟悉之后才愿意表达"],
                }
            ],
            "psychology_updates": [
                {
                    "psychology_key": "attachment_style",
                    "value": "偏回避型（倾向）",
                    "confidence": 90,
                    "details": ["面对感情追问会先退开", "不会突然深情表白"],
                    "evidence": ["手动修正：用户指定人物为回避型"],
                }
            ],
            "psychology_summary": "偏回避型；重视个人空间，不擅长直接表达感情。",
            "roleplay_rules": [
                "面对感情追问不要突然深情表白，先保留回避、犹豫和留白。",
                "心理一致性高于讨好用户。",
            ],
        },
    )
    assert status == 200
    profile = updated["profile"]
    assert profile["overview"] == "慢热克制，重视边界，回避冲突。"
    assert profile["attributes"]["personality"]["value"] == "慢热、克制、回避冲突"
    attachment = profile["psychology"]["dimensions"]["attachment_style"]
    assert attachment["value"] == "偏回避型（倾向）"
    assert attachment["confidence"] == 0.9
    assert "偏回避型" in updated["system_prompt"]
    assert "面对感情追问不要突然深情表白" in updated["system_prompt"]
    assert "attachment_style" in updated["updated_psychology"]

    functions = profile["psychology"]["jungian_functions"]
    ni = next(item for item in functions if item["key"] == "Ni")
    ni_updated = dict(ni)
    ni_updated.update(
        {
            "score": 91,
            "confidence": 0.8,
            "summary": "更关注长远方向与隐含意义，手动校准。",
            "evidence": ["手动校准"],
        }
    )
    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "psychology_updates": [
                {
                    "psychology_key": "jungian_functions",
                    "functions": [ni_updated],
                }
            ],
        },
    )
    assert status == 200
    ni_after = next(
        item for item in updated["profile"]["psychology"]["jungian_functions"] if item["key"] == "Ni"
    )
    assert ni_after["score"] == 91
    assert ni_after["confidence"] == 0.8
    assert "Ni 91分" in updated["system_prompt"]
    assert updated["profile"]["psychology"]["jungian_evaluation"]["stack"][0] == "Ni"

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "jungian_evaluation": {
                "value": "Ni > Ti > Fi 倾向",
                "summary": "整体更偏内倾洞察与独立判断，情绪表达克制。",
            },
        },
    )
    assert status == 200
    evaluation = updated["profile"]["psychology"]["jungian_evaluation"]
    assert evaluation["value"] == "Ni > Ti > Fi 倾向"
    assert evaluation["summary"] == "整体更偏内倾洞察与独立判断，情绪表达克制。"
    assert evaluation["manual_edited"] is True
    assert "Ni > Ti > Fi 倾向" in updated["system_prompt"]

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "new_memories": [
                {
                    "title": "一起看海",
                    "summary": "我们约好周末一起去海边，聊到很晚。",
                    "timestamp": "2025-03-10 20:00:00",
                    "emotion": "开心",
                    "emotion_score": 90,
                    "importance": 95,
                    "participants": ["陈默", "林夏"],
                    "evidence": ["手动补录的共同记忆"],
                    "shared": True,
                }
            ],
        },
    )
    assert status == 200
    profile = updated["profile"]
    assert len(updated["updated_memories"]) == 1
    memory_id = updated["updated_memories"][0]
    point = next(item for item in profile["memories"]["timeline"] if item["id"] == memory_id)
    assert point["title"] == "一起看海"
    assert point["emotion_score"] == 0.9
    assert point["importance"] == 0.95
    assert any(event.get("id") == memory_id for event in profile["memories"]["shared_events"])
    assert profile["memories"]["hierarchy"]["reference_date"] == "2025-03-10"
    assert any(
        item["date"] == "2025-03-10" for item in profile["memories"]["first_impressions"]
    )
    assert "一起看海" in updated["system_prompt"]

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "memory_updates": [
                {
                    "id": memory_id,
                    "title": "海边看日落",
                    "summary": "我们约好去海边看日落，聊了很久。",
                    "timestamp": "2025-03-12 19:00:00",
                    "emotion": "温柔",
                    "emotion_score": 85,
                    "importance": 100,
                    "participants": ["陈默", "林夏"],
                    "evidence": ["手动修改后的记忆"],
                }
            ],
        },
    )
    assert status == 200
    profile = updated["profile"]
    point = next(item for item in profile["memories"]["timeline"] if item["id"] == memory_id)
    assert point["title"] == "海边看日落"
    assert point["date"] == "2025-03-12"
    assert point["week_key"]
    assert point["month_key"] == "2025-03"
    assert point["month_importance_level"]
    assert profile["memories"]["hierarchy"]["reference_date"] == "2025-03-12"
    assert "海边看日落" in updated["system_prompt"]

    status, updated = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "delete_memory_ids": [memory_id],
        },
    )
    assert status == 200
    profile = updated["profile"]
    assert updated["deleted_memories"] == [memory_id]
    assert all(item["id"] != memory_id for item in profile["memories"]["timeline"])
    assert all(event.get("id") != memory_id for event in profile["memories"]["shared_events"])
    assert "海边看日落" not in updated["system_prompt"]

    status, error = _json_request(
        f"{running_server}/api/profile/update",
        {
            "analysis_id": analysis_id,
            "speaker": "陈默",
            "psychology_updates": [{"psychology_key": "not_a_dimension", "value": "x"}],
        },
    )
    assert status == 400
    assert "未知的心理画像维度" in error["error"]

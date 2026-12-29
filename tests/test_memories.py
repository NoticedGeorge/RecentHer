from __future__ import annotations

from pathlib import Path

from persona_distiller.analyzer import distill_chat, merge_ai_profile
from persona_distiller.config import load_config
from persona_distiller.parsers import parse_chat_bytes


ROOT = Path(__file__).resolve().parents[1]


def _sample_result():
    return parse_chat_bytes(
        (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes(),
        filename="chat_demo.txt",
    )


def test_local_memories_extract_events_preferences_promises_jokes_and_facts() -> None:
    profile = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    memories = profile["memories"]

    assert memories["summary"]
    assert any("爬山" in event["title"] for event in memories["shared_events"])
    assert any("游戏" in item or "电影" in item for item in memories["preferences"])
    assert any("下次一定" in item or "早点睡" in item for item in memories["promises"])
    jokes = " ".join(memories["running_jokes"])
    assert "充电" in jokes or "直球" in jokes or "可以可以" in jokes
    assert any("前端工程师" in item for item in memories["facts_about_speaker"])

    prompt = profile["system_prompt"]
    assert "【共同记忆与重要经历】" in prompt
    assert "周末去爬山" in prompt
    assert "下次一定" in prompt
    assert "充电" in prompt


def test_other_speaker_facts_and_shared_events_are_kept() -> None:
    profile = distill_chat(_sample_result(), ["林夏"], "local", load_config())["profiles"][0]
    memories = profile["memories"]

    assert any("爬山" in event["title"] for event in memories["shared_events"])
    assert any(
        "陈默" in item and ("前端工程师" in item or "杭州电子科技大学" in item)
        for item in memories["facts_about_other"]
    )


def test_ai_memories_merge_with_local_fallback() -> None:
    local = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    ai = {
        "display_name": "陈默",
        "overview": "AI 速写",
        "attributes": local["attributes"],
        "speech_style": {},
        "sticker_style": {},
        "memories": {
            "summary": "AI 归纳的共同记忆",
            "shared_events": [
                {
                    "title": "周末爬山",
                    "summary": "两人约好周末去爬山，陈默想先睡到自然醒。",
                    "date": "2025-03-01",
                    "participants": ["陈默", "林夏"],
                    "evidence": ["周末去爬山不，天气超好"],
                }
            ],
            "running_jokes": ["直球选手"],
        },
    }

    merged = merge_ai_profile(ai, local)
    memories = merged["memories"]

    assert memories["summary"] == "AI 归纳的共同记忆"
    titles = " ".join(event["title"] for event in memories["shared_events"])
    assert "周末爬山" in titles
    assert "周末去爬山" in titles
    assert "直球选手" in memories["running_jokes"]
    assert any("下次一定" in item for item in memories["promises"])
    assert "周末爬山" in merged["system_prompt"]
    assert "AI 归纳的共同记忆" in merged["system_prompt"]


def test_ai_without_memories_keeps_local_memories() -> None:
    local = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    merged = merge_ai_profile({"display_name": "陈默", "attributes": {}}, local)
    assert merged["memories"]["shared_events"]
    assert any("爬山" in event["title"] for event in merged["memories"]["shared_events"])

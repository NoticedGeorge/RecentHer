from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from persona_distiller.analyzer import distill_chat
from persona_distiller.config import load_config
from persona_distiller.exporter import export_markdown, export_profile
from persona_distiller.features import apply_confidence_calibration, build_confidence_factors
from persona_distiller.parsers import parse_chat_bytes, parse_chat_text


ROOT = Path(__file__).resolve().parents[1]


def _sample_result():
    return parse_chat_bytes(
        (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes(),
        filename="chat_demo.txt",
    )


def test_local_distillation_extracts_rich_profile() -> None:
    config = load_config()
    result = parse_chat_bytes(
        (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes(),
        filename="chat_demo.txt",
    )
    output = distill_chat(result, ["陈默"], "local", config)
    assert output["meta"]["ai_used"] is False
    profile = output["profiles"][0]
    attributes = profile["attributes"]
    assert profile["display_name"] == "陈默"
    assert attributes["occupation"]["value"] == "前端工程师"
    assert attributes["identity"]["value"] == "前端工程师"
    assert attributes["gender"]["value"] == "男"
    assert attributes["location"]["value"] == "杭州"
    assert "杭州电子科技大学" in attributes["education"]["value"]
    assert "父母" in attributes["family"]["value"]
    assert "姐姐" in attributes["family"]["value"]
    assert "单身" in attributes["relationship"]["value"]
    assert "异性恋" in attributes["sexual_orientation"]["value"]
    assert "慢热" in attributes["personality"]["value"]
    assert "打游戏" in attributes["hobbies"]["value"]
    assert "加班" in attributes["lifestyle"]["value"]
    assert "真诚" in attributes["values"]["value"]
    assert attributes["routine"]["confidence"] >= 0.7
    assert attributes["occupation"]["evidence"]

    speech = profile["speech_style"]
    assert speech["tone_tags"]
    assert any(item["text"] == "可以可以" for item in speech["catchphrases"])
    assert speech["sticker_habit"]["count"] == 3
    assert speech["sticker_habit"]["favorites"][0]["text"] == "[动画表情]"
    assert speech["emoji_usage"]["favorites"]
    assert speech["example_quotes"]

    assert "你现在扮演「陈默」" in profile["system_prompt"]
    assert "不要自称 AI" in profile["system_prompt"]
    assert "性取向：异性恋（本人自述）" in profile["system_prompt"]
    assert profile["stats"]["total_messages"] == 26
    assert len(profile["stats"]["hourly_activity"]) == 24
    assert profile["confidence"] >= 0.7


def test_both_speakers_are_independent() -> None:
    config = load_config()
    result = _sample_result()
    output = distill_chat(result, ["陈默", "林夏"], "local", config)
    assert len(output["profiles"]) == 2
    chen, lin = output["profiles"]
    assert chen["speaker"] == "陈默" and lin["speaker"] == "林夏"
    assert chen["attributes"]["occupation"]["value"] == "前端工程师"
    assert lin["attributes"]["occupation"]["value"] == "未明确提及"
    assert chen["stats"]["total_messages"] != lin["stats"]["total_messages"]
    assert lin["confidence"] < chen["confidence"]


def test_sensitive_fields_require_self_statement() -> None:
    text = """2025-01-01 10:00:00 甲
我朋友是gay，我男朋友也是gay
2025-01-01 10:01:00 乙
哈哈真的吗
"""
    result = parse_chat_text(text)
    profile = distill_chat(result, ["甲"], "local", load_config())["profiles"][0]
    assert profile["attributes"]["sexual_orientation"]["value"] == "未明确提及"
    assert profile["attributes"]["sexual_orientation"]["confidence"] <= 0.1


def test_explicit_orientation_with_second_clause() -> None:
    text = """2025-01-01 10:00:00 甲
我是男生，也是直男，目前单身
"""
    result = parse_chat_text(text)
    profile = distill_chat(result, ["甲"], "local", load_config())["profiles"][0]
    assert "异性恋" in profile["attributes"]["sexual_orientation"]["value"]
    assert "单身" in profile["attributes"]["relationship"]["value"]
    assert profile["attributes"]["gender"]["value"] == "男"


def test_age_and_education_extraction() -> None:
    text = """2025-01-01 10:00:00 小周
我今年24岁
我在南京大学读研究生，学软件工程专业
"""
    result = parse_chat_text(text)
    profile = distill_chat(result, ["小周"], "local", load_config())["profiles"][0]
    assert profile["attributes"]["age"]["value"] == "24 岁"
    assert "南京大学" in profile["attributes"]["education"]["value"]


def test_unknown_speaker_and_empty_selection_raise() -> None:
    result = _sample_result()
    with pytest.raises(ValueError):
        distill_chat(result, [], "local", load_config())
    with pytest.raises(ValueError):
        distill_chat(result, ["不存在的人"], "local", load_config())


def test_export_formats_are_valid_and_complete() -> None:
    profile = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    markdown = export_markdown(profile)
    assert "# 陈默 人物画像" in markdown
    assert "## 说话方式" in markdown
    assert "## 表情包与 Emoji 习惯" in markdown
    assert "## 角色扮演提示词" in markdown

    json_bytes, mime, extension = export_profile(profile, "json")
    assert mime.startswith("application/json")
    assert extension == "json"
    assert '"speaker": "陈默"' in json_bytes.decode("utf-8")

    yaml_bytes, mime, extension = export_profile(profile, "yaml")
    assert mime.startswith("application/x-yaml")
    assert extension == "yaml"
    parsed = yaml.safe_load(yaml_bytes.decode("utf-8"))
    assert parsed["speaker"] == "陈默"
    assert parsed["attributes"]["gender"]["value"] == "男"


def test_confidence_changes_with_sample_size_and_noise() -> None:
    low = build_confidence_factors(
        own_sample_size=60,
        chat_sample_size=60,
        sample_threshold=1000,
        raw_score=0.8,
        supported_attributes=10,
    )
    high = build_confidence_factors(
        own_sample_size=1200,
        chat_sample_size=1200,
        sample_threshold=1000,
        raw_score=0.8,
        supported_attributes=10,
    )
    assert low["sample_low"] is True
    assert high["sample_low"] is False
    assert high["sample_factor"] > low["sample_factor"]
    assert high["adjusted_score"] > low["adjusted_score"]

    clean = apply_confidence_calibration(
        {"stats": {"total_messages": 1200}, "attributes": {}, "confidence": 0.8},
        chat_sample_size=1200,
        sample_threshold=1000,
        ignored_noise_count=0,
        raw_score=0.8,
    )
    noisy = apply_confidence_calibration(
        {"stats": {"total_messages": 1200}, "attributes": {}, "confidence": 0.8},
        chat_sample_size=1200,
        sample_threshold=1000,
        ignored_noise_count=120,
        raw_score=0.8,
    )
    assert noisy["confidence"] < clean["confidence"]
    assert noisy["confidence_factors"]["noise_ratio"] > 0
    assert noisy["confidence_factors"]["quality_factor"] < clean["confidence_factors"]["quality_factor"]


def test_export_rejects_unknown_format() -> None:
    profile = distill_chat(_sample_result(), ["陈默"], "local", load_config())["profiles"][0]
    with pytest.raises(ValueError):
        export_profile(profile, "pdf")


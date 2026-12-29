from __future__ import annotations

from datetime import datetime, timedelta

from persona_distiller.analyzer import distill_chat
from persona_distiller.config import load_config
from persona_distiller.emotion import (
    EMOTION_PROMPT_HEADER,
    ESCALATION_STEP_CAP,
    REGULAR_MAX_STEP,
    SPECIAL_MAX_STEP,
    advance_emotion_state,
    build_emotion_profile,
    classify_emotion_scores,
    infer_user_trigger,
)
from persona_distiller.models import ChatMessage
from persona_distiller.parsers import parse_chat_text


def _learned_profile() -> dict:
    profile = build_emotion_profile([], "甲")
    profile["triggers"] = [
        {
            "emotion": "愤怒",
            "cause": "被忽视/得不到回应",
            "keywords": ["敷衍", "已读不回"],
            "similar_causes": ["消息太久没有回应", "像过去被忽略的经历"],
            "response_style": "短句反问或冷处理",
            "silence_probability": 0.5,
            "recovery": "对方明确解释并认真回应后缓和",
            "intensity": 0.8,
        }
    ]
    return {"emotion_profile": profile}


def test_emotion_profile_learns_daily_triggers_and_similar_causes() -> None:
    text = """2025-01-01 20:00:00 甲
我今天升职了，太开心了哈哈！
2025-01-01 20:01:00 乙
恭喜你！
2025-01-02 20:00:00 乙
你是不是已读不回我，一直在敷衍我
2025-01-02 20:01:00 甲
滚开，别逼我，烦死
"""
    profile = distill_chat(parse_chat_text(text), ["甲"], "local", load_config())["profiles"][0]
    emotion_profile = profile["emotion_profile"]

    assert emotion_profile["triggers"]
    anger = next(item for item in emotion_profile["triggers"] if item["emotion"] == "愤怒")
    assert anger["cause"] == "被忽视/得不到回应"
    assert anger["similar_causes"]
    assert anger["silence_probability"] > 0
    assert profile["attributes"]["emotion_pattern"]["value"] != "未明确提及"
    assert profile["psychology"]["dimensions"]["emotional_regulation"]["value"]

    daily_triggers = [
        trigger
        for day in profile["daily"]["days"]
        for trigger in day.get("emotion_triggers_learned", [])
    ]
    assert any(
        trigger["emotion"] == "愤怒"
        and trigger["cause"] == "被忽视/得不到回应"
        and trigger["similar_causes"]
        for trigger in daily_triggers
    )
    assert EMOTION_PROMPT_HEADER in profile["system_prompt"]
    assert "暂时不回消息" in profile["system_prompt"]


def test_similar_trigger_can_fire_without_literal_keyword() -> None:
    profile = _learned_profile()
    trigger = infer_user_trigger("你是不是觉得我消息太久没有回应也无所谓？", profile)

    assert trigger is not None
    assert trigger["emotion"] == "愤怒"
    assert trigger["matched_via"] == "similar_cause"
    assert trigger["cause"] == "被忽视/得不到回应"


def test_emotion_escalates_continuously_then_can_recover() -> None:
    profile = _learned_profile()
    first = advance_emotion_state(
        None,
        "你已读不回我，一直在敷衍我",
        profile,
    )
    assert first["emotion"] == "愤怒"
    assert 0.20 <= first["intensity"] <= REGULAR_MAX_STEP + 0.01
    assert first["scores"]["愤怒"] >= 0.20
    assert first["special_event"] is False
    assert first["did_reply"] is True

    second = advance_emotion_state(first, "你想多了，至于吗，小题大做，矫情", profile)
    assert second["emotion"] == "愤怒"
    assert second["intensity"] > first["intensity"]
    assert second["intensity"] - first["intensity"] <= ESCALATION_STEP_CAP + 0.01

    third = advance_emotion_state(second, "你又想多了，至于吗，别烦，矫情", profile)
    assert third["emotion"] == "愤怒"
    assert third["did_reply"] is False
    assert "不回" in third["next_behavior"]
    assert third["similar_causes"]

    recovered = third
    previous_intensity = float(third["intensity"])
    for _ in range(3):
        recovered = advance_emotion_state(
            recovered,
            "对不起，我不是故意忽略你的，别生气了，我错了",
            profile,
        )
        assert recovered["intensity"] < previous_intensity
        previous_intensity = float(recovered["intensity"])
        if recovered["did_reply"]:
            break
    assert recovered["did_reply"] is True
    assert recovered["matched_via"] == "recovery"


def test_emotion_mode_can_be_disabled() -> None:
    profile = _learned_profile()
    state = advance_emotion_state(
        None,
        "你已读不回我，一直在敷衍我",
        profile,
        emotion_mode=False,
    )
    assert state["mode"] is False
    assert state["emotion"] == "平稳"
    assert state["intensity"] == 0.0
    assert state["scores"]["平稳"] == 1.0
    assert state["did_reply"] is True


def test_extract_emotion_event_tracks_expression() -> None:
    messages = [
        ChatMessage(index=0, speaker="乙", content="你怎么一直已读不回", timestamp="2025-02-01 21:00:00"),
        ChatMessage(index=1, speaker="甲", content="烦死了，别逼我，滚开！", timestamp="2025-02-01 21:01:00"),
    ]
    profile = build_emotion_profile(messages, "甲")
    assert profile["events"]
    event = profile["events"][0]
    assert event["emotion"] == "愤怒"
    assert event["cause"] == "被忽视/得不到回应"
    assert "滚开" in event["expression"]


def test_emotion_changes_are_continuous_and_decay_with_time() -> None:
    profile = _learned_profile()
    start = datetime(2026, 1, 1, 10, 0, 0)
    first = advance_emotion_state(None, "你怎么已读不回我", profile, now=start)
    second = advance_emotion_state(
        first,
        "别敷衍我，随便你",
        profile,
        now=start + timedelta(minutes=1),
    )
    assert second["emotion"] == "愤怒"
    assert second["intensity"] > first["intensity"]
    assert second["intensity"] - first["intensity"] <= ESCALATION_STEP_CAP + 0.01

    neutral = advance_emotion_state(
        second,
        "嗯",
        profile,
        now=start + timedelta(minutes=2),
    )
    assert neutral["scores"]["愤怒"] < second["scores"]["愤怒"]
    assert 0 < neutral["intensity"] < second["intensity"]

    after_long_pause = advance_emotion_state(
        neutral,
        "嗯",
        profile,
        now=start + timedelta(hours=12),
    )
    assert after_long_pause["emotion"] == "平稳"
    assert after_long_pause["intensity"] == 0.0


def test_close_emotion_scores_are_classified_as_calm() -> None:
    close_mid = {"开心": 0.50, "难过": 0.12, "愤怒": 0.47, "兴奋": 0.10}
    close_high = {"开心": 0.72, "难过": 0.15, "愤怒": 0.68, "兴奋": 0.20}
    clear_joy = {"开心": 0.36, "难过": 0.05, "愤怒": 0.02, "兴奋": 0.10}

    assert classify_emotion_scores(close_mid)[0] == "平稳"
    assert classify_emotion_scores(close_high)[0] == "平稳"
    assert classify_emotion_scores(clear_joy)[0] == "开心"


def test_special_event_allows_larger_emotion_jump() -> None:
    profile = _learned_profile()
    now = datetime(2026, 1, 2, 20, 0, 0)
    normal = advance_emotion_state(None, "你怎么已读不回我", profile, now=now)
    special = advance_emotion_state(None, "你骗我，我们分手吧", profile, now=now)

    assert normal["special_event"] is False
    assert special["special_event"] is True
    assert special["intensity"] > normal["intensity"]
    assert special["intensity"] <= SPECIAL_MAX_STEP + 0.01


def test_reply_length_hint_adapts_to_emotion() -> None:
    profile = _learned_profile()
    calm = advance_emotion_state(None, "今天天气不错", profile)
    excited = advance_emotion_state(None, "我升职了，周末一起去庆祝", profile)
    angry = advance_emotion_state(None, "你怎么已读不回我", profile)

    assert "平均句长" in calm["reply_length_hint"]
    assert excited["emotion"] == "兴奋"
    assert "2-6" in excited["reply_length_hint"]
    assert "2-5" in angry["reply_length_hint"]
    assert len({calm["reply_length_hint"], excited["reply_length_hint"], angry["reply_length_hint"]}) == 3


def test_all_five_emotions_can_be_triggered_with_quantified_scores() -> None:
    profile = {"emotion_profile": build_emotion_profile([], "甲")}
    cases = (
        ("今天特别开心，笑死我了", "开心"),
        ("我今天真的特别难过，想哭", "难过"),
        ("你别催了，烦不烦", "愤怒"),
        ("我升职了，周末一起去庆祝", "兴奋"),
        ("今天就是普通的一天", "平稳"),
    )
    for text, expected in cases:
        state = advance_emotion_state(None, text, profile)
        assert state["emotion"] == expected
        assert set(state["scores"]) == {"开心", "难过", "愤怒", "兴奋", "平稳"}
        if expected == "平稳":
            assert state["scores"]["平稳"] == 1.0
        else:
            assert state["scores"][expected] > 0
            assert state["scores"]["平稳"] < 1.0

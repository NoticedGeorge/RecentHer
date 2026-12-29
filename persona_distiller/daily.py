from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

from .emotion import blank_emotion_profile, build_emotion_profile, merge_emotion_profiles
from .features import (
    ATTRIBUTE_LABELS,
    JUNGIAN_ORDER,
    PSYCHOLOGY_LABELS,
    analyze_speaker,
    build_memory_hierarchy,
    build_psychology_profile,
    build_system_prompt,
    build_time_context,
    detect_emotion,
    extract_memories,
    finalize_jungian_functions,
    refresh_memory_point,
)
from .llm import LLMError, call_chat
from .models import ChatMessage
from .parsers import parse_timestamp


SPEECH_DEFAULT: dict[str, Any] = {
    "summary": "",
    "tone_tags": [],
    "catchphrases": [],
    "sentence_patterns": [],
    "punctuation_habits": [],
    "laughing_style": [],
    "vocabulary": [],
    "example_quotes": [],
    "emoji_usage": {"rate": 0.0, "favorites": [], "summary": ""},
    "sticker_habit": {"rate": 0.0, "count": 0, "favorites": [], "triggers": [], "summary": ""},
}


def build_daily_distillation(
    messages: list[ChatMessage],
    speaker: str,
    *,
    channel_id: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    allow_ai_react: bool = False,
    max_ai_react_days: int = 31,
) -> dict[str, Any]:
    """按天顺序增量蒸馏，并为每一天生成只依赖截至当日记忆的 react。"""
    now = datetime.now()
    groups = _group_messages_by_day(messages)
    running = _blank_running_profile(speaker)
    included_days: list[str] = []
    days: list[dict[str, Any]] = []
    prefix_messages: list[ChatMessage] = []

    for day_date, has_timestamp, day_messages in groups:
        prefix_messages = [*prefix_messages, *day_messages]
        included_days.append(day_date)
        day_profile: Optional[dict[str, Any]] = None
        own_count = sum(1 for message in day_messages if message.speaker == speaker)
        if own_count:
            try:
                day_profile = analyze_speaker(day_messages, speaker)
            except ValueError:
                day_profile = None

        day_attributes = day_profile.get("attributes", {}) if day_profile else {}
        day_speech = day_profile.get("speech_style", {}) if day_profile else {}
        day_emotion_profile = (
            day_profile.get("emotion_profile")
            if day_profile and isinstance(day_profile.get("emotion_profile"), dict)
            else build_emotion_profile(day_messages, speaker, day_attributes, day_speech)
        )
        day_emotion_triggers = [
            {
                "emotion": item.get("emotion"),
                "cause": item.get("cause"),
                "similar_causes": list(item.get("similar_causes", []))[:4],
                "response_style": item.get("response_style"),
                "silence_probability": item.get("silence_probability"),
                "recovery": item.get("recovery"),
                "evidence": list(item.get("evidence", []))[:2],
            }
            for item in day_emotion_profile.get("triggers", [])[:6]
            if isinstance(item, dict) and item.get("cause")
        ]
        day_emotion_events = [
            item for item in day_emotion_profile.get("events", [])[:6] if isinstance(item, dict)
        ]
        day_memories = extract_memories(day_messages, speaker, day_attributes, day_speech)
        valid_dimensions = _valid_day_dimensions(day_attributes)
        profile_updates = _merge_running_profile(running, day_profile)
        _merge_running_memories(running, day_memories)
        _refresh_running_hierarchy(running, prefix_messages, speaker)

        meaningful_score, reasons = _memory_worthiness(
            day_memories, profile_updates, valid_dimensions, day_messages
        )
        if day_emotion_triggers:
            reasons.append(f"学习到 {len(day_emotion_triggers)} 个情绪触发模式")
            meaningful_score = min(1.0, round(meaningful_score + min(0.18, len(day_emotion_triggers) * 0.05), 2))
        highlights = _day_highlights(day_memories)
        peak_score = max(
            [float(point.get("emotion_score") or 0.0) for point in highlights]
            + [0.0]
        )
        remember = bool(
            day_memories.get("shared_events")
            or day_memories.get("promises")
            or profile_updates
            or day_emotion_triggers
            or peak_score >= 0.52
            or (day_memories.get("preferences") and len(day_messages) >= 4)
            or meaningful_score >= 0.34
        )
        day_summary = next(
            (
                item
                for item in running["memories"].get("hierarchy", {}).get("daily", [])
                if item.get("date") == day_date
            ),
            {},
        )
        meaningful_score = max(meaningful_score, float(day_summary.get("memory_worthiness") or 0.0))
        remember = remember or bool(day_summary.get("remember"))

        reaction = _local_reaction(
            running=running,
            day_date=day_date,
            day_messages=day_messages,
            day_memories=day_memories,
            highlights=highlights,
            profile_updates=profile_updates,
            emotion_triggers=day_emotion_triggers,
            included_days=list(included_days),
        )
        if allow_ai_react and channel_id and config and len(included_days) <= max(0, max_ai_react_days):
            ai_reaction = _try_ai_reaction(
                channel_id=channel_id,
                config=config,
                running=running,
                day_date=day_date,
                day_messages=day_messages,
                included_days=list(included_days),
            )
            if ai_reaction:
                reaction = ai_reaction

        cutoff = _memory_cutoff(day_date, day_messages)
        days.append(
            {
                "date": day_date,
                "has_timestamp": has_timestamp,
                "message_count": len(day_messages),
                "speaker_message_count": own_count,
                "remember": remember,
                "memory_worthiness": meaningful_score,
                "memory_reason": "；".join(reasons) if reasons else "以日常寒暄为主，暂不需要写入长期记忆",
                "has_valid_profile_info": bool(valid_dimensions),
                "valid_profile_dimensions": valid_dimensions,
                "profile_updates": profile_updates,
                "highlights": highlights,
                "emotion_events": day_emotion_events,
                "emotion_triggers_learned": day_emotion_triggers,
                "emotion_peak": round(peak_score, 2),
                "emotion_score": day_summary.get("emotion_score", round(peak_score, 2)),
                "emotion_grade": day_summary.get("emotion_grade", 1),
                "emotion_level": day_summary.get("emotion_level", "平稳"),
                "remember_grade": day_summary.get("remember_grade", 1),
                "remember_level": day_summary.get("remember_level", "低"),
                "week_key": day_summary.get("week_key"),
                "week_importance": day_summary.get("week_importance", 0.0),
                "week_importance_level": day_summary.get("week_importance_level", "低"),
                "month_key": day_summary.get("month_key"),
                "month_importance": day_summary.get("month_importance", 0.0),
                "month_importance_level": day_summary.get("month_importance_level", "低"),
                "first_impression": day_summary.get("first_impression", ""),
                "reaction": reaction,
                "future_leak_guard": True,
                "memory_cutoff": cutoff,
            }
        )

    time_context = build_time_context(running)
    return {
        "today": now.strftime("%Y-%m-%d"),
        "timezone": "local",
        "time_context": time_context,
        "total_days": len(days),
        "remembered_days": sum(1 for day in days if day.get("remember")),
        "days": days,
    }


def _group_messages_by_day(messages: list[ChatMessage]) -> list[tuple[str, bool, list[ChatMessage]]]:
    grouped: dict[str, list[ChatMessage]] = {}
    keys_order: list[str] = []
    for message in messages:
        parsed = parse_timestamp(message.timestamp) if message.timestamp else None
        key = parsed.strftime("%Y-%m-%d") if parsed else "未标日期"
        if key not in grouped:
            grouped[key] = []
            keys_order.append(key)
        grouped[key].append(message)

    # 保留聊天记录原有顺序，避免打乱缺少时间戳或时区不一致的记录。
    return [
        (key, key != "未标日期", grouped[key])
        for key in keys_order
        if grouped[key]
    ]


def _blank_running_profile(speaker: str) -> dict[str, Any]:
    attributes = {
        key: {"value": "未明确提及", "confidence": 0.0, "evidence": [], "details": []}
        for key in ATTRIBUTE_LABELS
    }
    return {
        "speaker": speaker,
        "display_name": speaker,
        "overview": "",
        "confidence": 0.0,
        "attributes": attributes,
        "speech_style": {key: (value.copy() if isinstance(value, (dict, list)) else value) for key, value in SPEECH_DEFAULT.items()},
        "stats": {},
        "memories": {
            "summary": "",
            "shared_events": [],
            "facts_about_speaker": [],
            "facts_about_other": [],
            "preferences": [],
            "promises": [],
            "running_jokes": [],
            "timeline": [],
            "emotional_peaks": [],
            "recent_records": [],
            "emotion_stats": {},
            "stats": {},
        },
        "source": "daily_incremental",
        "psychology": build_psychology_profile([], speaker),
        "emotion_profile": blank_emotion_profile(),
    }


def _refresh_running_hierarchy(
    running: dict[str, Any],
    prefix_messages: list[ChatMessage],
    speaker: str,
) -> None:
    """只用截至当天的消息重建记忆层级，防止未来信息进入每日 React。"""
    memories = running.setdefault("memories", {})
    timeline = [item for item in memories.get("timeline", []) if isinstance(item, dict)]
    timestamps = [
        parsed
        for parsed in (
            parse_timestamp(message.timestamp) for message in prefix_messages if message.timestamp
        )
        if parsed is not None
    ]
    reference_time = max(timestamps) if timestamps else None
    refreshed = [refresh_memory_point(item, reference_time) for item in timeline]
    memories["timeline"] = refreshed
    hierarchy = build_memory_hierarchy(
        prefix_messages,
        speaker,
        refreshed,
        reference_time=reference_time,
    )
    memories["hierarchy"] = hierarchy
    memories["daily_summaries"] = hierarchy["daily"]
    memories["weekly_summaries"] = hierarchy["weekly"]
    memories["monthly_summaries"] = hierarchy["monthly"]
    memories["first_impressions"] = hierarchy["first_impressions"]


def _valid_day_dimensions(day_attributes: dict[str, Any]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for key, label in ATTRIBUTE_LABELS.items():
        item = day_attributes.get(key)
        if not isinstance(item, dict):
            continue
        value = str(item.get("value") or "").strip()
        confidence = float(item.get("confidence") or 0.0)
        if (
            value
            and value != "未明确提及"
            and confidence >= 0.55
            and _has_direct_evidence(item)
        ):
            values.append(
                {
                    "key": key,
                    "label": label,
                    "value": value,
                    "confidence": round(confidence, 2),
                }
            )
    return values


def _merge_running_profile(
    running: dict[str, Any],
    day_profile: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not day_profile:
        return []
    updates: list[dict[str, Any]] = []
    running_attrs = running["attributes"]
    day_attrs = day_profile.get("attributes", {})
    for key, label in ATTRIBUTE_LABELS.items():
        item = day_attrs.get(key)
        if not isinstance(item, dict):
            continue
        value = str(item.get("value") or "").strip()
        confidence = float(item.get("confidence") or 0.0)
        if (
            not value
            or value == "未明确提及"
            or confidence < 0.45
            or not _has_direct_evidence(item)
        ):
            continue
        previous = running_attrs.get(key, {})
        previous_value = str(previous.get("value") or "未明确提及")
        previous_confidence = float(previous.get("confidence") or 0.0)
        if previous_value != "未明确提及" and previous_value == value and confidence <= previous_confidence + 0.03:
            continue
        if previous_value != "未明确提及" and confidence < previous_confidence:
            continue
        running_attrs[key] = {
            "value": value,
            "confidence": round(confidence, 2),
            "evidence": list(item.get("evidence", [])),
            "details": list(item.get("details", [])),
        }
        updates.append(
            {
                "key": key,
                "label": label,
                "value": value,
                "confidence": round(confidence, 2),
                "reason": "当日聊天出现新的明确线索",
            }
        )

    display_name = str(day_profile.get("display_name") or "").strip()
    if display_name and display_name != running.get("display_name"):
        running["display_name"] = display_name
    speech = day_profile.get("speech_style")
    if isinstance(speech, dict) and any(speech.get(key) for key in ("summary", "tone_tags", "example_quotes")):
        running["speech_style"] = speech
    if day_profile.get("overview"):
        running["overview"] = str(day_profile["overview"])
    if day_profile.get("stats"):
        running["stats"] = day_profile["stats"]
    if isinstance(day_profile.get("psychology"), dict):
        _merge_running_psychology(running, day_profile)
    if isinstance(day_profile.get("emotion_profile"), dict):
        running["emotion_profile"] = merge_emotion_profiles(
            running.get("emotion_profile"), day_profile.get("emotion_profile")
        )
    return updates


def _dedupe_strings(items: list[Any], limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = _clean(item)
        if not clean or clean in seen:
            continue
        seen.add(clean)
        result.append(clean)
        if len(result) >= limit:
            break
    return result


def _merge_running_psychology(
    running: dict[str, Any],
    day_profile: dict[str, Any],
) -> None:
    """按整体累积方式合并每日心理线索，避免后一天覆盖整个人格。"""
    day_psychology = day_profile.get("psychology")
    if not isinstance(day_psychology, dict):
        return
    psychology = running.get("psychology")
    if not isinstance(psychology, dict):
        running["psychology"] = day_psychology
        running["_psych_days"] = 1
        return

    previous_days = max(0, int(running.get("_psych_days") or 0))
    running["_psych_days"] = previous_days + 1
    dimensions = psychology.setdefault("dimensions", {})
    day_dimensions = day_psychology.get("dimensions") if isinstance(day_psychology.get("dimensions"), dict) else {}

    for key in PSYCHOLOGY_LABELS:
        if key == "jungian_functions":
            continue
        day_item = day_dimensions.get(key)
        if not isinstance(day_item, dict):
            continue
        day_value = _clean(day_item.get("value"))
        if not day_value or day_value in {"线索不足", "未明确提及"}:
            continue
        existing = dimensions.get(key)
        if not isinstance(existing, dict):
            dimensions[key] = dict(day_item)
            continue
        existing_value = _clean(existing.get("value"))
        existing_conf = float(existing.get("confidence") or 0.0)
        day_conf = float(day_item.get("confidence") or 0.0)
        if not existing_value or existing_value in {"线索不足", "未明确提及"} or day_conf >= existing_conf - 0.02:
            existing["value"] = day_value
            existing["confidence"] = round(max(existing_conf, day_conf), 2)
        existing["details"] = _dedupe_strings(
            list(existing.get("details", [])) + list(day_item.get("details", [])), 8
        )
        existing["evidence"] = _dedupe_strings(
            list(existing.get("evidence", [])) + list(day_item.get("evidence", [])), 5
        )
        dimensions[key] = existing

    previous_functions = {
        str(item.get("key")): dict(item)
        for item in (psychology.get("jungian_functions") or [])
        if isinstance(item, dict) and item.get("key") in JUNGIAN_ORDER
    }
    day_functions = {
        str(item.get("key")): dict(item)
        for item in (day_psychology.get("jungian_functions") or [])
        if isinstance(item, dict) and item.get("key") in JUNGIAN_ORDER
    }
    merged_functions: list[dict[str, Any]] = []
    for key in JUNGIAN_ORDER:
        previous = previous_functions.get(key)
        current = day_functions.get(key)
        if previous and current:
            previous_conf = max(0.1, float(previous.get("confidence") or 0.0))
            current_conf = max(0.1, float(current.get("confidence") or 0.0))
            previous_weight = max(1, previous_days) * max(0.3, previous_conf)
            current_weight = max(0.25, current_conf)
            previous_score = float(previous.get("score") or 0.0)
            current_score = float(current.get("score") or 0.0)
            score = round(
                (previous_score * previous_weight + current_score * current_weight)
                / (previous_weight + current_weight)
            )
            summary = _clean(current.get("summary")) if current_conf >= previous_conf else _clean(previous.get("summary"))
            merged_functions.append(
                {
                    **previous,
                    **current,
                    "key": key,
                    "score": int(max(0, min(100, score))),
                    "confidence": round(min(0.88, max(previous_conf, current_conf) + 0.01), 2),
                    "summary": summary or _clean(previous.get("summary")) or "当前行为证据不足",
                    "evidence": _dedupe_strings(
                        list(previous.get("evidence", [])) + list(current.get("evidence", [])), 4
                    ),
                }
            )
        elif previous or current:
            merged_functions.append(dict(previous or current or {}))

    if merged_functions:
        finalized, evaluation = finalize_jungian_functions(
            merged_functions,
            source="daily_merged",
            preferred_evaluation=psychology.get("jungian_evaluation"),
        )
        psychology["jungian_functions"] = finalized
        psychology["jungian_evaluation"] = evaluation
        jungian_item = dimensions.setdefault("jungian_functions", {})
        if not isinstance(jungian_item, dict):
            jungian_item = {}
            dimensions["jungian_functions"] = jungian_item
        jungian_item["value"] = evaluation["value"]
        jungian_item["confidence"] = evaluation["confidence"]
        jungian_item["functions"] = finalized
        jungian_item["evaluation"] = evaluation
        jungian_item["details"] = _dedupe_strings(
            [evaluation["summary"]]
            + [
                f"{item['key']}（{item['label']}）{item['score']} 分：{item['summary']}"
                for item in sorted(finalized, key=lambda func: int(func.get("rank") or 9))
            ],
            10,
        )
    psychology["source"] = "daily_merged"


def _merge_running_memories(running: dict[str, Any], day_memories: dict[str, Any]) -> None:
    target = running["memories"]
    target["summary"] = _clean(day_memories.get("summary")) or target.get("summary", "")
    for key, cap in (
        ("shared_events", 24),
        ("timeline", 80),
        ("emotional_peaks", 24),
        ("recent_records", 24),
    ):
        merged = list(target.get(key) or [])
        seen = {
            str(item.get("id") or (str(item.get("title") or ""), str(item.get("summary") or "")[:60]))
            for item in merged
            if isinstance(item, dict)
        }
        for item in day_memories.get(key, []):
            if not isinstance(item, dict):
                continue
            identity = str(item.get("id") or (str(item.get("title") or ""), str(item.get("summary") or "")[:60]))
            if identity in seen:
                continue
            seen.add(identity)
            merged.append(item)
        target[key] = merged[-cap:]

    for key, cap in (
        ("facts_about_speaker", 16),
        ("facts_about_other", 12),
        ("preferences", 12),
        ("promises", 10),
        ("running_jokes", 10),
    ):
        merged_strings = list(target.get(key) or [])
        for item in day_memories.get(key, []):
            text = _clean(item)
            if text and text not in merged_strings:
                merged_strings.append(text)
        target[key] = merged_strings[-cap:]
    target["emotion_stats"] = day_memories.get("emotion_stats", target.get("emotion_stats", {}))
    target["stats"] = day_memories.get("stats", target.get("stats", {}))


def _memory_worthiness(
    day_memories: dict[str, Any],
    profile_updates: list[dict[str, Any]],
    valid_dimensions: list[dict[str, Any]],
    day_messages: list[ChatMessage],
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    events = day_memories.get("shared_events", []) or []
    promises = day_memories.get("promises", []) or []
    preferences = day_memories.get("preferences", []) or []
    jokes = day_memories.get("running_jokes", []) or []
    facts = day_memories.get("facts_about_speaker", []) or []
    peaks = day_memories.get("emotional_peaks", []) or []
    max_emotion = max(
        [float(item.get("emotion_score") or 0.0) for item in peaks if isinstance(item, dict)]
        + [0.0]
    )

    if events:
        reasons.append(f"有 {len(events)} 段共同经历或计划")
    if promises:
        reasons.append(f"有 {len(promises)} 个约定/承诺")
    if (facts and valid_dimensions) or profile_updates:
        reasons.append("出现有长期价值的人物自述")
    if preferences:
        reasons.append("出现稳定的偏好或习惯线索")
    if max_emotion >= 0.52:
        reasons.append(f"出现情绪较强表达（{max_emotion:.2f}）")
    elif jokes and len(day_messages) >= 6:
        reasons.append("出现可复用的互动梗")

    score = min(
        1.0,
        0.03 * len(day_messages)
        + 0.18 * len(events)
        + 0.18 * len(promises)
        + 0.1 * len(preferences)
        + 0.08 * len(facts)
        + 0.06 * len(jokes)
        + 0.28 * max_emotion,
    )
    return round(score, 2), reasons


def _day_highlights(day_memories: dict[str, Any]) -> list[dict[str, Any]]:
    points = [
        item
        for item in day_memories.get("timeline", [])
        if isinstance(item, dict)
    ]
    type_bonus = {
        "event": 0.12,
        "promise": 0.11,
        "fact": 0.06,
        "preference": 0.05,
        "emotional": 0.02,
        "joke": 0.0,
    }
    points.sort(
        key=lambda item: (
            float(item.get("importance") or 0.0) * 0.8
            + float(item.get("emotion_score") or 0.0) * 0.2
            + type_bonus.get(str(item.get("type") or ""), 0.0),
            float(item.get("emotion_score") or 0.0),
        ),
        reverse=True,
    )
    return [
        {
            "id": point.get("id"),
            "type": point.get("type"),
            "type_label": point.get("type_label"),
            "title": point.get("title"),
            "summary": point.get("summary"),
            "timestamp": point.get("timestamp"),
            "emotion": point.get("emotion"),
            "emotion_score": point.get("emotion_score"),
            "importance": point.get("importance"),
        }
        for point in points[:4]
    ]


def _local_reaction(
    *,
    running: dict[str, Any],
    day_date: str,
    day_messages: list[ChatMessage],
    day_memories: dict[str, Any],
    highlights: list[dict[str, Any]],
    profile_updates: list[dict[str, Any]],
    included_days: list[str],
    emotion_triggers: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    name = running.get("display_name") or running.get("speaker") or "对方"
    pieces: list[str] = []
    if highlights:
        top = highlights[0]
        pieces.append(f"今天印象最深的是「{top.get('title') or '刚才的话题'}」")
        if float(top.get("emotion_score") or 0.0) >= 0.48:
            pieces.append(f"那会儿情绪有点{top.get('emotion') or '兴奋'}")
    else:
        pieces.append("今天主要是日常寒暄，没有需要长期记下的重要变化")

    promises = day_memories.get("promises", []) or []
    if promises:
        pieces.append(f"我记下了约定：{_shorten(promises[0], 54)}")
    if profile_updates:
        first_update = next(
            (
                item
                for item in profile_updates
                if item.get("key") not in {"name", "gender", "age", "sexual_orientation"}
            ),
            profile_updates[0],
        )
        pieces.append(f"也更清楚了自己的{first_update['label']}：{_shorten(first_update['value'], 32)}")
    if emotion_triggers:
        first_trigger = emotion_triggers[0]
        pieces.append(
            f"今天还发现，遇到“{_shorten(first_trigger.get('cause'), 24)}”时容易{first_trigger.get('emotion') or '有情绪'}"
        )
    if day_messages:
        pieces.append(f"这一天一共聊了 {len(day_messages)} 条消息")

    text = f"（以{name}的身份回看 {day_date}）" + "；".join(pieces) + "。"
    cutoff = _memory_cutoff(day_date, day_messages)
    return {
        "text": text,
        "source": "local_prefix",
        "as_of": day_date,
        "memory_cutoff": cutoff,
        "included_days": included_days,
        "uses_future_confirmed": False,
        "future_leak_guard": True,
    }


def _try_ai_reaction(
    *,
    channel_id: str,
    config: dict[str, Any],
    running: dict[str, Any],
    day_date: str,
    day_messages: list[ChatMessage],
    included_days: list[str],
) -> Optional[dict[str, Any]]:
    channel = config.get("channels", {}).get(channel_id, {})
    if str(channel.get("type", "openai_compatible")).lower() == "heuristic":
        return None
    system_prompt = build_system_prompt(running)
    day_lines = []
    for message in day_messages:
        content = re.sub(r"\s+", " ", message.content).strip()[:600]
        time_part = f"{message.timestamp} " if message.timestamp else ""
        day_lines.append(f"{time_part}{message.speaker}：{content}")
    prompt = f"""今天是 {day_date}。请以角色「{running.get('display_name') or running.get('speaker')}」的第一人称，对截至今天的这段对话写一个简短的每日 react（2-4 句）。

严格限制：
- 只能使用你当前角色设定中截至 {day_date} 的记忆，以及下面这一天的聊天记录。
- 绝对不能提及 {day_date} 之后发生的任何事，也不能假装知道未来。
- 用自然口语表达感受、记住的事和约定，不要写成报告。

当天聊天记录：
{chr(10).join(day_lines[:300])}
"""
    try:
        text = call_chat(
            channel_id,
            config,
            system_prompt + f"\n\n【时间隔离】当前回看日期是 {day_date}；严禁使用该日期之后的记忆。",
            prompt,
            temperature=0.65,
        )
    except LLMError:
        return None
    return {
        "text": text.strip(),
        "source": "ai_prefix",
        "as_of": day_date,
        "memory_cutoff": _memory_cutoff(day_date, day_messages),
        "included_days": included_days,
        "uses_future_confirmed": False,
        "future_leak_guard": True,
    }


def _memory_cutoff(day_date: str, day_messages: list[ChatMessage]) -> str:
    timestamps = [
        parsed
        for parsed in (parse_timestamp(message.timestamp) for message in day_messages if message.timestamp)
        if parsed is not None
    ]
    if timestamps:
        return max(timestamps).strftime("%Y-%m-%d %H:%M:%S")
    return day_date if day_date != "未标日期" else ""


def _has_direct_evidence(item: dict[str, Any]) -> bool:
    evidence = [str(quote).strip() for quote in item.get("evidence", []) if str(quote).strip()]
    if not evidence:
        return False
    return any(not quote.startswith("依据") for quote in evidence)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _shorten(value: Any, limit: int) -> str:
    text = _clean(value)
    if len(text) > limit:
        return text[: max(1, limit - 1)].rstrip() + "…"
    return text

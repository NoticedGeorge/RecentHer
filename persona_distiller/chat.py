from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Optional

from .config import default_channel_id
from .emotion import EMOTION_PROMPT_HEADER, render_emotion_prompt
from .features import build_system_prompt
from .llm import LLMError
from .parsers import parse_timestamp


MAX_USER_MESSAGE_CHARS = 4000
DEFAULT_HISTORY_MESSAGES = 24
DEFAULT_HISTORY_CHARS = 12000


def validate_user_message(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError("消息不能为空")
    if len(text) > MAX_USER_MESSAGE_CHARS:
        raise ValueError(f"消息过长，请控制在 {MAX_USER_MESSAGE_CHARS} 字以内")
    return text


def resolve_chat_channel(
    config: dict[str, Any],
    profile: dict[str, Any],
    analysis_channel: Any,
    requested: Any,
) -> tuple[str, dict[str, Any]]:
    channels = config.get("channels", {})
    requested_id = str(requested or "").strip()
    if requested_id:
        channel_id = requested_id
    else:
        channel_id = str(
            profile.get("ai_channel")
            or analysis_channel
            or default_channel_id(config)
        )
    if channel_id not in channels:
        raise LLMError(f"未知的聊天渠道：{channel_id}")
    channel = channels[channel_id]
    channel_type = str(channel.get("type", "openai_compatible")).lower()
    if channel_type == "heuristic":
        raise LLMError(
            "当前聊天渠道是本地规则，无法生成自由对话；请在聊天面板选择已配置的 AI 渠道（例如 DeepSeek）。"
        )
    return channel_id, channel


def chat_temperature(channel: dict[str, Any], config: dict[str, Any]) -> float:
    llm_config = config.get("llm", {})
    return float(
        channel.get("chat_temperature", llm_config.get("chat_temperature", 0.8))
    )


def build_chat_system_prompt(
    profile: dict[str, Any],
    user_message: str,
    emotion_state: Optional[dict[str, Any]] = None,
    *,
    emotion_mode: bool = True,
) -> tuple[str, list[str]]:
    base = str(profile.get("system_prompt") or "").strip()
    if not base:
        base = build_system_prompt(profile)
    now = datetime.now()
    time_query_context = build_time_query_context(profile, user_message, now)
    recalled = _unique([*time_query_context, *recall_memories(profile, user_message)], 12)
    time_context = profile.get("time_context") if isinstance(profile.get("time_context"), dict) else {}
    memories = profile.get("memories") if isinstance(profile.get("memories"), dict) else {}
    memory_stats = memories.get("stats") if isinstance(memories.get("stats"), dict) else {}
    stats = profile.get("stats") if isinstance(profile.get("stats"), dict) else {}
    chat_last = (
        time_context.get("chat_last_at")
        or memory_stats.get("latest_at")
        or stats.get("last_seen")
        or ""
    )
    weekday = "一二三四五六日"[now.weekday()]
    time_lines = [
        "【当前时间与时间感】",
        f"- 今天是 {now.strftime('%Y-%m-%d')}（星期{weekday}），现在是 {now.strftime('%H:%M')}。",
    ]
    if chat_last:
        time_lines.append(f"- 聊天记录最近时间是 {chat_last}。")
    time_lines.append("- 你有正常的时间感：可以自然提到今天几号、星期几、距离某件事过了多久。")
    time_lines.append("- 越近、情绪越强的记忆越清楚；越久远的记忆越模糊，只剩大意。")
    time_lines.append("- 用户问上周、上个月、最近三周或某天发生了什么时，优先直接说出对应时段最重要的事件与日期。")
    lines = [
        base,
        "",
        *time_lines,
        "",
        "【连续聊天要求】",
        "- 你正在和用户进行连续对话，结合上下文自然接话，保持角色、记忆与表达习惯一致。",
        "- 如果用户提到聊天记录中的共同经历、约定或内部梗，优先结合记忆回应，但不要机械背诵，也不要声称自己“看过聊天记录”。",
        "- 被问到久远且已经模糊的细节时，像真人一样说记不太清，不要强行精确复述。",
        "- 对记忆中没有的精确事实保持克制，不要编造。",
        "- 如果本轮给出了“时间范围命中”，先直接回答该范围里最重要的事件，再补充感受或细节。",
    ]
    if emotion_mode:
        if EMOTION_PROMPT_HEADER not in base:
            emotion_lines = render_emotion_prompt(profile, emotion_state)
            if emotion_lines:
                lines.append("")
                lines.extend(emotion_lines)
        elif isinstance(emotion_state, dict):
            lines.append("")
            lines.append("【本轮情绪状态（必须遵守）】")
            emotion = str(emotion_state.get("emotion") or "平稳")
            intensity = round(float(emotion_state.get("intensity") or 0.0) * 100)
            lines.append(f"- 当前情绪：{emotion}（强度 {intensity}%）。")
            scores = emotion_state.get("scores") if isinstance(emotion_state.get("scores"), dict) else {}
            if scores:
                score_text = " / ".join(
                    f"{label} {round(float(scores.get(label) or 0.0) * 100)}%"
                    for label in ("开心", "难过", "愤怒", "兴奋", "平稳")
                )
                lines.append(f"- 五维情绪值：{score_text}。")
            delta = round(float(emotion_state.get("emotion_delta") or 0.0) * 100)
            if delta:
                lines.append(f"- 本轮情绪变化：{delta:+d}%。")
            if emotion_state.get("cause"):
                lines.append(f"- 触发原因：{emotion_state['cause']}。")
            if emotion_state.get("similar_causes"):
                lines.append("- 相似联想：" + "、".join(emotion_state["similar_causes"][:4]) + "。")
            if emotion_state.get("reply_hint"):
                lines.append(f"- 本轮表现：{emotion_state['reply_hint']}")
            if emotion_state.get("reply_length_hint"):
                lines.append(f"- 回复长度参考：{emotion_state['reply_length_hint']}。")
            if emotion_state.get("did_reply") is False:
                lines.append("- 本轮情绪要求不回复；保持沉默或冷处理，不要为了礼貌强行接话。")
            lines.append("- 情绪具有连续性：普通波动按小步变化，不要上一轮还在生气，下一轮立刻热情讨好或长篇道歉；也不要被平均句长机械限制。")
    else:
        lines.append("")
        lines.append("【情绪模式】本轮已关闭：按普通角色语气自然回复，不启用主动冷处理或不回消息。")
    if time_query_context:
        lines.append("【本轮时间范围记忆直答】")
        lines.extend(f"- {item}" for item in time_query_context)
    remaining_recalled = [item for item in recalled if item not in time_query_context]
    if remaining_recalled:
        lines.append("【本轮相关记忆】")
        lines.extend(f"- {item}" for item in remaining_recalled)
    return "\n".join(lines), recalled


def _month_key(value: datetime) -> str:
    return value.strftime("%Y-%m")


def _week_key(value: datetime) -> str:
    iso = value.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _window_week(value: datetime) -> tuple[datetime, datetime]:
    monday = (value - timedelta(days=value.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    return monday, monday + timedelta(days=6)


def _window_month(value: datetime) -> tuple[datetime, datetime]:
    start = value.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if value.month == 12:
        end = datetime(value.year + 1, 1, 1) - timedelta(days=1)
    else:
        end = datetime(value.year, value.month + 1, 1) - timedelta(days=1)
    return start, end


def _short_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: max(1, limit - 1)].rstrip() + "…"


def _format_period_hit(
    *,
    label: str,
    start: str,
    end: str,
    importance_level: str,
    importance: Any,
    emotion_level: str,
    summary: str,
    top_events: list[dict[str, Any]],
    first_impressions: list[dict[str, Any]] | None = None,
    note: str = "",
) -> list[str]:
    lines = [
        f"时间范围命中：{label}（{start}～{end}）"
        + (f"；{note}" if note else ""),
        f"该时段重要性：{importance_level}（{importance}）；情绪等级：{emotion_level}。",
    ]
    if top_events:
        rendered = []
        for event in top_events[:3]:
            title = _short_text(event.get("title"), 42)
            event_date = event.get("date") or ""
            event_summary = _short_text(event.get("summary"), 84)
            rendered.append(f"{event_date} {title}——{event_summary}".strip())
        lines.append("最重要事件：" + "；".join(rendered))
        direct_title = top_events[0].get("title") or "最重要事件"
        lines.append(f"直接回答要求：先直接说出“{direct_title}”这件事，并带上具体日期，不要泛泛说记不清。")
    elif summary:
        lines.append("该时段摘要：" + _short_text(summary, 160))
    if first_impressions:
        day_lines = [
            _short_text(item.get("text"), 130)
            for item in first_impressions[:7]
            if isinstance(item, dict) and item.get("text")
        ]
        if day_lines:
            lines.append("每日第一印象：" + "；".join(day_lines))
    return lines


def build_time_query_context(
    profile: dict[str, Any],
    query: str,
    now: Optional[datetime] = None,
) -> list[str]:
    """识别“上周/上个月/某天/最近三周”等时间查询，并直接返回记忆层级中的命中内容。"""
    memories = profile.get("memories")
    if not isinstance(memories, dict):
        return []
    hierarchy = memories.get("hierarchy") if isinstance(memories.get("hierarchy"), dict) else {}
    daily = [
        item
        for item in (memories.get("daily_summaries") or hierarchy.get("daily") or [])
        if isinstance(item, dict)
    ]
    weekly = [
        item
        for item in (memories.get("weekly_summaries") or hierarchy.get("weekly") or [])
        if isinstance(item, dict)
    ]
    monthly = [
        item
        for item in (memories.get("monthly_summaries") or hierarchy.get("monthly") or [])
        if isinstance(item, dict)
    ]
    first_impressions = [
        item
        for item in (memories.get("first_impressions") or hierarchy.get("first_impressions") or [])
        if isinstance(item, dict)
    ]
    if not (daily or weekly or monthly or first_impressions):
        return []

    text = str(query or "")
    current = now or datetime.now()
    time_context = profile.get("time_context") if isinstance(profile.get("time_context"), dict) else {}
    chat_last_raw = (
        time_context.get("chat_last_at")
        or (memories.get("stats") or {}).get("latest_at")
        or (profile.get("stats") or {}).get("last_seen")
    )
    chat_last = parse_timestamp(str(chat_last_raw or "")) if chat_last_raw else None
    chat_last_date = chat_last.strftime("%Y-%m-%d") if chat_last else ""

    def find_week(target: datetime) -> Optional[dict[str, Any]]:
        key = _week_key(target)
        return next((item for item in weekly if item.get("week_key") == key), None)

    def find_month(target: datetime) -> Optional[dict[str, Any]]:
        key = _month_key(target)
        return next((item for item in monthly if item.get("month_key") == key), None)

    def week_lines(item: dict[str, Any], label: str, note: str = "") -> list[str]:
        return _format_period_hit(
            label=label,
            start=str(item.get("start_date") or item.get("first_date") or ""),
            end=str(item.get("end_date") or item.get("last_date") or ""),
            importance_level=str(item.get("importance_level") or "低"),
            importance=item.get("importance", 0),
            emotion_level=str(item.get("emotion_level") or "平稳"),
            summary=str(item.get("summary") or ""),
            top_events=[event for event in item.get("top_events", []) if isinstance(event, dict)],
            first_impressions=[
                day for day in item.get("first_impressions", []) if isinstance(day, dict)
            ],
            note=note,
        )

    def month_lines(item: dict[str, Any], label: str, note: str = "") -> list[str]:
        return _format_period_hit(
            label=label,
            start=str(item.get("start_date") or item.get("first_date") or ""),
            end=str(item.get("end_date") or item.get("last_date") or ""),
            importance_level=str(item.get("importance_level") or "低"),
            importance=item.get("importance", 0),
            emotion_level=str(item.get("emotion_level") or "平稳"),
            summary=str(item.get("summary") or ""),
            top_events=[event for event in item.get("top_events", []) if isinstance(event, dict)],
            first_impressions=[
                day for day in item.get("first_impressions", []) if isinstance(day, dict)
            ],
            note=note,
        )

    explicit_date = re.search(r"(20\d{2})-(\d{1,2})-(\d{1,2})", text)
    chinese_date = re.search(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]", text)
    if explicit_date:
        target_date = f"{explicit_date.group(1)}-{int(explicit_date.group(2)):02d}-{int(explicit_date.group(3)):02d}"
        item = next((day for day in daily if day.get("date") == target_date), None)
        if item:
            return [
                f"时间范围命中：{target_date}",
                f"每日第一印象：{_short_text(item.get('first_impression'), 160)}",
                f"该日值得记住程度：{item.get('remember_level', '低')}；情绪等级：{item.get('emotion_level', '平稳')}；周重要性：{item.get('week_importance_level', '低')}；月重要性：{item.get('month_importance_level', '低')}。",
                f"直接回答要求：优先说出“{(item.get('top_event') or {}).get('title') or '当日最重要的事'}”，再补充感受。",
            ]
        return [f"时间范围命中：{target_date}；聊天记忆中没有这一天的记录，不要编造。"]
    if chinese_date:
        year = current.year
        month = int(chinese_date.group(1))
        day = int(chinese_date.group(2))
        if month > current.month and len(daily) > 0:
            years = sorted({int(str(item.get("date", "0000"))[:4]) for item in daily if item.get("date")})
            if years:
                year = years[-1]
        target_date = f"{year:04d}-{month:02d}-{day:02d}"
        item = next((day for day in daily if day.get("date") == target_date), None)
        if item:
            return [
                f"时间范围命中：{target_date}",
                f"每日第一印象：{_short_text(item.get('first_impression'), 160)}",
                f"直接回答要求：说出“{(item.get('top_event') or {}).get('title') or '当日最重要的事'}”，并带上日期。",
            ]
        return [f"时间范围命中：{target_date}；聊天记忆中没有这一天的记录，不要编造。"]

    if re.search(r"近三周|最近三周|这三周|最近21天|最近三周内", text):
        days = sorted(first_impressions, key=lambda item: str(item.get("date")), reverse=True)[:21]
        if days:
            return _format_period_hit(
                label="最近三周",
                start=str(min(item.get("date") for item in days)),
                end=str(max(item.get("date") for item in days)),
                importance_level="高",
                importance=round(
                    sum(float(item.get("memory_worthiness") or 0.0) for item in days) / len(days), 2
                ),
                emotion_level="按每日记录",
                summary="按日期列出最近三周每天的第一印象与最重要事件。",
                top_events=[
                    item.get("top_event")
                    for item in days
                    if isinstance(item.get("top_event"), dict)
                ][:4],
                first_impressions=days,
            )
        return ["时间范围命中：最近三周；当前没有近三周记忆。"]

    if re.search(r"上周|上个星期|上星期|上一个星期", text):
        target = current - timedelta(days=7)
        item = find_week(target)
        if item:
            return week_lines(item, "上周")
        if chat_last:
            fallback_target = chat_last - timedelta(days=7)
            item = find_week(fallback_target)
            if item:
                return week_lines(item, "上周", note=f"按聊天记录最近日期 {chat_last_date} 相对回看")
        if weekly:
            latest = weekly[-1]
            return week_lines(
                latest,
                "最近可用周",
                note=f"当前日期对应的上周没有记录；聊天记录覆盖到 {chat_last_date or latest.get('last_date')}",
            )
        return [f"时间范围命中：上周；聊天记录中没有对应记录（最近聊天到 {chat_last_date or '未知'}），不要编造。"]

    if re.search(r"这周|本周|这个星期|这星期", text):
        item = find_week(current)
        if item:
            return week_lines(item, "本周")
        if chat_last:
            item = find_week(chat_last)
            if item:
                return week_lines(item, "聊天记录最近一周", note=f"按聊天记录最近日期 {chat_last_date} 回看")
        return ["时间范围命中：本周；当前没有本周记录。"]

    if re.search(r"上个月|上月|上一个?月", text):
        previous_month_day = current.replace(day=1) - timedelta(days=1)
        item = find_month(previous_month_day)
        if item:
            return month_lines(item, "上个月")
        if chat_last:
            previous_chat_month = chat_last.replace(day=1) - timedelta(days=1)
            item = find_month(previous_chat_month)
            if item:
                return month_lines(item, "上个月", note=f"按聊天记录最近日期 {chat_last_date} 相对回看")
        if monthly:
            return month_lines(
                monthly[-1],
                "最近可用月",
                note=f"当前日期对应的上个月没有记录；聊天记录覆盖到 {chat_last_date or monthly[-1].get('last_date')}",
            )
        return [f"时间范围命中：上个月；聊天记录中没有对应记录（最近聊天到 {chat_last_date or '未知'}）。"]

    if re.search(r"这个月|本月", text):
        item = find_month(current)
        if item:
            return month_lines(item, "本月")
        if chat_last:
            item = find_month(chat_last)
            if item:
                return month_lines(item, "聊天记录最近一月", note=f"按聊天记录最近日期 {chat_last_date} 回看")
        return ["时间范围命中：本月；当前没有本月记录。"]

    if re.search(r"今天|今日", text):
        target_date = current.strftime("%Y-%m-%d")
        item = next((day for day in daily if day.get("date") == target_date), None)
        if item:
            return [
                f"时间范围命中：今天（{target_date}）",
                f"每日第一印象：{_short_text(item.get('first_impression'), 160)}",
                f"直接回答要求：先说出今天最重要的事“{(item.get('top_event') or {}).get('title') or '日常交流'}”。",
            ]
        return [f"时间范围命中：今天（{target_date}）；今天没有聊天记忆。"]

    if re.search(r"昨天|昨日", text):
        target_date = (current - timedelta(days=1)).strftime("%Y-%m-%d")
        item = next((day for day in daily if day.get("date") == target_date), None)
        if item:
            return [
                f"时间范围命中：昨天（{target_date}）",
                f"每日第一印象：{_short_text(item.get('first_impression'), 160)}",
                f"直接回答要求：先说出昨天最重要的事“{(item.get('top_event') or {}).get('title') or '日常交流'}”。",
            ]
        return [f"时间范围命中：昨天（{target_date}）；昨天没有聊天记忆。"]

    if re.search(r"前天", text):
        target_date = (current - timedelta(days=2)).strftime("%Y-%m-%d")
        item = next((day for day in daily if day.get("date") == target_date), None)
        if item:
            return [
                f"时间范围命中：前天（{target_date}）",
                f"每日第一印象：{_short_text(item.get('first_impression'), 160)}",
            ]
        return [f"时间范围命中：前天（{target_date}）；前天没有聊天记忆。"]

    return []


def recall_memories(
    profile: dict[str, Any], query: str, limit: int = 6
) -> list[str]:
    memories = profile.get("memories")
    if not isinstance(memories, dict):
        return []
    candidates = _memory_candidates(memories)
    if not candidates:
        return []
    tokens = _query_tokens(query)
    asks_memory = bool(
        re.search(
            r"记得|还记得|上次|之前|聊过|说过|答应|约定|周末|那天|那次|回忆|后来|今天|最近|昨天|昨晚|几号|星期|上周|这周|上个月|本月|最近三周|近三周",
            query,
        )
    )
    scored: list[tuple[int, int, str]] = []
    for index, text in enumerate(candidates):
        lower = text.lower()
        score = sum(2 if len(token) >= 2 else 1 for token in tokens if token in lower)
        if score > 0:
            scored.append((score, index, text))
    if not scored and asks_memory:
        return candidates[:limit]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return _unique([item[2] for item in scored], limit)


def prepare_history(
    history: Any,
    max_messages: Optional[int] = None,
    max_chars: Optional[int] = None,
) -> list[dict[str, str]]:
    message_limit = int(max_messages or DEFAULT_HISTORY_MESSAGES)
    char_limit = int(max_chars or DEFAULT_HISTORY_CHARS)
    if not isinstance(history, list):
        return []
    selected: list[dict[str, str]] = []
    used = 0
    for item in reversed(history):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip()
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if len(content) > 4000:
            content = content[:3999].rstrip() + "…"
        if selected and (len(selected) >= message_limit or used + len(content) > char_limit):
            break
        selected.append({"role": role, "content": content})
        used += len(content)
    selected.reverse()
    return selected


def _memory_candidates(memories: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    summary = str(memories.get("summary") or "").strip()
    if summary:
        candidates.append(f"记忆摘要：{summary}")
    for point in memories.get("timeline", []):
        if not isinstance(point, dict):
            continue
        title = str(point.get("title") or "").strip()
        point_summary = str(point.get("summary") or "").strip()
        if not title and not point_summary:
            continue
        timestamp = str(point.get("timestamp") or point.get("date") or "").strip()
        relative = str(point.get("relative_time") or "").strip()
        retention = float(point.get("retention") or 0.0)
        clarity = str(point.get("memory_clarity") or "清晰")
        emotion_note = ""
        if point.get("emotion") and point.get("emotion") not in {"平稳", "平静"}:
            emotion_note = f"［{point.get('emotion')} {point.get('emotion_score', 0)}］"
        time_note = f"（{timestamp}，{relative}）" if timestamp else f"（{relative or '时间未记录'}）"
        if retention >= 0.7:
            text = f"[{clarity}]{time_note}{emotion_note}{title}：{point_summary}"
        elif retention >= 0.38:
            text = f"[有些模糊]{time_note}{emotion_note}大概记得{title}：{point_summary[:72]}，细节记不太清"
        else:
            text = f"[很模糊]{time_note}{emotion_note}只隐约记得和「{title[:18] or '旧事'}」有关，具体内容已经模糊"
        candidates.append(text[:240])
    for record in memories.get("recent_records", []):
        if not isinstance(record, dict):
            continue
        content = str(record.get("content") or "").strip()
        if not content:
            continue
        timestamp = str(record.get("timestamp") or record.get("date") or "").strip()
        speaker = str(record.get("speaker") or "").strip()
        emotion = ""
        if record.get("is_emotional"):
            emotion = f"（情绪{record.get('emotion', '兴奋')} {record.get('emotion_score', 0)}）"
        candidates.append(f"最近记录（{timestamp or '时间未记录'}）{speaker}{emotion}：{content[:140]}")
    for event in memories.get("shared_events", []):
        if isinstance(event, dict):
            title = str(event.get("title") or "").strip()
            event_summary = str(event.get("summary") or "").strip()
            if not title and not event_summary:
                continue
            label = "共同经历"
            if event.get("date"):
                label += f"（{event['date']}）"
            text = f"{label}：{title}——{event_summary}".rstrip("—")
            candidates.append(text[:220])
        elif event:
            candidates.append(f"共同经历：{str(event)[:200]}")
    for key, label in (
        ("facts_about_speaker", "人物事实"),
        ("facts_about_other", "对方信息"),
        ("preferences", "偏好习惯"),
        ("promises", "约定承诺"),
        ("running_jokes", "内部梗"),
    ):
        items = memories.get(key, [])
        if isinstance(items, list):
            for item in items:
                if item:
                    candidates.append(f"{label}：{str(item)[:180]}")
    hierarchy = memories.get("hierarchy") if isinstance(memories.get("hierarchy"), dict) else {}
    weekly = memories.get("weekly_summaries") or hierarchy.get("weekly") or []
    for week in weekly if isinstance(weekly, list) else []:
        if not isinstance(week, dict):
            continue
        summary = str(week.get("summary") or "").strip()
        if summary:
            candidates.append(
                f"周记忆（{week.get('start_date')}～{week.get('end_date')}，重要性{week.get('importance_level', '低')}）：{summary[:190]}"
            )
    monthly = memories.get("monthly_summaries") or hierarchy.get("monthly") or []
    for month in monthly if isinstance(monthly, list) else []:
        if not isinstance(month, dict):
            continue
        summary = str(month.get("summary") or "").strip()
        if summary:
            candidates.append(
                f"月记忆（{month.get('month_key')}，重要性{month.get('importance_level', '低')}）：{summary[:190]}"
            )
    first_impressions = memories.get("first_impressions") or hierarchy.get("first_impressions") or []
    for item in first_impressions if isinstance(first_impressions, list) else []:
        if isinstance(item, dict) and item.get("text"):
            candidates.append(f"每日第一印象：{str(item['text'])[:190]}")
    return candidates


def _query_tokens(query: str) -> list[str]:
    text = str(query or "").lower()
    stop = {"我们", "什么", "怎么", "一下", "可以", "记得", "之前", "聊过", "还记"}
    tokens: list[str] = []
    for chunk in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_]+", text):
        if re.fullmatch(r"[a-z0-9_]+", chunk):
            if len(chunk) >= 2:
                tokens.append(chunk)
            continue
        for index in range(len(chunk) - 1):
            gram = chunk[index : index + 2]
            if gram not in stop:
                tokens.append(gram)
    return list(dict.fromkeys(tokens))


def _unique(items: list[str], limit: int) -> list[str]:
    result: list[str] = []
    for item in items:
        if item and item not in result:
            result.append(item)
        if len(result) >= limit:
            break
    return result

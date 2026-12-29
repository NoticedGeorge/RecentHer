from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

import yaml

from .features import ATTRIBUTE_LABELS, PSYCHOLOGY_LABELS


EXPORT_META = {
    "md": ("text/markdown; charset=utf-8", "md"),
    "markdown": ("text/markdown; charset=utf-8", "md"),
    "json": ("application/json; charset=utf-8", "json"),
    "yaml": ("application/x-yaml; charset=utf-8", "yaml"),
    "yml": ("application/x-yaml; charset=utf-8", "yaml"),
}


def export_profile(profile: dict[str, Any], fmt: str) -> tuple[bytes, str, str]:
    normalized = fmt.lower().strip()
    if normalized not in EXPORT_META:
        raise ValueError("不支持的导出格式，可选 md / json / yaml")
    mime, extension = EXPORT_META[normalized]
    if normalized == "json":
        content = json.dumps(profile, ensure_ascii=False, indent=2)
    elif normalized in {"yaml", "yml"}:
        content = yaml.safe_dump(
            profile,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
    else:
        content = export_markdown(profile)
    return content.encode("utf-8"), mime, extension


def export_markdown(profile: dict[str, Any]) -> str:
    name = profile.get("display_name") or profile.get("speaker") or "未知对象"
    speaker = profile.get("speaker") or name
    attributes = profile.get("attributes", {})
    speech = profile.get("speech_style", {})
    stats = profile.get("stats", {})
    lines: list[str] = []
    lines.append(f"# {name} 人物画像")
    lines.append("")
    lines.append(f"> 聊天昵称：{speaker} ｜ 画像置信度：{_percent(profile.get('confidence', 0))} ｜ 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    if profile.get("overview"):
        lines.append("## 人物速写")
        lines.append("")
        lines.append(str(profile["overview"]))
        lines.append("")

    lines.append("## 基础画像")
    lines.append("")
    lines.append("| 维度 | 内容 | 置信度 | 依据 |")
    lines.append("| --- | --- | --- | --- |")
    for key, label in ATTRIBUTE_LABELS.items():
        item = attributes.get(key, {})
        value = _md_cell(item.get("value", "未明确提及"))
        confidence = _percent(item.get("confidence", 0))
        evidence = "<br>".join(_md_cell(quote) for quote in item.get("evidence", [])[:3])
        lines.append(f"| {label} | {value} | {confidence} | {evidence} |")
    lines.append("")

    lines.append("### 轮廓详情")
    lines.append("")
    for key, label in ATTRIBUTE_LABELS.items():
        item = attributes.get(key, {})
        details = [str(detail) for detail in item.get("details", []) if detail]
        if not details:
            continue
        lines.append(f"- **{label}**：{'；'.join(details[:5])}")
    lines.append("")

    psychology = profile.get("psychology", {})
    if isinstance(psychology, dict) and psychology:
        lines.append("## 心理画像")
        lines.append("")
        if psychology.get("summary"):
            lines.append(f"- 心理总览：{psychology['summary']}")
        dimensions = psychology.get("dimensions", {})
        if isinstance(dimensions, dict):
            for key, label in PSYCHOLOGY_LABELS.items():
                item = dimensions.get(key, {})
                if not isinstance(item, dict):
                    continue
                value = item.get("value", "线索不足")
                confidence = _percent(item.get("confidence", 0))
                lines.append(f"- **{label}**：{value}（置信度 {confidence}）")
                details = [str(detail) for detail in item.get("details", []) if detail]
                if details:
                    lines.append(f"  - 表现与边界：{'；'.join(details[:4])}")
        functions = psychology.get("jungian_functions", [])
        if isinstance(functions, list) and functions:
            lines.append("- 荣格八维功能倾向：")
            for item in functions:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"  - {item.get('key', '')}（{item.get('label', '')}）"
                    f"{item.get('score', 0)} 分 / 置信度 {_percent(item.get('confidence', 0))}："
                    f"{item.get('summary', '')}"
                )
        evaluation = psychology.get("jungian_evaluation", {})
        if isinstance(evaluation, dict) and evaluation:
            if evaluation.get("value"):
                lines.append(f"- 八维综合评估：{evaluation['value']}")
            if evaluation.get("summary"):
                lines.append(f"  - 参考依据：{evaluation['summary']}")
            if evaluation.get("reference_note"):
                lines.append(f"  - 说明：{evaluation['reference_note']}")
        rules = psychology.get("roleplay_rules", [])
        if isinstance(rules, list) and rules:
            lines.append("- 心理一致性硬规则：")
            for index, rule in enumerate(rules[:12], start=1):
                lines.append(f"  {index}. {rule}")
        if psychology.get("disclaimer"):
            lines.append(f"- 说明：{psychology['disclaimer']}")
        lines.append("")

    memories = profile.get("memories", {})
    if isinstance(memories, dict) and any(
        memories.get(key) for key in (
            "summary",
            "shared_events",
            "facts_about_speaker",
            "facts_about_other",
            "preferences",
            "promises",
            "running_jokes",
            "timeline",
            "emotional_peaks",
            "recent_records",
            "stats",
        )
    ):
        lines.append("## 共同记忆")
        lines.append("")
        if memories.get("summary"):
            lines.append(f"- 记忆摘要：{memories['summary']}")
        memory_stats = memories.get("stats", {})
        if isinstance(memory_stats, dict) and memory_stats:
            lines.append(
                f"- 时间轴统计：{memory_stats.get('total_points', 0)} 个记忆点；"
                f"{memory_stats.get('emotional_peak_count', 0)} 个情绪峰值；"
                f"{memory_stats.get('recent_record_count', 0)} 条最近记录；"
                f"平均保留度 {_percent(memory_stats.get('average_retention', 0))}"
            )
            if memory_stats.get("earliest_at") or memory_stats.get("latest_at"):
                lines.append(
                    f"- 记忆时间范围：{memory_stats.get('earliest_at') or '未知'} → {memory_stats.get('latest_at') or '未知'}"
                )
        peaks = memories.get("emotional_peaks", [])
        if isinstance(peaks, list) and peaks:
            lines.append("- 情绪强烈的记忆点：")
            for point in peaks[:8]:
                if not isinstance(point, dict):
                    continue
                when = point.get("timestamp") or point.get("date") or "时间未记录"
                lines.append(
                    f"  - （{when}｜{point.get('emotion', '平稳')} {point.get('emotion_score', 0)}）"
                    f"{point.get('title', '')}：{point.get('summary', '')}"
                )
        recent_records = memories.get("recent_records", [])
        if isinstance(recent_records, list) and recent_records:
            lines.append("- 最近聊天记录点：")
            for record in recent_records[:10]:
                if not isinstance(record, dict):
                    continue
                when = record.get("timestamp") or record.get("date") or "时间未记录"
                lines.append(
                    f"  - （{when}）{record.get('speaker', '')}：{record.get('content', '')}"
                )
        timeline = memories.get("timeline", [])
        if isinstance(timeline, list) and timeline:
            lines.append("- 记忆时间轴（越远越模糊）：")
            for point in timeline[:16]:
                if not isinstance(point, dict):
                    continue
                when = point.get("timestamp") or point.get("date") or "时间未记录"
                lines.append(
                    f"  - [{point.get('memory_clarity', '清晰')}｜保留 {_percent(point.get('retention', 0))}]"
                    f"（{when}，{point.get('relative_time', '')}）{point.get('title', '')}：{point.get('summary', '')}"
                )
        events = memories.get("shared_events", [])
        if isinstance(events, list) and events:
            lines.append("- 共同经历：")
            for event in events[:10]:
                if not isinstance(event, dict):
                    continue
                date_part = f"（{event.get('date')}）" if event.get("date") else ""
                title = event.get("title", "")
                summary = event.get("summary", "")
                participants = "、".join(event.get("participants", [])[:6])
                participants_part = f"［{participants}］" if participants else ""
                lines.append(f"  - {date_part}{title}{participants_part}：{summary}")
        for key, label in (
            ("facts_about_speaker", "人物事实"),
            ("facts_about_other", "关于对方"),
            ("preferences", "偏好与习惯"),
            ("promises", "约定与承诺"),
            ("running_jokes", "内部梗与玩笑"),
        ):
            items = memories.get(key, [])
            if isinstance(items, list) and items:
                lines.append(f"- {label}：")
                lines.extend(f"  - {item}" for item in items[:8])
        first_impressions = memories.get("first_impressions", [])
        if isinstance(first_impressions, list) and first_impressions:
            lines.append("- 近三周每日第一印象：")
            for item in first_impressions[:21]:
                if isinstance(item, dict) and item.get("text"):
                    lines.append(
                        f"  - {item.get('date', '')}｜情绪 {item.get('emotion_level', '平稳')}｜"
                        f"值得记住 {item.get('remember_level', '低')}：{item.get('text')}"
                    )
        weekly = memories.get("weekly_summaries", [])
        if isinstance(weekly, list) and weekly:
            lines.append("- 按周重要记忆：")
            for item in weekly[-12:]:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"  - {item.get('start_date', '')}～{item.get('end_date', '')}｜"
                    f"周重要性 {item.get('importance_level', '低')}（{item.get('importance', 0)}）｜"
                    f"{item.get('summary', '')}"
                )
        monthly = memories.get("monthly_summaries", [])
        if isinstance(monthly, list) and monthly:
            lines.append("- 按月重要记忆：")
            for item in monthly[-6:]:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"  - {item.get('month_key', '')}｜月重要性 {item.get('importance_level', '低')}"
                    f"（{item.get('importance', 0)}）｜{item.get('summary', '')}"
                )
        lines.append("")

    daily = profile.get("daily")
    if isinstance(daily, dict) and isinstance(daily.get("days"), list):
        lines.append("## 每日增量蒸馏与 React")
        lines.append("")
        lines.append(
            f"- 统计：覆盖 {daily.get('total_days', 0)} 天，其中 {daily.get('remembered_days', 0)} 天写入长期记忆。"
        )
        for day in daily["days"]:
            if not isinstance(day, dict):
                continue
            remember = "需要记忆" if day.get("remember") else "无需长期记忆"
            profile_note = "有有效轮廓线索" if day.get("has_valid_profile_info") else "无新增有效轮廓"
            lines.append(
                f"- **{day.get('date')}**（{day.get('message_count', 0)} 条消息｜{remember}｜{profile_note}｜"
                f"情绪 {day.get('emotion_level', '平稳')} {day.get('emotion_score', 0)}｜"
                f"值得记住 {day.get('remember_level', '低')}｜周重要性 {day.get('week_importance_level', '低')}｜"
                f"月重要性 {day.get('month_importance_level', '低')}）："
                f"{day.get('memory_reason', '')}"
            )
            if day.get("first_impression"):
                lines.append(f"  - 第一印象：{day['first_impression']}")
            updates = day.get("profile_updates", [])
            if updates:
                rendered_updates = "、".join(
                    f"{item.get('label')}={item.get('value')}"
                    for item in updates[:5]
                    if isinstance(item, dict)
                )
                lines.append(f"  - 轮廓更新：{rendered_updates}")
            reaction = day.get("reaction", {})
            if isinstance(reaction, dict) and reaction.get("text"):
                lines.append(
                    f"  - React（仅使用截至 {reaction.get('memory_cutoff') or day.get('date')} 的信息）："
                    f"{reaction.get('text')}"
                )
        rescan = daily.get("overall_rescan", {})
        if isinstance(rescan, dict) and rescan:
            lines.append(
                f"- 整体复扫：扫描 {rescan.get('days_scanned', 0)} 天，"
                f"更新 {rescan.get('memories_after_rescan', 0)} 个记忆点，"
                f"来源 {rescan.get('source', '未知')}。"
            )
        lines.append("")

    lines.append("## 说话方式")
    lines.append("")
    if speech.get("summary"):
        lines.append(f"- 总览：{speech['summary']}")
    if speech.get("tone_tags"):
        lines.append("- 语气标签：" + "、".join(speech["tone_tags"]))
    catchphrases = speech.get("catchphrases", [])
    if catchphrases:
        rendered = []
        for item in catchphrases:
            if isinstance(item, dict):
                text = item.get("text", "")
                count = item.get("count")
                rendered.append(f"「{text}」" + (f" × {count}" if count else ""))
            else:
                rendered.append(f"「{item}」")
        lines.append("- 口头禅 / 高频短语：" + "、".join(rendered))
    if speech.get("laughing_style"):
        lines.append("- 笑声习惯：" + "、".join(speech["laughing_style"]))
    if speech.get("sentence_patterns"):
        lines.append("- 句式特征：")
        lines.extend(f"  - {item}" for item in speech["sentence_patterns"])
    if speech.get("punctuation_habits"):
        lines.append("- 标点习惯：")
        lines.extend(f"  - {item}" for item in speech["punctuation_habits"])
    if speech.get("vocabulary"):
        lines.append("- 常用词：" + "、".join(speech["vocabulary"]))
    if speech.get("example_quotes"):
        lines.append("- 原话示例：")
        lines.extend(f"  - > {quote}" for quote in speech["example_quotes"][:8])
    lines.append("")

    lines.append("## 表情包与 Emoji 习惯")
    lines.append("")
    emoji = speech.get("emoji_usage", {})
    sticker = speech.get("sticker_habit", {})
    lines.append(f"- Emoji：{emoji.get('summary', '暂无数据')}")
    if emoji.get("favorites"):
        favorite_text = " ".join(
            f"{item.get('text', '')}" + (f"×{item.get('count')}" if item.get("count") else "")
            for item in emoji["favorites"]
        )
        lines.append(f"- 偏爱 Emoji：{favorite_text}")
    lines.append(f"- 表情包：{sticker.get('summary', '暂无数据')}")
    if sticker.get("triggers"):
        lines.append("- 使用情境：" + "；".join(sticker["triggers"]))
    lines.append("")

    lines.append("## 聊天统计")
    lines.append("")
    lines.append(f"- 消息数：{stats.get('total_messages', 0)}（占对话 {_percent(stats.get('share_of_chat', 0))}）")
    lines.append(f"- 平均字数：{stats.get('avg_chars', 0)}；最长消息：{stats.get('max_chars', 0)} 字")
    if stats.get("first_seen") or stats.get("last_seen"):
        lines.append(f"- 时间跨度：{stats.get('first_seen') or '未知'} → {stats.get('last_seen') or '未知'}")
    lines.append(f"- 活跃天数：{stats.get('active_days', 0)}；高峰时段：{'、'.join(stats.get('peak_hours', [])) or '时间信息不足'}")
    lines.append("")

    lines.append("## 角色扮演提示词")
    lines.append("")
    lines.append("```text")
    lines.append(profile.get("system_prompt", ""))
    lines.append("```")
    lines.append("")
    lines.append("---")
    lines.append("说明：本画像由聊天记录自动蒸馏，推断项已附置信度与原文依据；敏感字段仅在本人明确自述时填写。")
    return "\n".join(lines)


def _percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number <= 1:
        number *= 100
    return f"{number:.0f}%"


def _md_cell(value: Any) -> str:
    text = str(value or "").replace("|", "\\|").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def safe_filename(name: str, extension: str) -> str:
    ascii_part = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")
    if not ascii_part:
        ascii_part = "profile"
    return f"recenther-{ascii_part[:40]}.{extension}"


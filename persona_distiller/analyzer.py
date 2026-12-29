from __future__ import annotations

import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Optional

from .config import is_channel_configured
from .daily import build_daily_distillation
from .emotion import build_emotion_profile, merge_emotion_profiles
from .features import (
    ATTRIBUTE_LABELS,
    PSYCHOLOGY_LABELS,
    analyze_speaker,
    apply_confidence_calibration,
    build_persona_contour,
    build_psychology_contour,
    build_psychology_profile,
    build_system_prompt,
    build_time_context,
    detect_emotion,
    finalize_jungian_functions,
    make_memory_point,
    memory_clarity,
    memory_retention,
    rebuild_memory_hierarchy,
    refresh_profile_derived,
)
from .llm import (
    LLMError,
    call_chat,
    extract_json_object,
    resolve_channel_for_request,
)
from .models import ChatMessage, ParseResult


ATTRIBUTE_KEYS = list(ATTRIBUTE_LABELS.keys())
HIGH_SIGNAL_RE = re.compile(
    r"(?:我(?:叫|是|住|在|今年|喜欢|爱|平时|性格|觉得|希望|讨厌|看重|老家|学|读|做|干|当|有|没|爸|妈|哥|姐|弟|妹|老公|老婆|对象|男朋友|女朋友|儿子|女儿)|"
    r"性别|职业|工作|上班|大学|专业|单身|结婚|分手|同性|异性|双性|直男|直女|gay|les|"
    r"表情包|\[动画表情|\[图片|哈哈|笑死|无语|离谱|绝了|卧槽|谢谢|您|请|"
    r"早起|晚睡|熬夜|失眠|咖啡|健身|跑步|游戏|电影|旅行|猫|狗)"
)


def distill_chat(
    parse_result: ParseResult,
    speakers: list[str],
    channel_id: Optional[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    participants = {participant.name for participant in parse_result.participants()}
    selected = _dedupe_speakers(speakers)
    if not selected:
        raise ValueError("请至少选择一个蒸馏对象")
    missing = [speaker for speaker in selected if speaker not in participants]
    if missing:
        raise ValueError("以下对象不在聊天记录中：" + "、".join(missing))

    resolved_id, channel = resolve_channel_for_request(config, channel_id)
    channel_type = str(channel.get("type", "openai_compatible")).lower()
    sample_size = len(parse_result.messages)
    sample_threshold = max(1, int(config.get("app", {}).get("min_sample_messages", 1000)))
    sample_low = sample_size < sample_threshold
    ignored_noise_count = int(getattr(parse_result, "ignored_noise_count", 0) or 0)
    local_profiles = {
        speaker: analyze_speaker(parse_result.messages, speaker) for speaker in selected
    }
    warnings: list[str] = []
    if sample_low:
        warnings.append(
            f"样本量偏低：当前 {sample_size} 条，低于建议的 {sample_threshold} 条；画像置信度已自动下调。"
        )
    if ignored_noise_count:
        warnings.append(f"已忽略 {ignored_noise_count} 条疑似手误或乱码消息。")
    profiles_by_speaker: dict[str, dict[str, Any]] = {}
    ai_success_count = 0

    if channel_type == "heuristic":
        for speaker in selected:
            profile = local_profiles[speaker]
            profile["source"] = "heuristic"
            profile["attribute_order"] = _attribute_order()
            profiles_by_speaker[speaker] = profile
    else:
        max_context_chars = int(
            channel.get("max_context_chars", config.get("llm", {}).get("max_context_chars", 32000))
        )
        system_prompt, user_prompts = _build_ai_prompts(
            parse_result,
            selected,
            local_profiles,
            max_context_chars,
        )
        if len(selected) > 1 and config.get("llm", {}).get("parallel_calls", True):
            ai_results = _call_ai_parallel(
                resolved_id, config, system_prompt, user_prompts
            )
        else:
            ai_results = {}
            for speaker in selected:
                try:
                    response = call_chat(resolved_id, config, system_prompt, user_prompts[speaker])
                    ai_results[speaker] = (response, None)
                except LLMError as exc:
                    ai_results[speaker] = (None, str(exc))

        for speaker in selected:
            local_profile = local_profiles[speaker]
            raw_response, error = ai_results.get(speaker, (None, "AI 渠道没有返回结果"))
            if raw_response:
                try:
                    ai_data = extract_json_object(raw_response)
                    profile = merge_ai_profile(ai_data, local_profile)
                    profile["source"] = "ai"
                    profile["ai_channel"] = resolved_id
                    profile["ai_model"] = channel.get("model", "")
                    profile["confidence"] = _ai_overall_confidence(profile)
                    profile = refresh_profile_derived(profile, parse_result.messages)
                    ai_success_count += 1
                except (LLMError, ValueError, TypeError) as exc:
                    warnings.append(f"{speaker}：AI 结果解析失败（{exc}），已自动回退本地规则")
                    profile = _local_fallback(local_profile, str(exc))
            else:
                warnings.append(f"{speaker}：{error}；已自动回退本地规则")
                profile = _local_fallback(local_profile, error or "AI 请求失败")
            profile["attribute_order"] = _attribute_order()
            profiles_by_speaker[speaker] = profile

    if channel_type != "heuristic" and ai_success_count == 0:
        warnings.insert(0, "所选 AI 渠道未成功返回结果，本次全部使用本地规则画像")

    allow_daily_ai = bool(
        channel.get("daily_react")
        or config.get("llm", {}).get("daily_ai_enabled", False)
    )
    max_daily_ai_days = int(config.get("llm", {}).get("daily_react_max_days", 31))
    for speaker in selected:
        profile = profiles_by_speaker[speaker]
        daily = build_daily_distillation(
            parse_result.messages,
            speaker,
            channel_id=resolved_id,
            config=config,
            allow_ai_react=allow_daily_ai and channel_type != "heuristic",
            max_ai_react_days=max_daily_ai_days,
        )
        updated_dimensions = [
            key
            for key, item in profile.get("attributes", {}).items()
            if isinstance(item, dict)
            and item.get("value") not in (None, "", "未明确提及")
            and float(item.get("confidence") or 0.0) >= 0.55
        ]
        memory_stats = profile.get("memories", {}).get("stats", {}) if isinstance(profile.get("memories"), dict) else {}
        daily["overall_rescan"] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source": profile.get("source", "heuristic"),
            "days_scanned": daily.get("total_days", 0),
            "remembered_days": daily.get("remembered_days", 0),
            "memories_after_rescan": memory_stats.get("total_points", 0),
            "emotional_peaks_after_rescan": memory_stats.get("emotional_peak_count", 0),
            "emotion_triggers_learned": sum(
                len(day.get("emotion_triggers_learned", []))
                for day in daily.get("days", [])
                if isinstance(day, dict)
            ),
            "updated_dimensions": updated_dimensions,
            "note": "先按天增量判断是否值得记忆与是否出现有效轮廓线索，再整体复扫更新最终画像、长期记忆与遗忘衰减。",
        }
        profile["daily"] = daily
        profile["time_context"] = build_time_context(profile)
        profile["contour"] = build_persona_contour(profile)
        raw_confidence = (
            _ai_overall_confidence(profile)
            if profile.get("source") == "ai"
            else float((profile.get("confidence_factors") or {}).get("raw_score") or profile.get("confidence") or 0.32)
        )
        apply_confidence_calibration(
            profile,
            chat_sample_size=sample_size,
            sample_threshold=sample_threshold,
            ignored_noise_count=ignored_noise_count,
            raw_score=raw_confidence,
        )
        profile["system_prompt"] = build_system_prompt(profile)

    profiles = [profiles_by_speaker[speaker] for speaker in selected]
    return {
        "profiles": profiles,
        "meta": {
            "total_messages": len(parse_result.messages),
            "speakers_requested": selected,
            "channel_id": resolved_id,
            "channel_label": channel.get("label", resolved_id),
            "channel_type": channel_type,
            "channel_configured": is_channel_configured(channel),
            "ai_used": ai_success_count > 0,
            "ai_success_count": ai_success_count,
            "sample_size": sample_size,
            "sample_threshold": sample_threshold,
            "sample_low": sample_low,
            "sample_warning": (
                f"聊天样本仅 {sample_size} 条，低于建议的 {sample_threshold} 条，人物轮廓可能存在较大偏差。"
                if sample_low
                else ""
            ),
            "ignored_noise_count": ignored_noise_count,
            "ignored_noise_examples": getattr(parse_result, "ignored_noise_examples", [])[:5],
            "warnings": warnings,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
    }


def _dedupe_speakers(speakers: list[str]) -> list[str]:
    result: list[str] = []
    for speaker in speakers:
        clean = str(speaker).strip()
        if clean and clean not in result:
            result.append(clean)
    return result


def _attribute_order() -> list[dict[str, str]]:
    return [{"key": key, "label": label} for key, label in ATTRIBUTE_LABELS.items()]


def _local_fallback(local_profile: dict[str, Any], reason: str) -> dict[str, Any]:
    profile = dict(local_profile)
    profile["source"] = "heuristic_fallback"
    profile["fallback_reason"] = reason
    profile["attribute_order"] = _attribute_order()
    profile["time_context"] = build_time_context(profile)
    profile["contour"] = build_persona_contour(profile)
    profile["system_prompt"] = build_system_prompt(profile)
    return profile


def _call_ai_parallel(
    channel_id: str,
    config: dict[str, Any],
    system_prompt: str,
    user_prompts: dict[str, str],
) -> dict[str, tuple[Optional[str], Optional[str]]]:
    results: dict[str, tuple[Optional[str], Optional[str]]] = {}
    workers = min(4, max(1, len(user_prompts)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(call_chat, channel_id, config, system_prompt, prompt): speaker
            for speaker, prompt in user_prompts.items()
        }
        for future in as_completed(futures):
            speaker = futures[future]
            try:
                results[speaker] = (future.result(), None)
            except LLMError as exc:
                results[speaker] = (None, str(exc))
            except Exception as exc:  # 保持单个对象失败时其他对象仍可完成
                results[speaker] = (None, f"调用异常：{exc}")
    return results


def _build_ai_prompts(
    parse_result: ParseResult,
    speakers: list[str],
    local_profiles: dict[str, dict[str, Any]],
    max_context_chars: int,
) -> tuple[str, dict[str, str]]:
    system_prompt = _system_prompt_for_distillation()
    facts = {
        speaker: _compact_local_facts(local_profiles[speaker]) for speaker in speakers
    }
    facts_json = {
        speaker: json.dumps(facts[speaker], ensure_ascii=False) for speaker in speakers
    }
    reserved = max((len(item) for item in facts_json.values()), default=0) + len(system_prompt) + 2200
    context_budget = max(3000, max_context_chars - reserved)
    context = build_chat_context(parse_result.messages, speakers, context_budget)
    prompts: dict[str, str] = {}
    for speaker in speakers:
        local_profile = local_profiles[speaker]
        prompts[speaker] = f"""请蒸馏聊天对象：{speaker}

聊天参与者：{json.dumps([item.name for item in parse_result.participants()], ensure_ascii=False)}
当前对象消息数：{local_profile.get('stats', {}).get('total_messages', 0)}
记录中的 ★ 表示目标对象，其他行用于理解对话上下文，不要把其他人的特征算到目标对象头上。

可参考的本地统计（这些数字来自程序计算，可信；但请做出更细腻的语义归纳）：
{facts_json[speaker]}

聊天记录节选（共 {len(parse_result.messages)} 条消息，已按上下文预算抽样）：
{context}
"""
    return system_prompt, prompts


def _compact_local_facts(local_profile: dict[str, Any]) -> dict[str, Any]:
    speech = local_profile.get("speech_style", {})
    speech_keys = (
        "summary",
        "tone_tags",
        "catchphrases",
        "sentence_patterns",
        "punctuation_habits",
        "laughing_style",
        "vocabulary",
        "emoji_usage",
        "sticker_habit",
    )
    memories = local_profile.get("memories", {})
    compact_memories: dict[str, Any] = {}
    if isinstance(memories, dict):
        for key in (
            "summary",
            "facts_about_speaker",
            "facts_about_other",
            "preferences",
            "promises",
            "running_jokes",
            "emotion_stats",
            "stats",
        ):
            if key in memories:
                compact_memories[key] = memories[key]
        compact_memories["shared_events"] = memories.get("shared_events", [])[:8]
        compact_memories["timeline"] = memories.get("timeline", [])[:10]
        compact_memories["emotional_peaks"] = memories.get("emotional_peaks", [])[:5]
        compact_memories["recent_records"] = memories.get("recent_records", [])[:5]
    return {
        "统计": local_profile.get("stats", {}),
        "当前日期": datetime.now().strftime("%Y-%m-%d"),
        "说话方式统计": {key: speech[key] for key in speech_keys if key in speech},
        "情绪模式初筛": local_profile.get("emotion_profile", {}),
        "本地规则初筛": local_profile.get("attributes", {}),
        "共同记忆初筛": compact_memories,
    }


def _system_prompt_for_distillation() -> str:
    attribute_lines = "\n".join(
        f'    "{key}": {{"value": "中文描述；未提及写 未明确提及", "confidence": 0.0, "details": ["该维度的具体观察，最多 5 条"], "evidence": ["原文短句"]}}'
        for key in ATTRIBUTE_KEYS
    )
    psychology_lines = "\n".join(
        f'      "{key}": {{"value": "具体心理表现；证据不足写 线索不足", "confidence": 0.0, "details": ["具体行为表现、触发情境、边界与扮演约束，最多 8 条"], "evidence": ["原文短句"]}}'
        for key in PSYCHOLOGY_LABELS
    )
    return f"""你是严谨、细腻的聊天人物画像分析师。你的任务是从真实聊天记录中蒸馏某个人的稳定特征，供角色扮演使用。

必须遵守：
1. 只依据提供的聊天记录与可核验统计，不要补写职业、学校、公司、住址、年龄等精确事实。
2. 区分“明确自述”和“合理推断”。evidence 必须引用目标对象自己说过的原文短句（每条不超过 45 字，最多 4 条）；没有证据就降低 confidence 或写“未明确提及”。
3. 性别、年龄、性取向等敏感信息：只有在目标对象本人明确自述、或证据非常直接时才填写；禁止根据玩笑、表情包、互动对象、昵称、语气来猜测性取向。未明确时 value 写“未明确提及”，confidence 不高于 0.2，evidence 可为空。
4. 性格、家庭、爱好、生活习惯等应综合多次发言，不要把一次玩笑当作稳定特征。若只是推断，confidence 不超过 0.65，并在 value 中用“可能/倾向”表述。
5. 说话方式必须具体：抓住句长、标点、语气词、笑声、口头禅、常用词、情绪表达、称呼方式。catchphrases 只收录有重复出现或明显特征的说法。
6. 表情包与 Emoji：区分 Unicode Emoji、字符颜文字、微信方括号表情、动画表情/贴纸、图片；分析使用频率、偏好和触发情境。
7. 不要把系统提示、链接、图片占位符误当成人格特征。
8. 必须蒸馏共同记忆：提取双方的共同经历、计划、约定/承诺、反复出现的内部梗、目标对象的偏好习惯，以及对方在聊天中透露的事实。shared_events 要写清标题、摘要、日期（有则写）、参与者与原文依据；不要遗漏具体事件、约定、昵称和玩笑。
9. 记忆必须有时间与情绪：尽量保留每条记忆的 timestamp（YYYY-MM-DD HH:MM:SS）、emotion（只能使用 开心/难过/愤怒/兴奋/平稳）、emotion_score（0-1）和 importance（0-1）。不要给没有依据的内容编造时间。
10. 每个 attributes 维度都要尽量写出 2-5 条 details，具体说明判断依据、行为表现、边界条件和不确定性，避免只给一个笼统标签。
11. 必须单独输出详细的 psychology 心理画像，不能只贴“内向/回避”标签。参考依恋理论、心理防御机制与荣格八维，但明确这是行为线索推断，不是临床诊断：
   - attachment_style 要判断偏安全型/偏焦虑型/偏回避型/恐惧回避型/线索不足，并写出其在亲密表达、被追问感情、冲突时的具体反应。
   - jungian_functions 必须列全 Ni、Ne、Si、Se、Ti、Te、Fi、Fe 八个功能，每个给 0-100 分、confidence、中文摘要与原文依据。必须从八维整体角度比较后打分：有证据的功能应明显高于无证据功能，不要把八项写成同一分数；没有证据就低分且低置信度，不要硬套 MBTI。
   - 必须额外给出 jungian_evaluation：综合八维强弱顺序，写清主导/辅助/低位功能、四项功能栈、最接近的类型倾向（若证据不足就写“倾向未定”）和 2-3 句最终参考评价。该评价必须与八维分数排序一致。
   - emotional_regulation、defense_mechanisms、intimacy_boundary、conflict_style、stress_response、trust_pace、core_needs_fears 都要具体到“什么情境下会怎么做、不会怎么做”。
   - roleplay_rules 必须写 5-10 条可执行的角色一致性规则。尤其注意：如果人物偏回避，面对感情/关系追问时不能突然深情坦白、长篇剖析或直接承诺，而应保留含糊、转移话题、短句或退缩；心理一致性优先于讨好用户。
12. memories 中的 importance 会用于计算日/周/月重要性，请认真区分普通寒暄与真正值得长期记住的事件、约定和情绪峰值。
13. 必须单独输出 emotion_profile（五维情绪模式）。情绪只分为 开心、难过、愤怒、兴奋、平稳 五种，且对话中的情绪值应连续变化，普通刺激每次约升降 0.05-0.30；只有重大事件才允许大幅跳变，分差很小时按平稳处理。从聊天中学习什么原因导致哪种情绪上升或下降（给出 0-1 的 intensity）、表达方式、沉默/不回消息倾向与恢复条件；相似原因也要联想（similar_causes），不能只机械复制字面触发词。情绪模式必须与依恋模式、防御机制、边界和说话方式一致。
14. 输出严格 JSON，不要 Markdown 代码块，不要额外解释。

JSON 结构必须如下（所有 attributes 键都要出现）：
{{
  "display_name": "对方最可能的称呼；不确定就用聊天昵称",
  "overview": "80-160 字的整体人物速写，区分事实与推断",
  "attributes": {{
{attribute_lines}
  }},
  "psychology": {{
    "summary": "100-200 字心理总览：依恋模式、认知方式、防御机制、亲密边界与压力反应；区分观察与推断",
    "dimensions": {{
{psychology_lines}
    }},
    "jungian_functions": [
      {{"key": "Ni", "score": 0, "confidence": 0.0, "summary": "内倾直觉表现与依据", "evidence": ["原文短句"]}},
      {{"key": "Ne", "score": 0, "confidence": 0.0, "summary": "外倾直觉表现与依据", "evidence": []}},
      {{"key": "Si", "score": 0, "confidence": 0.0, "summary": "内倾感觉表现与依据", "evidence": []}},
      {{"key": "Se", "score": 0, "confidence": 0.0, "summary": "外倾感觉表现与依据", "evidence": []}},
      {{"key": "Ti", "score": 0, "confidence": 0.0, "summary": "内倾思维表现与依据", "evidence": []}},
      {{"key": "Te", "score": 0, "confidence": 0.0, "summary": "外倾思维表现与依据", "evidence": []}},
      {{"key": "Fi", "score": 0, "confidence": 0.0, "summary": "内倾情感表现与依据", "evidence": []}},
      {{"key": "Fe", "score": 0, "confidence": 0.0, "summary": "外倾情感表现与依据", "evidence": []}}
    ],
    "jungian_evaluation": {{
      "value": "整体八维倾向与最接近类型（证据不足写 倾向未定）",
      "summary": "综合八维高低顺序给出的最终参考评价，说明主导/辅助功能与局限性",
      "type_tendency": "最接近的类型倾向或 倾向未定",
      "stack": ["按强弱排序的前四个功能，如 Ni", ""]
    }},
    "roleplay_rules": ["具体行为规则：触发情境 + 可以怎么做 + 绝对不能怎么做"]
  }},
  "emotion_profile": {{
    "summary": "情绪模式总览：什么最容易触发开心/难过/愤怒/兴奋，以及如何回到平稳",
    "dimensions": {{
      "joy": {{"label": "开心", "summary": "开心时的表现与触发原因", "expression": "具体表达方式", "triggers": ["触发原因"], "similar_causes": ["相似联想"], "intensity": 0.0, "silence_probability": 0.0, "recovery": "如何恢复", "response_style": "回复风格"}},
      "sadness": {{"label": "难过", "summary": "难过/不安时的表现与触发原因", "expression": "具体表达方式", "triggers": ["触发原因"], "similar_causes": ["相似联想"], "intensity": 0.0, "silence_probability": 0.0, "recovery": "如何恢复", "response_style": "回复风格"}},
      "anger": {{"label": "愤怒", "summary": "愤怒/被冒犯时的表现与触发原因", "expression": "具体表达方式", "triggers": ["触发原因"], "similar_causes": ["相似联想"], "intensity": 0.0, "silence_probability": 0.0, "recovery": "如何恢复", "response_style": "回复风格"}},
      "excitement": {{"label": "兴奋", "summary": "兴奋/期待时的表现与触发原因", "expression": "具体表达方式", "triggers": ["触发原因"], "similar_causes": ["相似联想"], "intensity": 0.0, "silence_probability": 0.0, "recovery": "如何恢复", "response_style": "回复风格"}},
      "calm": {{"label": "平稳", "summary": "没有明显波动时的默认状态", "expression": "", "triggers": [], "similar_causes": [], "intensity": 0.0, "silence_probability": 0.0, "recovery": "", "response_style": "正常回复"}}
    }},
    "triggers": [
      {{"emotion": "开心/难过/愤怒/兴奋", "cause": "直接触发原因", "similar_causes": ["相似但字面不同、也可能触发的联想原因"], "keywords": ["可能出现的词"], "intensity": 0.0, "response_style": "短句/冷处理/不回消息/长消息等", "silence_probability": 0.0, "recovery": "恢复条件", "evidence": ["原文短句"]}}
    ],
    "rules": ["可执行的情绪一致性规则，例如连续变化、分差小按平稳、强情绪允许不回消息、不要立刻讨好"]
  }},
  "speech_style": {{
    "summary": "说话方式总览",
    "tone_tags": ["3-6 个语气标签"],
    "catchphrases": ["重复出现的口头禅或高频短语"],
    "sentence_patterns": ["句长、结构、分行、中英混用等"],
    "punctuation_habits": ["省略号、感叹号、句末无标点等"],
    "laughing_style": ["笑声书写习惯"],
    "vocabulary": ["有辨识度的常用词"],
    "example_quotes": ["最能体现说话方式的原文，最多 8 条"]
  }},
  "sticker_style": {{
    "summary": "emoji 与表情包使用总览",
    "emoji_usage": ["使用 Emoji/字符表情的习惯与场景"],
    "favorite_emojis": ["偏爱的 Emoji 或字符表情"],
    "sticker_habit": ["动画表情/贴纸的使用频率与偏好"],
    "sticker_triggers": ["通常在什么情境下发表情包"]
  }},
  "memories": {{
    "summary": "共同记忆摘要，说明记得哪些事件、约定、偏好与内部梗",
    "shared_events": [
      {{
        "title": "事件短标题",
        "summary": "事件经过、双方约定或互动内容",
        "date": "YYYY-MM-DD 或空字符串",
        "timestamp": "YYYY-MM-DD HH:MM:SS 或空字符串",
        "emotion": "开心/难过/愤怒/兴奋/平稳",
        "emotion_score": 0.0,
        "importance": 0.0,
        "participants": ["参与者"],
        "evidence": ["原文短句，最多 4 条"]
      }}
    ],
    "timeline": [
      {{
        "title": "重要记忆点短标题",
        "summary": "事件、约定、偏好或人物事实",
        "timestamp": "YYYY-MM-DD HH:MM:SS 或空字符串",
        "emotion": "情绪标签",
        "emotion_score": 0.0,
        "importance": 0.0,
        "participants": ["参与者"],
        "evidence": ["原文短句"]
      }}
    ],
    "emotional_peaks": ["情绪最强烈、最值得记住的记忆点，按强度排序"],
    "recent_records": ["最近聊天记录点，注明时间与说话人"],
    "facts_about_speaker": ["目标对象的关键事实或近况"],
    "facts_about_other": ["对方在聊天中透露的事实"],
    "preferences": ["目标对象的偏好、讨厌、习惯或看重的事"],
    "promises": ["双方说过要做的约定、承诺或计划"],
    "running_jokes": ["反复出现的内部梗、调侃、昵称或玩笑"]
  }}
}}
"""


def build_chat_context(
    messages: list[ChatMessage],
    target_speakers: list[str],
    max_chars: int,
) -> str:
    if not messages:
        return ""
    target_set = set(target_speakers)
    lines: list[str] = []
    for message in messages:
        content = re.sub(r"\s+", " ", message.content).strip()
        if len(content) > 800:
            content = content[:799] + "…"
        marker = "★ " if message.speaker in target_set else "  "
        time_part = f"{message.timestamp} " if message.timestamp else ""
        lines.append(f"[{message.index}] {marker}{time_part}{message.speaker}: {content}")

    total_chars = sum(len(line) + 1 for line in lines)
    if total_chars <= max_chars:
        return "\n".join(lines)

    budget = max(4000, int(max_chars))
    selected: set[int] = set()
    used = 0

    def add(index: int, force: bool = False) -> bool:
        nonlocal used
        if index in selected or index < 0 or index >= len(lines):
            return False
        cost = len(lines[index]) + 1
        if not force and used + cost > budget:
            return False
        selected.add(index)
        used += cost
        return True

    # 保留开头与结尾，确保时间跨度。
    for index in range(min(12, len(lines))):
        add(index)
    for index in range(max(0, len(lines) - 24), len(lines)):
        add(index)

    scored: list[tuple[int, int]] = []
    bucket_count = 48
    bucket_size = max(1, len(messages) // bucket_count)
    for index, message in enumerate(messages):
        score = 0
        if message.speaker in target_set:
            score += 50
        if HIGH_SIGNAL_RE.search(message.content):
            score += 30
        if 4 <= len(message.content) <= 160:
            score += 8
        if message.message_type in {"sticker", "emoji", "image", "mixed"}:
            score += 6
        # 时间跨度覆盖：每个时间桶里优先取高分消息。
        if bucket_size > 1 and index % bucket_size == 0:
            score += 20
        if message.timestamp and index % max(1, len(messages) // 20 or 1) == 0:
            score += 8
        scored.append((score, index))

    scored.sort(key=lambda item: (-item[0], item[1]))
    for _, index in scored:
        if used + len(lines[index]) + 1 > budget * 0.86:
            continue
        add(index)
        # 为高价值消息补一条相邻上下文。
        if index - 1 not in selected and used < budget * 0.92:
            add(index - 1)
        if index + 1 < len(lines) and used < budget * 0.94:
            add(index + 1)
        if used >= budget * 0.92:
            break

    ordered = sorted(selected)
    omitted = len(lines) - len(ordered)
    header = (
        f"（为保证速度，以下为 {len(messages)} 条消息中的 {len(ordered)} 条抽样，"
        f"省略 {omitted} 条；已覆盖开头、结尾、各时段与高信息量消息）\n"
    )
    return header + "\n".join(lines[index] for index in ordered)


def merge_ai_profile(ai_data: dict[str, Any], local_profile: dict[str, Any]) -> dict[str, Any]:
    local_attrs = local_profile.get("attributes", {})
    local_speech = local_profile.get("speech_style", {})
    ai_attributes = ai_data.get("attributes")
    if not isinstance(ai_attributes, dict):
        ai_attributes = {}

    merged_attributes: dict[str, dict[str, Any]] = {}
    for key in ATTRIBUTE_KEYS:
        local_item = local_attrs.get(key, {})
        ai_item = ai_attributes.get(key)
        normalized = _normalize_attribute(ai_item, key, local_item)
        merged_attributes[key] = normalized

    display_name = _clean_string(ai_data.get("display_name")) or local_profile.get(
        "display_name", local_profile.get("speaker", "")
    )
    if display_name:
        merged_attributes["name"] = {
            "value": merged_attributes["name"].get("value") or display_name,
            "confidence": max(merged_attributes["name"].get("confidence", 0.0), 0.7),
            "evidence": merged_attributes["name"].get("evidence", []),
            "details": merged_attributes["name"].get("details", []),
        }

    speech = _merge_speech_style(ai_data, local_speech)
    memories = _merge_memories(ai_data.get("memories"), local_profile.get("memories"))
    local_psychology = local_profile.get("psychology")
    if not isinstance(local_psychology, dict):
        local_psychology = build_psychology_profile(
            [],
            local_profile.get("speaker", ""),
            local_attrs,
            local_speech,
            emotion_profile=local_profile.get("emotion_profile"),
        )
    psychology = _merge_psychology(ai_data.get("psychology"), local_psychology)
    local_emotion = local_profile.get("emotion_profile")
    if not isinstance(local_emotion, dict):
        local_emotion = build_emotion_profile([], local_profile.get("speaker", ""))
    emotion_profile = merge_emotion_profiles(local_emotion, ai_data.get("emotion_profile"))
    profile = dict(local_profile)
    profile.update(
        {
            "display_name": display_name or local_profile.get("speaker", ""),
            "overview": _clean_string(ai_data.get("overview"))
            or local_profile.get("overview", ""),
            "attributes": merged_attributes,
            "speech_style": speech,
            "memories": memories,
            "psychology": psychology,
            "emotion_profile": emotion_profile,
        }
    )
    profile["time_context"] = build_time_context(profile)
    profile["contour"] = build_persona_contour(profile)
    profile["psychology_contour"] = build_psychology_contour(profile)
    profile["system_prompt"] = build_system_prompt(profile)
    return profile


def _merge_psychology(ai_raw: Any, local_raw: dict[str, Any]) -> dict[str, Any]:
    import copy

    local = copy.deepcopy(local_raw) if isinstance(local_raw, dict) else {}
    ai = ai_raw if isinstance(ai_raw, dict) else {}
    dimensions = local.get("dimensions") if isinstance(local.get("dimensions"), dict) else {}
    ai_dimensions = ai.get("dimensions") if isinstance(ai.get("dimensions"), dict) else {}
    merged_dimensions: dict[str, dict[str, Any]] = {}
    for key in PSYCHOLOGY_LABELS:
        local_item = dimensions.get(key) if isinstance(dimensions.get(key), dict) else {}
        ai_item = ai_dimensions.get(key)
        if ai_item is None and key in ai:
            ai_item = ai.get(key)
        normalized = _normalize_psychology_item(ai_item, key, local_item)
        if key == "jungian_functions" and isinstance(local_item.get("functions"), list):
            normalized["functions"] = local_item["functions"]
        merged_dimensions[key] = normalized

    local_jungian_item = (
        dimensions.get("jungian_functions")
        if isinstance(dimensions.get("jungian_functions"), dict)
        else {}
    )
    local_functions = (
        local_jungian_item.get("functions")
        if isinstance(local_jungian_item.get("functions"), list)
        else local.get("jungian_functions")
    )
    merged_functions = _merge_jungian_functions(ai.get("jungian_functions"), local_functions)
    explicit_mbti = _clean_string(
        ai.get("explicit_mbti") or local_jungian_item.get("explicit_mbti") or local.get("explicit_mbti")
    )
    merged_functions, jungian_evaluation = finalize_jungian_functions(
        merged_functions,
        explicit_mbti=explicit_mbti,
        source="ai_merged",
        preferred_evaluation=ai.get("jungian_evaluation")
        if isinstance(ai.get("jungian_evaluation"), dict)
        else local.get("jungian_evaluation"),
    )
    if merged_functions:
        merged_dimensions["jungian_functions"]["functions"] = merged_functions
        merged_dimensions["jungian_functions"]["evaluation"] = jungian_evaluation
        merged_dimensions["jungian_functions"]["value"] = jungian_evaluation["value"]
        merged_dimensions["jungian_functions"]["confidence"] = jungian_evaluation["confidence"]

    rules = _merge_string_lists(ai.get("roleplay_rules"), local.get("roleplay_rules"), 10)
    if not rules:
        rules = ["心理一致性优先于讨好用户；面对不确定的情绪话题保持克制，不要突然变成另一种人格。"]

    result = dict(local)
    result.update(
        {
            "summary": _clean_string(ai.get("summary"))[:420] or _clean_string(local.get("summary"))[:420],
            "dimensions": merged_dimensions,
            "jungian_functions": merged_functions,
            "jungian_evaluation": jungian_evaluation,
            "roleplay_rules": rules,
            "disclaimer": _clean_string(local.get("disclaimer"))
            or "以上心理判断仅基于聊天文本的行为线索，用于保持角色一致性，不是临床心理学诊断。",
            "source": "ai_merged",
        }
    )
    return result


def _normalize_psychology_item(
    ai_item: Any,
    key: str,
    local_item: dict[str, Any],
) -> dict[str, Any]:
    local_value = _clean_string(local_item.get("value"))
    local_conf = _clamp_confidence(local_item.get("confidence", 0.0))
    local_evidence = _string_list(local_item.get("evidence"), 5)
    local_details = _string_list(local_item.get("details"), 8)

    if isinstance(ai_item, str):
        raw_value = ai_item
        raw_conf = 0.6
        raw_evidence: list[str] = []
        raw_details: list[str] = []
    elif isinstance(ai_item, list):
        raw_value = "、".join(_string_list(ai_item, 8))
        raw_conf = 0.58
        raw_evidence = []
        raw_details = []
    elif isinstance(ai_item, dict):
        value = ai_item.get("value")
        if isinstance(value, list):
            raw_value = "、".join(_string_list(value, 8))
        else:
            raw_value = _clean_string(value)
        raw_conf = _clamp_confidence(ai_item.get("confidence", 0.0))
        raw_evidence = _string_list(ai_item.get("evidence"), 5)
        raw_details = _string_list(ai_item.get("details"), 8)
    else:
        raw_value = ""
        raw_conf = 0.0
        raw_evidence = []
        raw_details = []

    if raw_value.lower() in {"unknown", "null", "none", "n/a", "未知", "不确定"}:
        raw_value = ""
    if raw_value and len(raw_value) > 360:
        raw_value = raw_value[:359].rstrip() + "…"
    raw_evidence = [item[:90] for item in raw_evidence]
    raw_details = [item[:180] for item in raw_details]
    merged_details = list(dict.fromkeys([*raw_details, *local_details]))[:8]
    result: dict[str, Any] = {
        "value": raw_value or local_value or "线索不足",
        "confidence": max(raw_conf if raw_value else 0.0, local_conf if not raw_value else 0.0),
        "evidence": raw_evidence or local_evidence,
        "details": merged_details or local_details,
    }
    if isinstance(local_item, dict):
        for extra_key in ("scores", "functions", "explicit_mbti", "evaluation"):
            if extra_key in local_item:
                result[extra_key] = local_item[extra_key]
    return result


def _merge_jungian_functions(ai_raw: Any, local_raw: Any) -> list[dict[str, Any]]:
    local_functions: dict[str, dict[str, Any]] = {}
    if isinstance(local_raw, list):
        for item in local_raw:
            if isinstance(item, dict) and item.get("key"):
                local_functions[str(item["key"])] = dict(item)
    ai_functions: dict[str, dict[str, Any]] = {}
    if isinstance(ai_raw, list):
        for item in ai_raw:
            if isinstance(item, dict) and item.get("key"):
                ai_functions[str(item["key"])] = item
    elif isinstance(ai_raw, dict):
        for key, value in ai_raw.items():
            if isinstance(value, dict):
                ai_functions[str(key)] = {"key": str(key), **value}
            else:
                try:
                    ai_functions[str(key)] = {"key": str(key), "score": float(value)}
                except (TypeError, ValueError):
                    continue
    order = ["Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"]
    ai_scores: list[float] = []
    local_scores: list[float] = []
    for key in order:
        ai_score_raw = ai_functions.get(key, {}).get("score")
        local_score_raw = local_functions.get(key, {}).get("score")
        for raw, bucket in ((ai_score_raw, ai_scores), (local_score_raw, local_scores)):
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= value <= 1:
                value *= 100
            bucket.append(value)
    ai_is_flat = (
        len(ai_scores) >= 6
        and max(ai_scores) - min(ai_scores) <= 3
        and len(local_scores) >= 6
        and max(local_scores) - min(local_scores) >= 8
    )
    result: list[dict[str, Any]] = []
    for key in order:
        local_item = local_functions.get(key, {})
        ai_item = ai_functions.get(key, {})
        label = _clean_string(local_item.get("label")) or {
            "Ni": "内倾直觉",
            "Ne": "外倾直觉",
            "Si": "内倾感觉",
            "Se": "外倾感觉",
            "Ti": "内倾思维",
            "Te": "外倾思维",
            "Fi": "内倾情感",
            "Fe": "外倾情感",
        }[key]
        score_raw = ai_item.get("score", local_item.get("score", 48))
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = float(local_item.get("score") or 48)
        if score <= 1.0:
            score *= 100
        if ai_is_flat and key in ai_functions:
            try:
                local_score = float(local_functions.get(key, {}).get("score", score))
                if 0 <= local_score <= 1:
                    local_score *= 100
                score = score * 0.45 + local_score * 0.55
            except (TypeError, ValueError):
                pass
        confidence = _clamp_confidence(
            ai_item.get("confidence", local_item.get("confidence", 0.0))
        )
        summary = _clean_string(ai_item.get("summary"))
        if not summary:
            summary = _clean_string(local_item.get("summary")) or "当前行为证据不足"
        evidence = _string_list(ai_item.get("evidence"), 3) or _string_list(local_item.get("evidence"), 3)
        result.append(
            {
                "key": key,
                "label": label,
                "score": int(max(10, min(100, round(score)))),
                "confidence": confidence,
                "summary": summary[:220],
                "evidence": evidence,
                "editable": True,
            }
        )
    return result


def _merge_memories(ai_raw: Any, local_raw: Any) -> dict[str, Any]:
    local = local_raw if isinstance(local_raw, dict) else {}
    if isinstance(ai_raw, list):
        ai: dict[str, Any] = {"facts_about_speaker": ai_raw}
    elif isinstance(ai_raw, dict):
        ai = ai_raw
    else:
        ai = {}

    events = _normalize_memory_events(ai.get("shared_events"))
    for local_event in _normalize_memory_events(local.get("shared_events")):
        match = next(
            (event for event in events if event["title"] == local_event["title"]),
            None,
        )
        if match:
            for key in (
                "summary",
                "date",
                "timestamp",
                "emotion",
                "emotion_score",
                "importance",
                "participants",
                "evidence",
            ):
                if not match.get(key) and local_event.get(key):
                    match[key] = local_event[key]
        else:
            events.append(local_event)

    result: dict[str, Any] = {
        "summary": _clean_string(ai.get("summary"))[:300]
        or _clean_string(local.get("summary"))[:300],
        "shared_events": events[:12],
    }
    for key, limit in (
        ("facts_about_speaker", 10),
        ("facts_about_other", 8),
        ("preferences", 8),
        ("promises", 6),
        ("running_jokes", 6),
    ):
        result[key] = _merge_memory_list(ai.get(key), local.get(key), limit)

    local_stats = local.get("stats") if isinstance(local.get("stats"), dict) else {}
    reference_time = None
    if local_stats.get("reference_at"):
        from .parsers import parse_timestamp

        reference_time = parse_timestamp(local_stats.get("reference_at"))

    timeline = [
        dict(item)
        for item in local.get("timeline", [])
        if isinstance(item, dict) and item.get("id")
    ]
    timeline_ids = {str(item.get("id")) for item in timeline}
    timeline_keys = {
        (str(item.get("title") or ""), str(item.get("summary") or "")[:50])
        for item in timeline
    }

    for event in result["shared_events"]:
        key = (event.get("title", ""), event.get("summary", "")[:50])
        if key in timeline_keys:
            continue
        point = _memory_point_from_ai_event(event, reference_time)
        if point and point["id"] not in timeline_ids:
            timeline.append(point)
            timeline_ids.add(point["id"])
            timeline_keys.add(key)

    local_list_values = {
        key: set(local.get(key, []) if isinstance(local.get(key), list) else [])
        for key in ("facts_about_speaker", "facts_about_other", "preferences", "promises", "running_jokes")
    }
    for key, kind in (
        ("facts_about_speaker", "fact"),
        ("facts_about_other", "fact"),
        ("preferences", "preference"),
        ("promises", "promise"),
        ("running_jokes", "joke"),
    ):
        for item in result[key]:
            if item in local_list_values.get(key, set()):
                continue
            point = _memory_point_from_ai_text(item, kind, reference_time)
            if point and point["id"] not in timeline_ids:
                timeline.append(point)
                timeline_ids.add(point["id"])

    timeline.sort(
        key=lambda item: (
            str(item.get("timestamp") or ""),
            float(item.get("emotion_score") or 0.0),
            float(item.get("importance") or 0.0),
        ),
        reverse=True,
    )

    emotional_peaks = _merge_emotional_peaks(
        local.get("emotional_peaks"), ai.get("emotional_peaks"), timeline, reference_time
    )
    recent_records = _merge_recent_records(local.get("recent_records"), ai.get("recent_records"))
    result["timeline"] = timeline[:80]
    result["emotional_peaks"] = emotional_peaks[:8]
    result["recent_records"] = recent_records[:12]
    for key in (
        "hierarchy",
        "daily_summaries",
        "weekly_summaries",
        "monthly_summaries",
        "first_impressions",
    ):
        if key in local:
            result[key] = local[key]
    result["stats"] = _recomputed_memory_stats(result, local_stats)
    result["emotion_stats"] = _recomputed_emotion_stats(result)
    return result


def _memory_point_from_ai_event(event: dict[str, Any], reference_time: Any) -> Optional[dict[str, Any]]:
    timestamp = _clean_string(event.get("timestamp") or event.get("date") or "")[:40]
    summary = _clean_string(event.get("summary"))
    emotion_label = _clean_string(event.get("emotion")) or detect_emotion(summary)[0]
    emotion_score = _clamp_confidence(event.get("emotion_score"))
    if emotion_score <= 0:
        emotion_score = detect_emotion(summary)[1]
    importance = _clamp_confidence(event.get("importance")) or 0.72
    point = make_memory_point(
        kind="event",
        title=_clean_string(event.get("title") or "共同经历"),
        summary=summary,
        timestamp=timestamp,
        reference_time=reference_time,
        participants=_string_list(event.get("participants"), 8),
        evidence=_string_list(event.get("evidence"), 4),
        importance=importance,
        emotion=(emotion_label, emotion_score),
    )
    return point


def _memory_point_from_ai_text(
    text: str,
    kind: str,
    reference_time: Any,
) -> Optional[dict[str, Any]]:
    clean = _clean_string(text)
    if not clean:
        return None
    label, score = detect_emotion(clean)
    return make_memory_point(
        kind=kind,
        title=clean[:38],
        summary=clean,
        timestamp="",
        reference_time=reference_time,
        participants=[],
        evidence=[clean[:90]],
        importance=0.58,
        emotion=(label, score),
    )


def _merge_emotional_peaks(
    local_raw: Any,
    ai_raw: Any,
    timeline: list[dict[str, Any]],
    reference_time: Any,
) -> list[dict[str, Any]]:
    peaks = [dict(item) for item in local_raw or [] if isinstance(item, dict)]
    for item in ai_raw or []:
        if isinstance(item, dict):
            timestamp = _clean_string(item.get("timestamp") or item.get("date") or "")[:40]
            summary = _clean_string(item.get("summary") or item.get("content") or item.get("text"))
            title = _clean_string(item.get("title")) or summary[:38]
            if not title and not summary:
                continue
            label = _clean_string(item.get("emotion")) or detect_emotion(summary or title)[0]
            score = _clamp_confidence(item.get("emotion_score"))
            if score <= 0:
                score = detect_emotion(summary or title)[1]
            peak = make_memory_point(
                kind="emotional",
                title=title or "情绪记忆",
                summary=summary or title,
                timestamp=timestamp,
                reference_time=reference_time,
                participants=_string_list(item.get("participants"), 8),
                evidence=_string_list(item.get("evidence"), 4),
                importance=_clamp_confidence(item.get("importance")) or 0.68,
                emotion=(label, score),
            )
        elif isinstance(item, str) and item.strip():
            clean = item.strip()
            label, score = detect_emotion(clean)
            peak = make_memory_point(
                kind="emotional",
                title=clean[:38],
                summary=clean,
                timestamp="",
                reference_time=reference_time,
                participants=[],
                evidence=[clean[:90]],
                importance=0.68,
                emotion=(label, score),
            )
        else:
            continue
        if float(peak.get("emotion_score") or 0.0) >= 0.46:
            peaks.append(peak)

    for point in timeline:
        if point.get("is_emotional_peak") and not any(
            existing.get("id") == point.get("id") for existing in peaks
        ):
            peaks.append(dict(point))

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for peak in sorted(
        peaks,
        key=lambda item: (
            -float(item.get("emotion_score") or 0.0),
            str(item.get("timestamp") or ""),
        ),
    ):
        identity = str(peak.get("id") or (peak.get("title"), peak.get("summary", "")[:40]))
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(peak)
        if len(deduped) >= 8:
            break
    return deduped


def _merge_recent_records(local_raw: Any, ai_raw: Any) -> list[dict[str, Any]]:
    if isinstance(local_raw, list) and local_raw:
        return [dict(item) for item in local_raw if isinstance(item, dict)][:12]
    if not isinstance(ai_raw, list):
        return []
    records: list[dict[str, Any]] = []
    for item in ai_raw:
        if isinstance(item, str) and item.strip():
            content = item.strip()
            label, score = detect_emotion(content)
            records.append(
                {
                    "speaker": "",
                    "content": _clip_memory(content, 220),
                    "timestamp": "",
                    "date": "",
                    "emotion": label,
                    "emotion_score": score,
                    "is_emotional": score >= 0.46,
                }
            )
        elif isinstance(item, dict):
            content = _clean_string(item.get("content") or item.get("text") or item.get("summary"))
            if not content:
                continue
            label = _clean_string(item.get("emotion")) or detect_emotion(content)[0]
            score = _clamp_confidence(item.get("emotion_score")) or detect_emotion(content)[1]
            records.append(
                {
                    "speaker": _clean_string(item.get("speaker")),
                    "content": _clip_memory(content, 220),
                    "timestamp": _clean_string(item.get("timestamp") or item.get("date"))[:40],
                    "date": _clean_string(item.get("date"))[:20],
                    "emotion": label,
                    "emotion_score": score,
                    "is_emotional": score >= 0.46,
                }
            )
        if len(records) >= 12:
            break
    return records


def _recomputed_memory_stats(result: dict[str, Any], local_stats: dict[str, Any]) -> dict[str, Any]:
    timeline = result.get("timeline", [])
    peaks = result.get("emotional_peaks", [])
    recent = result.get("recent_records", [])
    retentions = [float(item.get("retention") or 0.0) for item in timeline if isinstance(item, dict)]
    return {
        "total_points": len(timeline),
        "emotional_peak_count": len(peaks),
        "recent_record_count": len(recent),
        "recent_memory_count": sum(1 for item in timeline if item.get("is_recent")),
        "first_impression_count": local_stats.get("first_impression_count", 0),
        "weekly_summary_count": local_stats.get("weekly_summary_count", 0),
        "monthly_summary_count": local_stats.get("monthly_summary_count", 0),
        "earliest_at": local_stats.get("earliest_at"),
        "latest_at": local_stats.get("latest_at"),
        "reference_at": local_stats.get("reference_at"),
        "today": datetime.now().strftime("%Y-%m-%d"),
        "average_retention": round(statistics.mean(retentions), 2) if retentions else 0.0,
        "hottest_day": local_stats.get("hottest_day"),
        "hottest_day_level": local_stats.get("hottest_day_level"),
    }


def _recomputed_emotion_stats(result: dict[str, Any]) -> dict[str, Any]:
    peaks = result.get("emotional_peaks", [])
    recent = result.get("recent_records", [])
    counts: dict[str, int] = {}
    for item in peaks:
        label = str(item.get("emotion") or "平稳")
        if label not in {"平静", "平稳"}:
            counts[label] = counts.get(label, 0) + 1
    scores = [float(item.get("emotion_score") or 0.0) for item in peaks]
    recent_scores = [float(item.get("emotion_score") or 0.0) for item in recent]
    return {
        "counts": counts,
        "peak_count": len(peaks),
        "average_score": round(statistics.mean(scores), 2) if scores else 0.0,
        "max_score": round(max(scores), 2) if scores else 0.0,
        "recent_emotional_count": sum(1 for item in recent if item.get("is_emotional")),
        "recent_average_score": round(statistics.mean(recent_scores), 2) if recent_scores else 0.0,
    }


def _normalize_memory_events(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    events: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            text = _clean_string(item)
            if not text:
                continue
            event = {
                "title": _clip_memory(text, 34),
                "summary": _clip_memory(text, 220),
                "date": "",
                "timestamp": "",
                "emotion": "",
                "emotion_score": 0.0,
                "importance": 0.0,
                "participants": [],
                "evidence": [],
            }
        elif isinstance(item, dict):
            title = _clean_string(item.get("title") or item.get("name"))
            summary = _clean_string(
                item.get("summary")
                or item.get("description")
                or item.get("content")
                or item.get("text")
            )
            if not title and not summary:
                continue
            if not title:
                title = _clip_memory(summary, 34)
            if not summary:
                summary = _clip_memory(title, 220)
            event = {
                "title": _clip_memory(title, 80),
                "summary": _clip_memory(summary, 260),
                "date": _clean_string(item.get("date") or item.get("time"))[:40],
                "timestamp": _clean_string(item.get("timestamp") or item.get("datetime"))[:40],
                "emotion": _clean_string(item.get("emotion"))[:20],
                "emotion_score": _clamp_confidence(item.get("emotion_score")),
                "importance": _clamp_confidence(item.get("importance")),
                "participants": _string_list(
                    item.get("participants") or item.get("people"), 8
                ),
                "evidence": [
                    _clip_memory(evidence, 90)
                    for evidence in _string_list(item.get("evidence"), 4)
                ],
            }
        else:
            continue
        key = (event["title"], event["summary"][:60])
        if any((existing["title"], existing["summary"][:60]) == key for existing in events):
            continue
        events.append(event)
        if len(events) >= 12:
            break
    return events


def _merge_memory_list(primary: Any, fallback: Any, limit: int) -> list[str]:
    result: list[str] = []
    for source in (primary, fallback):
        if isinstance(source, str):
            source = [source]
        if not isinstance(source, list):
            continue
        for item in source:
            if isinstance(item, dict):
                text = _clean_string(
                    item.get("text") or item.get("value") or item.get("summary")
                )
            else:
                text = _clean_string(item)
            if not text:
                continue
            clipped = _clip_memory(text, 180)
            if clipped not in result:
                result.append(clipped)
            if len(result) >= limit:
                return result
    return result


def _clip_memory(value: str, limit: int) -> str:
    text = _clean_string(value)
    if len(text) > limit:
        return text[: max(1, limit - 1)].rstrip() + "…"
    return text


def _normalize_attribute(
    ai_item: Any,
    key: str,
    local_item: dict[str, Any],
) -> dict[str, Any]:
    local_value = _clean_string(local_item.get("value"))
    local_conf = _clamp_confidence(local_item.get("confidence", 0.0))
    local_evidence = _string_list(local_item.get("evidence"), 4)
    local_details = _string_list(local_item.get("details"), 5)

    if isinstance(ai_item, str):
        raw_value = ai_item
        raw_conf = 0.65
        raw_evidence: list[str] = []
        raw_details: list[str] = []
    elif isinstance(ai_item, list):
        raw_value = "、".join(_string_list(ai_item, 8))
        raw_conf = 0.62
        raw_evidence = []
        raw_details = []
    elif isinstance(ai_item, dict):
        value = ai_item.get("value")
        if isinstance(value, list):
            raw_value = "、".join(_string_list(value, 8))
        else:
            raw_value = _clean_string(value)
        raw_conf = _clamp_confidence(ai_item.get("confidence", 0.0))
        raw_evidence = _string_list(ai_item.get("evidence"), 4)
        raw_details = _string_list(ai_item.get("details"), 5)
    else:
        raw_value = ""
        raw_conf = 0.0
        raw_evidence = []
        raw_details = []

    if not raw_value or raw_value.lower() in {"unknown", "null", "none", "n/a", "未知", "不确定"}:
        raw_value = ""
    if raw_value and len(raw_value) > 220:
        raw_value = raw_value[:219].rstrip() + "…"
    raw_evidence = [item[:90] for item in raw_evidence]
    raw_details = [item[:140] for item in raw_details]
    merged_details = list(dict.fromkeys([*raw_details, *local_details]))[:6]

    # 敏感字段必须带证据，避免无依据补写。
    sensitive = {"gender", "age", "sexual_orientation"}
    if key in sensitive and raw_value and raw_value != "未明确提及" and not raw_evidence:
        if local_value and local_value != "未明确提及" and local_evidence:
            return {
                "value": local_value,
                "confidence": max(local_conf, 0.65),
                "evidence": local_evidence[:3],
                "details": local_details[:6],
            }
        return {"value": "未明确提及", "confidence": 0.1, "evidence": [], "details": []}

    if raw_value and raw_value != "未明确提及":
        if not raw_evidence and local_evidence:
            raw_evidence = local_evidence[:2]
        return {
            "value": raw_value,
            "confidence": raw_conf,
            "evidence": raw_evidence,
            "details": merged_details,
        }

    if local_value and local_value != "未明确提及":
        return {
            "value": local_value,
            "confidence": max(local_conf, min(raw_conf, 0.35)),
            "evidence": local_evidence,
            "details": merged_details,
        }
    return {
        "value": "未明确提及",
        "confidence": min(raw_conf, 0.2),
        "evidence": raw_evidence,
        "details": merged_details,
    }


def _merge_speech_style(
    ai_data: dict[str, Any], local_speech: dict[str, Any]
) -> dict[str, Any]:
    ai_speech = ai_data.get("speech_style")
    if not isinstance(ai_speech, dict):
        ai_speech = {}
    ai_sticker = ai_data.get("sticker_style")
    if not isinstance(ai_sticker, dict):
        ai_sticker = {}

    local_catch = local_speech.get("catchphrases", [])
    local_catch_counts = {
        item.get("text"): item.get("count", 0)
        for item in local_catch
        if isinstance(item, dict) and item.get("text")
    }
    ai_catch_raw = ai_speech.get("catchphrases", [])
    if isinstance(ai_catch_raw, str):
        ai_catch_raw = [ai_catch_raw]
    catchphrases: list[dict[str, Any]] = []
    seen_catch: set[str] = set()
    if isinstance(ai_catch_raw, list):
        for item in ai_catch_raw:
            if isinstance(item, dict):
                text = _clean_string(item.get("text"))
                count = item.get("count")
            else:
                text = _clean_string(item)
                count = local_catch_counts.get(text)
            if not text or text in seen_catch:
                continue
            seen_catch.add(text)
            catchphrases.append({"text": text[:40], "count": count})
    for item in local_catch:
        if not isinstance(item, dict):
            continue
        text = _clean_string(item.get("text"))
        if text and text not in seen_catch:
            seen_catch.add(text)
            catchphrases.append({"text": text, "count": item.get("count")})
    catchphrases = catchphrases[:8]

    local_emoji = local_speech.get("emoji_usage", {}) if isinstance(local_speech.get("emoji_usage"), dict) else {}
    local_sticker = local_speech.get("sticker_habit", {}) if isinstance(local_speech.get("sticker_habit"), dict) else {}
    local_emoji_counts = {
        item.get("text"): item.get("count", 0)
        for item in local_emoji.get("favorites", [])
        if isinstance(item, dict)
    }
    ai_favorite_emojis = _string_list(ai_sticker.get("favorite_emojis"), 12)
    favorite_emojis: list[dict[str, Any]] = []
    seen_emoji: set[str] = set()
    for emoji in ai_favorite_emojis:
        if emoji in seen_emoji:
            continue
        seen_emoji.add(emoji)
        favorite_emojis.append({"text": emoji, "count": local_emoji_counts.get(emoji)})
    for item in local_emoji.get("favorites", []):
        if isinstance(item, dict) and item.get("text") not in seen_emoji:
            seen_emoji.add(item["text"])
            favorite_emojis.append(item)
    favorite_emojis = favorite_emojis[:8]

    emoji_notes = _string_list(ai_sticker.get("emoji_usage"), 4)
    emoji_summary = local_emoji.get("summary", "未检测到明显 Emoji 使用习惯")
    if emoji_notes:
        emoji_summary = emoji_notes[0][:120]

    sticker_notes = _string_list(ai_sticker.get("sticker_habit"), 4)
    sticker_summary = local_sticker.get("summary", "未检测到明显表情包使用习惯")
    if sticker_notes:
        sticker_summary = sticker_notes[0][:140]
    ai_triggers = _string_list(ai_sticker.get("sticker_triggers"), 4)
    triggers = ai_triggers or _string_list(local_sticker.get("triggers"), 4)

    example_quotes = _string_list(ai_speech.get("example_quotes"), 8)
    if not example_quotes:
        example_quotes = _string_list(local_speech.get("example_quotes"), 8)
    else:
        for quote in _string_list(local_speech.get("example_quotes"), 8):
            if len(example_quotes) >= 8:
                break
            if quote not in example_quotes:
                example_quotes.append(quote)

    return {
        "summary": _clean_string(ai_speech.get("summary")) or local_speech.get("summary", ""),
        "tone_tags": _merge_string_lists(ai_speech.get("tone_tags"), local_speech.get("tone_tags"), 6),
        "catchphrases": catchphrases,
        "sentence_patterns": _merge_string_lists(
            ai_speech.get("sentence_patterns"), local_speech.get("sentence_patterns"), 5
        ),
        "punctuation_habits": _merge_string_lists(
            ai_speech.get("punctuation_habits"), local_speech.get("punctuation_habits"), 5
        ),
        "laughing_style": _merge_string_lists(
            ai_speech.get("laughing_style"), local_speech.get("laughing_style"), 4
        ),
        "vocabulary": _merge_string_lists(
            ai_speech.get("vocabulary"), local_speech.get("vocabulary"), 8
        ),
        "example_quotes": example_quotes[:8],
        "emoji_usage": {
            "rate": local_emoji.get("rate", 0.0),
            "favorites": favorite_emojis,
            "summary": emoji_summary,
        },
        "sticker_habit": {
            "rate": local_sticker.get("rate", 0.0),
            "count": local_sticker.get("count", 0),
            "favorites": local_sticker.get("favorites", []),
            "triggers": triggers,
            "summary": sticker_summary,
        },
    }


def _merge_string_lists(primary: Any, fallback: Any, limit: int) -> list[str]:
    result: list[str] = []
    for item in _string_list(primary, limit) + _string_list(fallback, limit):
        clean = item[:120]
        if clean and clean not in result:
            result.append(clean)
        if len(result) >= limit:
            break
    return result


def _string_list(value: Any, limit: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    result: list[str] = []
    for item in items:
        if isinstance(item, dict):
            clean = _clean_string(item.get("text") or item.get("value"))
        else:
            clean = _clean_string(item)
        if clean and clean not in result:
            result.append(clean)
        if len(result) >= limit:
            break
    return result


def _clean_string(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _clamp_confidence(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number > 1.0 and number <= 100.0:
        number /= 100.0
    return round(max(0.0, min(1.0, number)), 2)


def _ai_overall_confidence(profile: dict[str, Any]) -> float:
    attributes = profile.get("attributes", {})
    supported = sum(
        1
        for item in attributes.values()
        if isinstance(item, dict) and item.get("confidence", 0) >= 0.55
    )
    score = 0.68 + min(0.2, supported * 0.018)
    if profile.get("stats", {}).get("active_days", 0) > 0:
        score += 0.05
    return round(max(0.55, min(0.96, score)), 2)


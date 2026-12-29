from __future__ import annotations

import copy
import hashlib
import math
import re
from datetime import datetime, timedelta
from typing import Any, Optional

from .models import ChatMessage
from .parsers import parse_timestamp


EMOTION_PROMPT_HEADER = "【情绪模式（开心 / 难过 / 愤怒 / 兴奋 / 平稳）】"
STATE_EMOTIONS: tuple[str, ...] = ("开心", "难过", "愤怒", "兴奋", "平稳")
ACTIVE_EMOTIONS: tuple[str, ...] = ("开心", "难过", "愤怒", "兴奋")
CALM_EMOTION = "平稳"
DIMENSION_KEY_ALIASES = {
    "joy": "joy",
    "sadness": "sadness",
    "fear": "sadness",
    "anger": "anger",
    "irritation": "anger",
    "excitement": "excitement",
    "calm": "calm",
}

EMOTION_DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    ("joy", "开心", "被在意、收到善意或遇到轻松好事时的正向满足"),
    ("sadness", "难过", "失落、委屈、不安或被拒绝时的低能量反应"),
    ("anger", "愤怒", "边界被冒犯、被忽视、被否定或信任受损时的对抗反应"),
    ("excitement", "兴奋", "强烈期待、惊喜、共同计划或高唤醒正向刺激"),
    ("calm", "平稳", "没有明显波动，或几种情绪差距不大时的默认状态"),
)

EMOTION_TO_STATE = {
    "平稳": "平稳",
    "平静": "平稳",
    "中性": "平稳",
    "开心": "开心",
    "高兴": "开心",
    "感动": "开心",
    "兴奋": "兴奋",
    "激动": "兴奋",
    "期待": "兴奋",
    "愤怒": "愤怒",
    "生气": "愤怒",
    "烦躁": "愤怒",
    "不耐烦": "愤怒",
    "烦": "愤怒",
    "难过": "难过",
    "低落": "难过",
    "悲伤": "难过",
    "委屈": "难过",
    "害怕": "难过",
    "紧张": "难过",
    "恐惧": "难过",
    "焦虑": "难过",
}

EMOTION_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    ("愤怒", 0.58, re.compile(r"生气|气死|烦死|火大|受不了|讨厌|滚开|服了|无语|离谱|崩溃|别逼我|烦不烦|别催|催什么|有完没完|懒得理|不想听|别烦|行了行了|知道了知道了")),
    ("兴奋", 0.64, re.compile(r"卧槽|我靠|天哪|竟然|居然|绝了|太棒了|太好了|好耶|牛啊|救命|啊啊|终于|成功了|升职|录取|考上|中奖|期待|要见面|一起出去玩")),
    ("开心", 0.46, re.compile(r"哈哈|开心|高兴|笑死|好笑|喜欢|爱了|不错|棒|逗死|嘿嘿|暖心|感动|谢谢你|有你真好")),
    ("难过", 0.52, re.compile(r"难受|难过|想哭|委屈|emo|焦虑|累死|失眠|睡不着|心情不好|没意思|算了|低落|害怕|紧张|担心|慌|压力大|不安|怕你")),
)

TRIGGER_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "emotion": "愤怒",
        "cause": "被忽视/得不到回应",
        "keywords": ("不回", "没回", "已读不回", "不理我", "敷衍", "冷淡", "晾着", "无视", "随便你", "呵呵"),
        "similar_causes": ("感觉被冷处理", "消息太久没有回应", "认真表达却没被接住", "像过去被忽略的经历"),
        "response_style": "短句反问或冷处理，情绪强时暂时不回消息",
        "silence_probability": 0.45,
        "recovery": "对方明确解释、持续回应且不再敷衍时逐步缓和",
    },
    {
        "emotion": "愤怒",
        "cause": "被催促/反复追问",
        "keywords": ("快点", "催", "怎么还不", "有完没完", "烦不烦", "别问了", "问几遍", "非要", "现在就要"),
        "similar_causes": ("个人节奏被打乱", "感到被控制", "连续被追问隐私", "像以前被逼着表态"),
        "response_style": "语气变冲、回复变短，可能直接不回或说“别催”",
        "silence_probability": 0.36,
        "recovery": "对方停止追问、给出空间并降低催促感后缓和",
    },
    {
        "emotion": "愤怒",
        "cause": "感受被否定/被轻慢",
        "keywords": ("你想多了", "至于吗", "小题大做", "矫情", "无聊", "闭嘴", "别矫情", "有什么好", "嘲笑"),
        "similar_causes": ("认真表达却被当成笑话", "情绪被说成无理取闹", "需求被轻描淡写", "像过去不被理解"),
        "response_style": "语气变硬、反问或直接结束话题，严重时不回复",
        "silence_probability": 0.42,
        "recovery": "对方承认忽略了感受并认真回应时缓和",
    },
    {
        "emotion": "愤怒",
        "cause": "边界被侵犯/被逼问",
        "keywords": ("查岗", "别管", "凭什么管", "隐私", "翻手机", "必须告诉我", "不说就是", "控制"),
        "similar_causes": ("个人空间被压缩", "被要求交出隐私", "关系里的控制感", "像以前喘不过气的经历"),
        "response_style": "明确拒绝或冷处理，不想解释，可能直接不回",
        "silence_probability": 0.52,
        "recovery": "对方停止逼问、尊重边界并留下空间后缓和",
    },
    {
        "emotion": "愤怒",
        "cause": "信任受损/约定落空",
        "keywords": ("骗我", "撒谎", "失约", "放鸽子", "答应过", "没做到", "隐瞒", "又迟到", "不守信用"),
        "similar_causes": ("承诺没有兑现", "重要约定被爽约", "被隐瞒事实", "像以前失望的经历"),
        "response_style": "质问、冷淡或暂时断联，不会立刻说没事",
        "silence_probability": 0.5,
        "recovery": "对方坦诚解释、承担并给出可验证的补救后缓慢缓和",
    },
    {
        "emotion": "难过",
        "cause": "被冷落/失落",
        "keywords": ("算了", "不用了", "随便吧", "没人", "一个人", "不重要", "不需要我", "别理我", "失望"),
        "similar_causes": ("期待落空", "感觉自己不被需要", "重要的话没有回应", "关系变远的不安"),
        "response_style": "回复变短、回避展开，可能沉默一阵子",
        "silence_probability": 0.3,
        "recovery": "对方主动靠近但不逼迫，稳定陪伴并确认在意后缓和",
    },
    {
        "emotion": "难过",
        "cause": "关系不确定/被拒绝",
        "keywords": ("分手", "不合适", "算了吧", "不喜欢我", "别联系", "拒绝", "结束吧", "只是朋友"),
        "similar_causes": ("害怕被抛下", "不确定自己是否被选择", "亲密关系突然降温", "像过去被留下的经历"),
        "response_style": "短句或沉默，先缩回自己的空间，不主动示弱",
        "silence_probability": 0.42,
        "recovery": "对方给出清楚但不逼迫的回应，持续证明关系安全后缓和",
    },
    {
        "emotion": "难过",
        "cause": "亲密追问/关系施压",
        "keywords": ("喜欢我吗", "爱我吗", "我们算什么", "什么关系", "在一起", "表白", "想我吗", "给个答复", "到底怎么想"),
        "similar_causes": ("被要求立刻表态", "亲密感突然升高", "害怕承诺后失去退路", "像以前被逼着做选择"),
        "response_style": "含糊、转移话题、短句退缩或暂时不回，不会突然热烈坦白",
        "silence_probability": 0.48,
        "recovery": "对方不逼问、允许慢慢来并保持稳定边界后缓和",
    },
    {
        "emotion": "愤怒",
        "cause": "被打扰/节奏被打乱",
        "keywords": ("快点", "催什么", "有完没完", "烦不烦", "别问了", "问几遍", "非要", "现在就要", "一直发", "刷屏", "别老找我"),
        "similar_causes": ("休息时间被打断", "正忙着却被反复找", "感到被索取注意力", "像以前被不停催促"),
        "response_style": "回复很短或隔一会儿才回，明显不想展开",
        "silence_probability": 0.32,
        "recovery": "对方降低频率、给足时间并直接说正事后缓和",
    },
    {
        "emotion": "开心",
        "cause": "被在意/被安抚",
        "keywords": ("想你", "喜欢你", "爱你", "抱抱", "辛苦了", "别难过", "陪你", "在呢", "哄你", "在乎你"),
        "similar_causes": ("被主动关心", "情绪被接住", "重要的人愿意靠近", "收到明确的善意"),
        "response_style": "语气变轻快，愿意多说一点，也可能发表情包",
        "silence_probability": 0.0,
        "recovery": "自然保持好心情，除非出现新的负面刺激",
    },
    {
        "emotion": "开心",
        "cause": "轻松好事/被逗乐",
        "keywords": ("开心", "特别开心", "太开心", "好开心", "高兴", "笑死", "哈哈", "好耶", "棒"),
        "similar_causes": ("遇到轻松的好事", "被对方逗笑", "气氛变轻松", "得到肯定或回应"),
        "response_style": "语气轻快，愿意接梗、多聊几句或主动分享",
        "silence_probability": 0.0,
        "recovery": "自然保持，除非出现新的负面刺激",
    },
    {
        "emotion": "难过",
        "cause": "情绪低落/受挫",
        "keywords": ("难过", "特别难过", "好难过", "想哭", "难受", "委屈", "低落", "心情不好", "压力大", "焦虑", "担心", "失落"),
        "similar_causes": ("期待落空", "感觉自己不被理解", "压力积累到临界点", "像过去受挫的经历"),
        "response_style": "回复变短、语气收敛，可能沉默一阵，也可能在信任时说出真实原因",
        "silence_probability": 0.3,
        "recovery": "对方稳定靠近、先接住情绪而不是讲道理后逐步缓和",
    },
    {
        "emotion": "兴奋",
        "cause": "好消息/共同期待",
        "keywords": ("太好了", "成功了", "升职", "通过了", "一起去", "周末去", "见面", "礼物", "好消息", "太棒了", "期待"),
        "similar_causes": ("计划终于确定", "被邀请参与重要的事", "努力得到回报", "共同期待的事情近了"),
        "response_style": "更主动、回复更快，愿意接梗和表达期待",
        "silence_probability": 0.0,
        "recovery": "自然保持好心情，除非出现新的负面刺激",
    },
)

APOLOGY_RE = re.compile(r"对不起|我错了|抱歉|不是故意|别生气|别难过|哄你|抱抱|我在|在呢|陪你|理解你|辛苦了")
AFFECTION_RE = re.compile(r"想你|喜欢你|爱你|在乎你|想见你|抱抱")
DISMISSIVE_RE = re.compile(r"你想多了|至于吗|小题大做|矫情|随便你|别烦|懒得|呵呵|哦")
SPECIAL_EVENT_RE = re.compile(
    r"分手|绝交|离婚|出轨|背叛|骗我|撒谎|拉黑|删了|再也不联系|去死|恶心|恨你|"
    r"家暴|报警|住院|去世|车祸|中奖|升职|加薪|录取|考上|求婚|结婚|一等奖|终于成功"
)

NEGATIVE_EMOTIONS = {"愤怒", "难过"}
POSITIVE_EMOTIONS = {"开心", "兴奋"}

CALM_THRESHOLD = 0.20
CALM_SWITCH_GAP = 0.06
REGULAR_MAX_STEP = 0.24
ESCALATION_STEP_BONUS = 0.03
ESCALATION_STEP_CAP = 0.34
SPECIAL_MAX_STEP = 0.55
IDLE_DECAY_PER_TURN = 0.045
TIME_DECAY_MINUTES = 240.0


def detect_emotion(text: str) -> tuple[str, float]:
    """用可解释规则估计一条消息或记忆的情绪强度（0~1）。"""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return "平稳", 0.0

    best_label = "平稳"
    best_weight = 0.0
    for label, weight, pattern in EMOTION_RULES:
        if pattern.search(clean) and weight > best_weight:
            best_label = label
            best_weight = weight

    punctuation_bonus = 0.0
    punctuation_bonus += min(0.16, 0.07 * len(re.findall(r"[!！]", clean)))
    punctuation_bonus += min(0.1, 0.05 * len(re.findall(r"[?？]{2,}", clean)))
    punctuation_bonus += min(0.1, 0.04 * len(re.findall(r"(?:哈|h|H){3,}|2333+", clean)))
    if re.search(r"\[(?:动画表情|表情|捂脸|旺柴|困|裂开|流泪|dog|doge)[^\]]*\]", clean):
        punctuation_bonus += 0.05
    punctuation_bonus = min(0.25, punctuation_bonus)

    score = 0.04 + best_weight + punctuation_bonus if best_weight else 0.04 + punctuation_bonus
    return best_label, round(max(0.0, min(1.0, score)), 2)


def state_emotion_from_label(label: str) -> str:
    return EMOTION_TO_STATE.get(str(label or "").strip(), "平稳")


def blank_emotion_profile() -> dict[str, Any]:
    dimensions: dict[str, dict[str, Any]] = {}
    for key, label, description in EMOTION_DIMENSIONS:
        dimensions[key] = {
            "key": key,
            "label": label,
            "description": description,
            "summary": description,
            "expression": "",
            "triggers": [],
            "similar_causes": [],
            "intensity": 0.0,
            "silence_probability": _default_silence_probability(label),
            "recovery": "",
        }
    return {
        "enabled": True,
        "summary": "情绪模式已启用：以开心、难过、愤怒、兴奋、平稳五个连续维度变化，而不是永远秒回、永远讨好。",
        "baseline": "平稳",
        "dimensions": dimensions,
        "triggers": [],
        "events": [],
        "rules": [
            "情绪值在对话中连续变化：普通刺激每次上升或下降约 0.05–0.30，通常不会从平稳瞬间跳到极端；只有重大事件才允许一次跳变。",
            "几种情绪分值接近或整体波动很小时，按“平稳”处理，不要强行给每句话贴情绪标签。",
            "愤怒或难过强度较高时可以短句、冷处理、延迟回应，甚至暂时不回消息；开心和兴奋通常更愿意展开。",
            "相似原因也可能触发同一种情绪，不要求字面完全相同；但不要无端升级或辱骂。",
            "只有对方持续安抚、解释或给出空间后才逐步缓和；不要突然做心理咨询式分析。",
        ],
        "confidence": 0.0,
        "source": "heuristic",
    }


def _default_silence_probability(emotion: str) -> float:
    return {
        "愤怒": 0.38,
        "难过": 0.28,
        "开心": 0.0,
        "兴奋": 0.0,
        "平稳": 0.0,
    }.get(emotion, 0.0)


def _catalog_match(text: str) -> Optional[dict[str, Any]]:
    clean = str(text or "").strip()
    if not clean:
        return None
    best: Optional[dict[str, Any]] = None
    best_score = 0
    for entry in TRIGGER_CATALOG:
        score = 0
        for keyword in entry["keywords"]:
            if keyword and keyword in clean:
                score += max(2, len(keyword))
        if score > best_score:
            best = entry
            best_score = score
    return best


def _find_trigger_for_event(
    messages: list[ChatMessage],
    index: int,
    speaker: str,
    own_text: str,
) -> Optional[dict[str, Any]]:
    message = messages[index]
    message_dt = parse_timestamp(message.timestamp) if message.timestamp else None
    for back in range(index - 1, max(-1, index - 6), -1):
        previous = messages[back]
        if previous.speaker == speaker:
            continue
        if message_dt and previous.timestamp:
            previous_dt = parse_timestamp(previous.timestamp)
            if previous_dt and message_dt - previous_dt > timedelta(minutes=45):
                continue
        matched = _catalog_match(previous.content)
        if matched:
            return {**matched, "trigger_text": previous.content[:90]}

    own_match = _catalog_match(own_text)
    if own_match:
        return {**own_match, "trigger_text": own_text[:90]}
    return None


def _fallback_trigger_for_emotion(emotion: str, own_text: str) -> dict[str, Any]:
    defaults = {
        "愤怒": {
            "cause": "边界被冒犯或感到不被尊重",
            "similar_causes": ("被轻视", "被逼问", "感觉被控制", "像过去被忽略的经历"),
            "response_style": "短句反问、冷处理，强时暂时不回消息",
            "silence_probability": 0.42,
            "recovery": "对方停止施压并认真回应后缓和",
        },
        "难过": {
            "cause": "失落或委屈未被接住",
            "similar_causes": ("期待落空", "感觉自己不重要", "对方变冷淡", "关系不确定带来的不安", "像过去被留下的经历"),
            "response_style": "回复变短、回避展开，可能沉默一阵",
            "silence_probability": 0.3,
            "recovery": "对方稳定靠近并确认在意后缓和",
        },
        "开心": {
            "cause": "被在意或遇到好事",
            "similar_causes": ("被主动关心", "计划确定", "收到善意", "共同期待"),
            "response_style": "更主动、语气轻快，愿意接梗",
            "silence_probability": 0.0,
            "recovery": "自然保持，除非出现新的负面刺激",
        },
        "兴奋": {
            "cause": "好消息、期待或高唤醒事件",
            "similar_causes": ("计划终于确定", "努力得到回报", "即将见面", "收到意外惊喜"),
            "response_style": "更主动、表达更长，愿意连续补充细节",
            "silence_probability": 0.0,
            "recovery": "兴奋自然回落为开心或平稳",
        },
    }
    selected = defaults.get(emotion, defaults["难过"])
    return {
        "emotion": emotion,
        "cause": selected["cause"],
        "similar_causes": list(selected["similar_causes"]),
        "response_style": selected["response_style"],
        "silence_probability": selected["silence_probability"],
        "recovery": selected["recovery"],
        "trigger_text": own_text[:90],
    }


def _trigger_key(trigger: dict[str, Any]) -> tuple[str, str]:
    return (
        state_emotion_from_label(str(trigger.get("emotion") or "平稳")),
        str(trigger.get("cause") or "").strip(),
    )


def _dedupe_texts(items: Any, limit: int) -> list[str]:
    result: list[str] = []
    for item in items if isinstance(items, (list, tuple)) else []:
        clean = re.sub(r"\s+", " ", str(item or "")).strip()
        if clean and clean not in result:
            result.append(clean)
        if len(result) >= limit:
            break
    return result


def extract_emotion_events(
    messages: list[ChatMessage],
    speaker: str,
    *,
    threshold: float = 0.42,
    limit: int = 24,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    own_indices = [index for index, message in enumerate(messages) if message.speaker == speaker]
    for index in own_indices:
        message = messages[index]
        label, score = detect_emotion(message.content)
        if score < threshold or label == "平稳":
            continue
        emotion = state_emotion_from_label(label)
        trigger = _find_trigger_for_event(messages, index, speaker, message.content)
        if trigger is None:
            trigger = _fallback_trigger_for_emotion(emotion, message.content)
        event = {
            "date": (message.timestamp or "")[:10],
            "timestamp": message.timestamp or "",
            "emotion": emotion,
            "raw_emotion": label,
            "intensity": round(score, 2),
            "cause": trigger.get("cause", ""),
            "similar_causes": _dedupe_texts(trigger.get("similar_causes"), 4),
            "response_style": trigger.get("response_style", ""),
            "silence_probability": float(trigger.get("silence_probability") or 0.0),
            "recovery": trigger.get("recovery", ""),
            "expression": re.sub(r"\s+", " ", message.content).strip()[:120],
            "trigger_text": str(trigger.get("trigger_text") or "")[:120],
            "evidence": [re.sub(r"\s+", " ", message.content).strip()[:100]],
        }
        events.append(event)
        if len(events) >= limit:
            break
    return events


def _aggregate_triggers(events: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        key = (state_emotion_from_label(str(event.get("emotion") or "平稳")), str(event.get("cause") or ""))
        current = grouped.get(key)
        if current is None:
            current = {
                "emotion": key[0],
                "cause": key[1],
                "keywords": [],
                "similar_causes": [],
                "response_style": event.get("response_style", ""),
                "silence_probability": float(event.get("silence_probability") or 0.0),
                "recovery": event.get("recovery", ""),
                "intensity": float(event.get("intensity") or 0.0),
                "count": 0,
                "evidence": [],
                "trigger_texts": [],
            }
            grouped[key] = current
        current["count"] += 1
        current["intensity"] = round(
            max(float(current.get("intensity") or 0.0), float(event.get("intensity") or 0.0)), 2
        )
        current["similar_causes"] = _dedupe_texts(
            [*current.get("similar_causes", []), *event.get("similar_causes", [])], 6
        )
        current["evidence"] = _dedupe_texts(
            [*current.get("evidence", []), *event.get("evidence", [])], 4
        )
        current["trigger_texts"] = _dedupe_texts(
            [*current.get("trigger_texts", []), event.get("trigger_text", "")], 3
        )
        for keyword in _keywords_from_cause_and_text(
            str(event.get("cause") or ""),
            " ".join(
                [
                    str(event.get("trigger_text") or ""),
                    str(event.get("expression") or ""),
                ]
            ),
        ):
            if keyword not in current["keywords"]:
                current["keywords"].append(keyword)
        current["keywords"] = current["keywords"][:8]

    result = sorted(
        grouped.values(),
        key=lambda item: (-int(item.get("count") or 0), -float(item.get("intensity") or 0.0)),
    )[:limit]
    for item in result:
        # 合并目录里针对该原因预设的相似联想，保证持续学习但不会越学越窄。
        for catalog in TRIGGER_CATALOG:
            if catalog["cause"] == item["cause"]:
                item["similar_causes"] = _dedupe_texts(
                    [*item.get("similar_causes", []), *catalog["similar_causes"]], 6
                )
                item["keywords"] = _dedupe_texts(
                    [*item.get("keywords", []), *catalog["keywords"]], 8
                )
                break
    return result


def _keywords_from_cause_and_text(cause: str, text: str) -> list[str]:
    keywords: list[str] = []
    for token in re.findall(r"[\u4e00-\u9fff]{2,6}", f"{cause} {text}"):
        if token in {
            "对方",
            "感觉",
            "自己",
            "什么",
            "这个",
            "那个",
            "一下",
            "有点",
            "因为",
            "所以",
            "如果",
            "已经",
            "不是",
            "就是",
            "真的",
            "还是",
        }:
            continue
        if token not in keywords:
            keywords.append(token)
        if len(keywords) >= 8:
            break
    return keywords


def build_emotion_profile(
    messages: list[ChatMessage],
    speaker: str,
    attributes: Optional[dict[str, Any]] = None,
    speech_style: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """从聊天记录学习五维情绪、触发原因、相似联想与表达方式。"""
    del attributes, speech_style
    events = extract_emotion_events(messages, speaker)
    triggers = _aggregate_triggers(events)
    profile = blank_emotion_profile()
    profile["events"] = events[:12]
    profile["triggers"] = triggers
    if not events:
        profile["confidence"] = 0.12
        profile["summary"] = "目前没有足够强烈的情绪样本；情绪模式仍会按普通人的反应参与聊天。"
        return profile

    dimension_events: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        dimension_events.setdefault(event["emotion"], []).append(event)
    for key, label, description in EMOTION_DIMENSIONS:
        if label == "平稳":
            continue
        related = [item for item in triggers if item.get("emotion") == label]
        dim_events = dimension_events.get(label, [])
        if not related and not dim_events:
            continue
        examples = _dedupe_texts([item.get("expression") for item in dim_events], 3)
        causes = _dedupe_texts([item.get("cause") for item in related], 4)
        similar = _dedupe_texts(
            [reason for item in related for reason in item.get("similar_causes", [])], 6
        )
        max_intensity = max((float(item.get("intensity") or 0.0) for item in dim_events), default=0.0)
        silence = max(
            [float(item.get("silence_probability") or 0.0) for item in related]
            + [_default_silence_probability(label)]
        )
        behavior = next((str(item.get("response_style") or "") for item in related if item.get("response_style")), "")
        recovery = next((str(item.get("recovery") or "") for item in related if item.get("recovery")), "")
        profile["dimensions"][key].update(
            {
                "summary": f"{'、'.join(causes) or description}时，会呈现{label}的情绪反应。",
                "expression": "；".join(examples[:2]) or behavior,
                "triggers": causes,
                "similar_causes": similar,
                "intensity": round(max_intensity, 2),
                "silence_probability": round(max(0.0, min(0.85, silence)), 2),
                "recovery": recovery,
                "response_style": behavior,
            }
        )

    top_triggers = triggers[:3]
    summary_bits = [
        f"{item.get('emotion')}多由“{item.get('cause')}”触发" for item in top_triggers if item.get("cause")
    ]
    if summary_bits:
        profile["summary"] = "；".join(summary_bits) + "。情绪上来时可能短句、冷处理或暂时不回消息。"
    profile["confidence"] = round(min(0.88, 0.3 + len(events) * 0.04 + len(triggers) * 0.05), 2)
    return profile


def merge_emotion_profiles(base: Any, incoming: Any) -> dict[str, Any]:
    """合并两份情绪画像；保留更具体的触发原因和相似联想。"""
    result = copy.deepcopy(base) if isinstance(base, dict) else blank_emotion_profile()
    result.setdefault("dimensions", {})
    result.setdefault("triggers", [])
    result.setdefault("events", [])
    result.setdefault("rules", [])
    if not isinstance(incoming, dict):
        return result

    if incoming.get("summary") and (
        not result.get("summary") or len(str(incoming["summary"])) > len(str(result.get("summary")))
    ):
        result["summary"] = str(incoming["summary"])
    if incoming.get("source"):
        result["source"] = str(incoming["source"])

    incoming_dims_raw = incoming.get("dimensions") if isinstance(incoming.get("dimensions"), dict) else {}
    incoming_dims: dict[str, dict[str, Any]] = {}
    for raw_key, source in incoming_dims_raw.items():
        if not isinstance(source, dict):
            continue
        canonical = DIMENSION_KEY_ALIASES.get(str(raw_key))
        if not canonical:
            continue
        if canonical not in incoming_dims:
            incoming_dims[canonical] = dict(source)
            continue
        existing = incoming_dims[canonical]
        existing["summary"] = existing.get("summary") or source.get("summary", "")
        existing["expression"] = existing.get("expression") or source.get("expression", "")
        existing["recovery"] = existing.get("recovery") or source.get("recovery", "")
        existing["response_style"] = existing.get("response_style") or source.get("response_style", "")
        existing["triggers"] = _dedupe_texts([*existing.get("triggers", []), *source.get("triggers", [])], 6)
        existing["similar_causes"] = _dedupe_texts(
            [*existing.get("similar_causes", []), *source.get("similar_causes", [])], 8
        )
    for key, _, _ in EMOTION_DIMENSIONS:
        target = result["dimensions"].setdefault(key, blank_emotion_profile()["dimensions"][key])
        source = incoming_dims.get(key)
        if not isinstance(source, dict):
            continue
        for field in ("summary", "expression", "recovery", "response_style"):
            if source.get(field) and (
                not target.get(field) or len(str(source[field])) > len(str(target.get(field)))
            ):
                target[field] = str(source[field])
        target["triggers"] = _dedupe_texts([*target.get("triggers", []), *source.get("triggers", [])], 6)
        target["similar_causes"] = _dedupe_texts(
            [*target.get("similar_causes", []), *source.get("similar_causes", [])], 8
        )
        target["intensity"] = round(
            max(float(target.get("intensity") or 0.0), float(source.get("intensity") or 0.0)), 2
        )
        target["silence_probability"] = round(
            max(
                float(target.get("silence_probability") or 0.0),
                float(source.get("silence_probability") or 0.0),
            ),
            2,
        )

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for item in [*result.get("triggers", []), *incoming.get("triggers", [])]:
        if not isinstance(item, dict):
            continue
        item = {**item, "emotion": state_emotion_from_label(str(item.get("emotion") or "平稳"))}
        key = _trigger_key(item)
        if not key[1]:
            continue
        current = grouped.get(key)
        if current is None:
            grouped[key] = {
                **item,
                "keywords": _dedupe_texts(item.get("keywords"), 8),
                "similar_causes": _dedupe_texts(item.get("similar_causes"), 6),
                "evidence": _dedupe_texts(item.get("evidence"), 4),
            }
            continue
        current["keywords"] = _dedupe_texts(
            [*current.get("keywords", []), *item.get("keywords", [])], 8
        )
        current["similar_causes"] = _dedupe_texts(
            [*current.get("similar_causes", []), *item.get("similar_causes", [])], 6
        )
        current["evidence"] = _dedupe_texts(
            [*current.get("evidence", []), *item.get("evidence", [])], 4
        )
        current["count"] = int(current.get("count") or 0) + int(item.get("count") or 0)
        current["intensity"] = round(
            max(float(current.get("intensity") or 0.0), float(item.get("intensity") or 0.0)), 2
        )
        if item.get("response_style"):
            current["response_style"] = str(item["response_style"])
        if item.get("recovery"):
            current["recovery"] = str(item["recovery"])
    result["triggers"] = sorted(
        grouped.values(),
        key=lambda item: (-int(item.get("count") or 0), -float(item.get("intensity") or 0.0)),
    )[:14]

    seen_events: set[tuple[str, str, str]] = set()
    merged_events: list[dict[str, Any]] = []
    for event in [*result.get("events", []), *incoming.get("events", [])]:
        if not isinstance(event, dict):
            continue
        event = {**event, "emotion": state_emotion_from_label(str(event.get("emotion") or "平稳"))}
        identity = (
            str(event.get("timestamp") or event.get("date") or ""),
            str(event.get("emotion") or ""),
            str(event.get("expression") or "")[:60],
        )
        if identity in seen_events:
            continue
        seen_events.add(identity)
        merged_events.append(event)
    result["events"] = merged_events[-24:]
    result["rules"] = _dedupe_texts(
        [*result.get("rules", []), *incoming.get("rules", []), *blank_emotion_profile()["rules"]], 8
    )
    result["confidence"] = round(
        max(float(result.get("confidence") or 0.0), float(incoming.get("confidence") or 0.0)), 2
    )
    return result


def blank_emotion_state(*, mode: bool = True) -> dict[str, Any]:
    return {
        "mode": mode,
        "emotion": CALM_EMOTION,
        "intensity": 0.0,
        "scores": {**{emotion: 0.0 for emotion in ACTIVE_EMOTIONS}, CALM_EMOTION: 1.0},
        "stability": 1.0,
        "emotion_delta": 0.0,
        "special_event": False,
        "previous_emotion": CALM_EMOTION,
        "cause": "",
        "similar_causes": [],
        "matched_via": "baseline",
        "triggered_at": "",
        "updated_at": "",
        "duration_minutes": 180,
        "unresolved_turns": 0,
        "ignored_turns": 0,
        "did_reply": True,
        "next_behavior": "正常回复",
        "reply_hint": "按角色平时的语气自然回复；句长随情绪和话题变化，不要被平均值限制。",
        "reply_length_hint": "简单回应可 1 句；重要或投入的话题可以自然展开到 2-5 句。",
        "recovery_condition": "",
        "silence_probability": 0.0,
        "source": "general",
    }


def infer_user_trigger(
    message: str,
    profile: dict[str, Any],
) -> Optional[dict[str, Any]]:
    text = re.sub(r"\s+", " ", str(message or "")).strip()
    if not text:
        return None
    emotion_profile = profile.get("emotion_profile") if isinstance(profile.get("emotion_profile"), dict) else {}
    learned_triggers = [
        item for item in emotion_profile.get("triggers", []) if isinstance(item, dict)
    ]

    best: Optional[dict[str, Any]] = None
    best_score = 0
    matched_via = "direct_keyword"
    for item in learned_triggers:
        keywords = _dedupe_texts(item.get("keywords"), 8)
        direct = sum(len(keyword) for keyword in keywords if keyword and keyword in text)
        cause = str(item.get("cause") or "")
        cause_terms = re.findall(r"[\u4e00-\u9fff]{2,6}", cause)
        similar = _dedupe_texts(item.get("similar_causes"), 8)
        similar_score = 0
        for phrase in similar:
            for term in re.findall(r"[\u4e00-\u9fff]{2,6}", phrase):
                if len(term) >= 2 and term in text:
                    similar_score += max(1, len(term) - 1)
        cause_score = sum(max(1, len(term) - 1) for term in cause_terms if term in text)
        total = direct * 2 + cause_score + similar_score
        if total > best_score and total > 0:
            best_score = total
            best = item
            matched_via = "direct_keyword" if direct or cause_score else "similar_cause"

    if best is not None:
        emotion = state_emotion_from_label(str(best.get("emotion") or "愤怒"))
        intensity = min(0.95, 0.48 + min(0.25, best_score * 0.035) + float(best.get("intensity") or 0.0) * 0.18)
        return {
            "emotion": emotion,
            "intensity": round(intensity, 2),
            "cause": str(best.get("cause") or "被某个相似情境触发"),
            "similar_causes": _dedupe_texts(best.get("similar_causes"), 5),
            "response_style": str(best.get("response_style") or ""),
            "silence_probability": float(best.get("silence_probability") or _default_silence_probability(emotion)),
            "recovery": str(best.get("recovery") or ""),
            "matched_via": matched_via,
            "source": "learned",
        }

    catalog = _catalog_match(text)
    if catalog:
        emotion = state_emotion_from_label(str(catalog["emotion"]))
        match_len = sum(len(keyword) for keyword in catalog["keywords"] if keyword in text)
        intensity = min(0.9, 0.46 + min(0.28, match_len * 0.04))
        return {
            "emotion": emotion,
            "intensity": round(intensity, 2),
            "cause": str(catalog["cause"]),
            "similar_causes": _dedupe_texts(catalog["similar_causes"], 5),
            "response_style": str(catalog["response_style"]),
            "silence_probability": float(catalog["silence_probability"]),
            "recovery": str(catalog["recovery"]),
            "matched_via": "catalog",
            "source": "general",
        }

    if APOLOGY_RE.search(text) or AFFECTION_RE.search(text):
        return {
            "emotion": "开心",
            "intensity": 0.44,
            "cause": "被在意/被安抚",
            "similar_causes": ["被主动关心", "情绪被接住", "对方愿意靠近"],
            "response_style": "语气变轻快，愿意多回应一点",
            "silence_probability": 0.0,
            "recovery": "自然保持，除非出现新的负面刺激",
            "matched_via": "care",
            "source": "general",
        }
    return None


def _stable_ratio(seed: str) -> float:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _clamp_score(value: Any) -> float:
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError):
        number = 0.0
    return max(0.0, min(1.0, number))


def _score_vector(state: dict[str, Any]) -> dict[str, float]:
    raw = state.get("scores")
    scores = {emotion: 0.0 for emotion in ACTIVE_EMOTIONS}
    if isinstance(raw, dict):
        for emotion in ACTIVE_EMOTIONS:
            scores[emotion] = _clamp_score(raw.get(emotion))
        if any(value > 0.0 for value in scores.values()):
            return scores
    legacy = state_emotion_from_label(str(state.get("emotion") or CALM_EMOTION))
    if legacy in ACTIVE_EMOTIONS:
        scores[legacy] = _clamp_score(state.get("intensity"))
    return scores


def _public_score_map(scores: dict[str, float]) -> dict[str, float]:
    active = {emotion: _clamp_score(scores.get(emotion)) for emotion in ACTIVE_EMOTIONS}
    top_score = max(active.values()) if active else 0.0
    return {
        **{emotion: round(active[emotion], 2) for emotion in ACTIVE_EMOTIONS},
        CALM_EMOTION: round(max(0.0, 1.0 - top_score), 2),
    }


def classify_emotion_scores(scores: dict[str, float]) -> tuple[str, float, float]:
    """把五维分值归类为情绪标签；分值接近时按平稳处理。"""
    active = {emotion: _clamp_score(scores.get(emotion)) for emotion in ACTIVE_EMOTIONS}
    ranked = sorted(active.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    stability = round(max(0.0, 1.0 - top_score), 2)
    if top_score < CALM_THRESHOLD or top_score - second_score < CALM_SWITCH_GAP:
        return CALM_EMOTION, 0.0, stability
    return top_label, round(top_score, 2), stability


def _reply_length_hint(emotion: str, intensity: float) -> str:
    if emotion == "兴奋":
        return "可明显长于平时：2-6 句，允许连续补充细节和期待"
    if emotion == "开心":
        return "轻松时可 1-3 句；兴致高或分享经历时可自然展开到 2-5 句"
    if emotion == "难过":
        return "多数偏短或停顿；信任并触及痛点时也可以写 1-4 句较长的真心话"
    if emotion == "愤怒":
        return "通常短促直接；讲边界或积压不满时可以连续写 2-5 句，不必强行简短"
    return "不被平均句长限制：简单回应可 1 句，重要话题、熟悉话题或解释时可自然展开 2-6 句"


def _special_event_trigger(text: str) -> Optional[dict[str, Any]]:
    if not SPECIAL_EVENT_RE.search(text):
        return None
    if re.search(r"中奖|升职|加薪|录取|考上|求婚|结婚|一等奖|终于成功", text):
        return {
            "emotion": "兴奋",
            "intensity": 0.86,
            "cause": "重大好消息或人生节点",
            "similar_causes": ["努力得到回报", "期待已久的事终于确定", "生活出现重大转折"],
            "response_style": "情绪明显升高，愿意连续表达、分享细节或立刻联系重要的人",
            "silence_probability": 0.0,
            "recovery": "兴奋自然回落后转为开心或平稳",
            "matched_via": "special_event",
            "source": "special_event",
        }
    if re.search(r"分手|绝交|离婚|去世|车祸|住院|家暴|报警|再也不联系|删了|拉黑", text):
        return {
            "emotion": "难过",
            "intensity": 0.84,
            "cause": "重大失去、分离或安全事件",
            "similar_causes": ["关系突然断裂", "失去重要的人或安全感", "像过去最难受的经历"],
            "response_style": "明显受冲击，可能长时间沉默、短句或暂时不回消息",
            "silence_probability": 0.55,
            "recovery": "需要时间和稳定支持，不会因为一句安慰就立刻恢复",
            "matched_via": "special_event",
            "source": "special_event",
        }
    return {
        "emotion": "愤怒",
        "intensity": 0.86,
        "cause": "重大背叛、欺骗或信任破裂",
        "similar_causes": ["被最信任的人欺骗", "承诺被彻底打破", "边界遭到严重侵犯"],
        "response_style": "情绪出现明显跳变，可能直接质问、断联或暂时不回消息",
        "silence_probability": 0.6,
        "recovery": "需要坦诚解释、承担后果和可验证的补救，慢慢恢复信任",
        "matched_via": "special_event",
        "source": "special_event",
    }


def advance_emotion_state(
    state: Optional[dict[str, Any]],
    user_message: str,
    profile: dict[str, Any],
    *,
    emotion_mode: bool = True,
    now: Optional[datetime] = None,
    elapsed_minutes: Optional[float] = None,
    force_no_reply: Optional[bool] = None,
) -> dict[str, Any]:
    """按量化情绪向量连续推进状态，并决定是否真实地不回消息。"""
    current = copy.deepcopy(state) if isinstance(state, dict) else blank_emotion_state(mode=emotion_mode)
    current["mode"] = bool(emotion_mode)
    current_time = now or datetime.now()
    previous_updated_dt = parse_timestamp(str(current.get("updated_at") or ""))
    current["updated_at"] = current_time.isoformat(timespec="seconds")
    if not emotion_mode:
        calm = blank_emotion_state(mode=False)
        calm["updated_at"] = current["updated_at"]
        return calm

    text = re.sub(r"\s+", " ", str(user_message or "")).strip()
    previous_emotion = state_emotion_from_label(str(current.get("emotion") or CALM_EMOTION))
    scores = _score_vector(current)
    unresolved_turns = int(current.get("unresolved_turns") or 0)
    ignored_turns = int(current.get("ignored_turns") or 0)

    minutes = elapsed_minutes
    if minutes is None and previous_updated_dt is not None and current_time > previous_updated_dt:
        minutes = (current_time - previous_updated_dt).total_seconds() / 60.0
    if minutes and minutes > 0:
        decay_factor = math.exp(-float(minutes) / TIME_DECAY_MINUTES)
        scores = {emotion: _clamp_score(value * decay_factor) for emotion, value in scores.items()}
    previous_arousal = max(scores.values()) if scores else 0.0

    inferred = infer_user_trigger(text, profile)
    special_event = bool(SPECIAL_EVENT_RE.search(text))
    if special_event and inferred is None:
        inferred = _special_event_trigger(text)
    if inferred is None:
        raw_label, raw_score = detect_emotion(text)
        mapped_emotion = state_emotion_from_label(raw_label)
        if mapped_emotion in ACTIVE_EMOTIONS and raw_score >= 0.58:
            fallback = _fallback_trigger_for_emotion(mapped_emotion, text)
            inferred = {
                **fallback,
                "intensity": raw_score,
                "matched_via": "expression",
                "source": "general",
            }
    special_event = special_event and inferred is not None
    max_step = min(
        ESCALATION_STEP_CAP,
        REGULAR_MAX_STEP + min(3, unresolved_turns) * ESCALATION_STEP_BONUS,
    )
    if special_event:
        max_step = SPECIAL_MAX_STEP

    cause = str(current.get("cause") or "")
    similar_causes = list(current.get("similar_causes") or [])
    response_style = str(current.get("response_style") or "")
    silence_probability = float(current.get("silence_probability") or 0.0)
    recovery_condition = str(current.get("recovery_condition") or "")
    matched_via = "idle"
    source = str(current.get("source") or "general")
    triggered_at = str(current.get("triggered_at") or "")

    if APOLOGY_RE.search(text) and any(scores[emotion] > 0.05 for emotion in NEGATIVE_EMOTIONS):
        reduction = min(max_step, 0.22)
        dominant_negative = max(NEGATIVE_EMOTIONS, key=lambda emotion: scores[emotion])
        for emotion in NEGATIVE_EMOTIONS:
            amount = reduction if emotion == dominant_negative else reduction * 0.55
            scores[emotion] = max(0.0, scores[emotion] - amount)
        matched_via = "recovery"
        cause = "对方安抚后情绪缓和"
        similar_causes = []
        response_style = "语气缓和但仍有余绪"
        silence_probability = _default_silence_probability(dominant_negative)
        recovery_condition = ""
        unresolved_turns = 0
        special_event = False
    elif inferred:
        target = state_emotion_from_label(str(inferred.get("emotion") or CALM_EMOTION))
        if target in ACTIVE_EMOTIONS:
            intensity_hint = _clamp_score(inferred.get("intensity") or 0.5)
            gain = 0.10 + 0.20 * intensity_hint
            gain *= {
                "direct_keyword": 1.0,
                "similar_cause": 0.82,
                "catalog": 0.92,
                "care": 0.78,
                "dismissive": 1.12,
            }.get(str(inferred.get("matched_via") or "direct"), 0.9)
            if DISMISSIVE_RE.search(text):
                gain += 0.05
            if target in NEGATIVE_EMOTIONS and previous_emotion == target:
                gain += min(0.05, unresolved_turns * 0.015)
            if special_event:
                gain = max(gain * 2.15, 0.34 + 0.16 * intensity_hint)
            gain = min(max_step, max(0.04, gain))
            old_target = scores[target]
            scores[target] = _clamp_score(old_target + gain)
            actual_gain = scores[target] - old_target
            for emotion in ACTIVE_EMOTIONS:
                if emotion == target:
                    continue
                relief = 0.08 if target in POSITIVE_EMOTIONS else 0.04
                scores[emotion] = max(0.0, scores[emotion] - min(relief, actual_gain * 0.3))
            matched_via = str(inferred.get("matched_via") or "direct")
            cause = str(inferred.get("cause") or "")
            similar_causes = _dedupe_texts(inferred.get("similar_causes"), 5)
            response_style = str(inferred.get("response_style") or "")
            silence_probability = float(
                inferred.get("silence_probability") or _default_silence_probability(target)
            )
            recovery_condition = str(inferred.get("recovery") or "")
            source = str(inferred.get("source") or "general")
            triggered_at = current_time.isoformat(timespec="seconds")
            if target in NEGATIVE_EMOTIONS:
                unresolved_turns += 1
            else:
                unresolved_turns = 0
        else:
            for emotion in ACTIVE_EMOTIONS:
                rates = 0.06 if emotion == previous_emotion else IDLE_DECAY_PER_TURN * 0.7
                scores[emotion] = max(0.0, scores[emotion] - rates)
    elif DISMISSIVE_RE.search(text) and any(scores[emotion] > 0.05 for emotion in NEGATIVE_EMOTIONS):
        gain = min(max_step, 0.16 + min(0.08, unresolved_turns * 0.02))
        scores["愤怒"] = _clamp_score(scores["愤怒"] + gain)
        matched_via = "escalation"
        cause = "感受被否定/被轻慢"
        similar_causes = ["认真表达却被敷衍", "需求被轻描淡写", "像过去不被理解"]
        response_style = "语气变硬、反问或冷处理，强时暂时不回消息"
        silence_probability = 0.42
        recovery_condition = "对方承认忽略了感受并认真回应时缓和"
        unresolved_turns += 1
        triggered_at = current_time.isoformat(timespec="seconds")
        special_event = False
    else:
        for emotion in ACTIVE_EMOTIONS:
            rates = 0.06 if emotion == previous_emotion else IDLE_DECAY_PER_TURN * 0.65
            scores[emotion] = max(0.0, scores[emotion] - rates)
        matched_via = "idle"

    scores = {emotion: _clamp_score(scores.get(emotion)) for emotion in ACTIVE_EMOTIONS}
    emotion, intensity, stability = classify_emotion_scores(scores)
    current_arousal = max(scores.values()) if scores else 0.0
    emotion_delta = round(current_arousal - previous_arousal, 2)

    if emotion == CALM_EMOTION:
        if matched_via != "recovery":
            cause = ""
            similar_causes = []
            response_style = ""
            recovery_condition = ""
        silence_probability = 0.0
    elif emotion in NEGATIVE_EMOTIONS:
        silence_probability = max(
            silence_probability,
            _default_silence_probability(emotion) if matched_via != "recovery" else 0.0,
        )
    else:
        silence_probability = 0.0

    if emotion in NEGATIVE_EMOTIONS and (
        intensity >= 0.78 or (unresolved_turns >= 3 and intensity >= 0.58)
    ):
        did_reply = False
    elif emotion in NEGATIVE_EMOTIONS and intensity >= 0.46:
        seed = f"{emotion}|{intensity:.2f}|{unresolved_turns}|{text}"
        did_reply = not (_stable_ratio(seed) < silence_probability)
    else:
        did_reply = True
    if force_no_reply is not None:
        did_reply = not force_no_reply

    reply_length_hint = _reply_length_hint(emotion, intensity)
    if did_reply:
        if emotion == "兴奋":
            next_behavior = "主动回应，表达更长、更兴奋"
            reply_hint = "处于兴奋状态，可以比平时更长、更主动，连续分享细节和期待，但不要重复刷屏。"
        elif emotion == "开心":
            next_behavior = "主动回应，语气比平时更轻快"
            reply_hint = "心情不错，可以更主动一点、接梗或表达期待，兴致高时可以多写几句。"
        elif emotion == "愤怒":
            next_behavior = "短句回应，语气直接或带有情绪"
            reply_hint = "保持当前愤怒，不必立刻讨好；通常短促，但解释边界或积压不满时可以连续写 1-5 句。"
        elif emotion == "难过":
            next_behavior = "低能量回应，语气收敛"
            reply_hint = "语气偏低落，少解释、少讨好；如果信任对方并触及痛点，也可以写一段较长的真心话。"
        else:
            next_behavior = "正常回复"
            reply_hint = "按角色平时的语气自然回复；不要被平均句长限制，按话题重要度和当前情绪决定长短。"
        ignored_turns = 0
    else:
        ignored_turns += 1
        if emotion == "愤怒":
            next_behavior = "暂时不回消息，先冷处理"
            reply_hint = "这一轮不要回复；让对方感受到你还在生气。"
        elif emotion == "难过":
            next_behavior = "沉默不回，先自己消化"
            reply_hint = "这一轮不要回复；表现出难过后的退缩和沉默。"
        else:
            next_behavior = "暂时没有回复"
            reply_hint = "这一轮不要回复。"

    duration = 240 if emotion in NEGATIVE_EMOTIONS else (120 if emotion in POSITIVE_EMOTIONS else 180)
    current.update(
        {
            "emotion": emotion,
            "intensity": round(intensity, 2),
            "scores": _public_score_map(scores),
            "stability": round(stability, 2),
            "emotion_delta": emotion_delta,
            "special_event": special_event,
            "previous_emotion": previous_emotion,
            "cause": cause,
            "similar_causes": _dedupe_texts(similar_causes, 5),
            "matched_via": matched_via,
            "triggered_at": triggered_at,
            "duration_minutes": duration,
            "unresolved_turns": unresolved_turns,
            "ignored_turns": ignored_turns,
            "did_reply": did_reply,
            "next_behavior": next_behavior,
            "reply_hint": reply_hint,
            "reply_length_hint": reply_length_hint,
            "recovery_condition": recovery_condition,
            "silence_probability": round(silence_probability, 2),
            "response_style": response_style,
            "source": source,
        }
    )
    return current


def render_emotion_prompt(profile: dict[str, Any], state: Optional[dict[str, Any]] = None) -> list[str]:
    emotion_profile = profile.get("emotion_profile")
    if not isinstance(emotion_profile, dict):
        return []
    lines = [EMOTION_PROMPT_HEADER]
    summary = str(emotion_profile.get("summary") or "").strip()
    if summary:
        lines.append(f"- {summary}")
    dimensions = emotion_profile.get("dimensions") if isinstance(emotion_profile.get("dimensions"), dict) else {}
    for key, label, _ in EMOTION_DIMENSIONS:
        if label == "平稳":
            continue
        item = dimensions.get(key)
        if not isinstance(item, dict) or not item.get("summary"):
            continue
        extra: list[str] = []
        if item.get("expression"):
            extra.append(f"表达：{item['expression']}")
        if item.get("response_style"):
            extra.append(f"反应：{item['response_style']}")
        if item.get("silence_probability"):
            extra.append(f"不回消息倾向：{round(float(item['silence_probability']) * 100)}%")
        lines.append(f"- {label}：{item['summary']}" + (f"（{'；'.join(extra)}）" if extra else ""))

    triggers = [item for item in emotion_profile.get("triggers", []) if isinstance(item, dict)][:5]
    if triggers:
        lines.append("- 学到的情绪触发原因与相似联想：")
        for trigger in triggers:
            similar = "、".join(trigger.get("similar_causes", [])[:3])
            lines.append(
                f"  - {trigger.get('emotion', '情绪')}｜原因：{trigger.get('cause', '未明确')}"
                + (f"｜也可能由：{similar}" if similar else "")
                + (f"｜表现：{trigger.get('response_style')}" if trigger.get("response_style") else "")
            )

    if isinstance(state, dict):
        emotion = str(state.get("emotion") or CALM_EMOTION)
        intensity = float(state.get("intensity") or 0.0)
        lines.append(f"- 当前情绪：{emotion}（强度 {round(intensity * 100)}%）。")
        scores = state.get("scores") if isinstance(state.get("scores"), dict) else {}
        if scores:
            score_text = " / ".join(
                f"{label} {round(_clamp_score(scores.get(label)) * 100)}%"
                for label in STATE_EMOTIONS
            )
            lines.append(f"- 五维情绪值：{score_text}。")
        if state.get("emotion_delta"):
            lines.append(f"- 本轮情绪变化：{round(float(state.get('emotion_delta') or 0.0) * 100):+d}%。")
        if state.get("special_event"):
            lines.append("- 本轮触发重大事件，允许情绪出现比平时更明显的跳变。")
        if state.get("cause"):
            lines.append(f"- 当前触发原因：{state['cause']}。")
        if state.get("similar_causes"):
            lines.append("- 相似联想：" + "、".join(state["similar_causes"][:4]) + "。")
        if state.get("reply_hint"):
            lines.append(f"- 本轮表现要求：{state['reply_hint']}")
        if state.get("reply_length_hint"):
            lines.append(f"- 回复长度参考：{state['reply_length_hint']}。")

    rules = emotion_profile.get("rules") if isinstance(emotion_profile.get("rules"), list) else []
    for rule in rules[:5]:
        lines.append(f"- {rule}")
    lines.append("- 不要永远秒回、永远顺从或永远好脾气；情绪必须和触发原因、人物心理及边界一致，但普通小波动不要夸张表演。")
    return lines


def public_emotion_state(state: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(state, dict):
        return blank_emotion_state()
    public = dict(state)
    public["emotion"] = state_emotion_from_label(str(public.get("emotion") or CALM_EMOTION))
    public["intensity"] = round(_clamp_score(public.get("intensity")), 2)
    scores = public.get("scores") if isinstance(public.get("scores"), dict) else _score_vector(public)
    public["scores"] = _public_score_map({emotion: _clamp_score(scores.get(emotion)) for emotion in ACTIVE_EMOTIONS})
    public["stability"] = round(_clamp_score(public.get("stability", 1.0 - public["intensity"])), 2)
    public["emotion_delta"] = round(float(public.get("emotion_delta") or 0.0), 2)
    public["special_event"] = bool(public.get("special_event", False))
    public["similar_causes"] = _dedupe_texts(public.get("similar_causes"), 5)
    if not public.get("reply_length_hint"):
        public["reply_length_hint"] = _reply_length_hint(public["emotion"], public["intensity"])
    return public

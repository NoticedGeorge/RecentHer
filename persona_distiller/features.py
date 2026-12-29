from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Iterable, Optional

from .emotion import (
    EMOTION_RULES,
    build_emotion_profile,
    detect_emotion,
    merge_emotion_profiles,
    render_emotion_prompt,
)
from .models import ChatMessage
from .parsers import (
    BRACKET_TOKEN_RE,
    MEDIA_PLACEHOLDERS,
    STICKER_PLACEHOLDERS,
    UNICODE_EMOJI_RE,
    parse_timestamp,
)


ATTRIBUTE_LABELS: dict[str, str] = {
    "name": "姓名 / 称呼",
    "gender": "性别",
    "age": "年龄",
    "identity": "身份",
    "occupation": "职业",
    "location": "所在地",
    "education": "教育背景",
    "family": "家庭情况",
    "relationship": "情感状态",
    "sexual_orientation": "性取向",
    "personality": "性格",
    "hobbies": "兴趣爱好",
    "lifestyle": "生活习惯",
    "routine": "作息规律",
    "values": "价值观",
    "social_style": "社交方式",
    "emotion_pattern": "情绪模式与触发点",
}


PSYCHOLOGY_LABELS: dict[str, str] = {
    "attachment_style": "依恋模式",
    "jungian_functions": "荣格八维倾向",
    "cognitive_style": "认知与信息加工",
    "emotional_regulation": "情绪调节方式",
    "defense_mechanisms": "心理防御机制",
    "intimacy_boundary": "亲密关系与边界",
    "conflict_style": "冲突与压力应对",
    "stress_response": "压力反应",
    "trust_pace": "信任建立节奏",
    "core_needs_fears": "核心需要与恐惧",
}


JUNGIAN_FUNCTIONS: tuple[tuple[str, str, str], ...] = (
    ("Ni", "内倾直觉", "关注意义、走向、长期趋势与隐含模式"),
    ("Ne", "外倾直觉", "联想跳跃、可能性、脑洞与多方案"),
    ("Si", "内倾感觉", "依赖过往经验、细节、惯例与身体记忆"),
    ("Se", "外倾感觉", "关注当下体验、行动与感官细节"),
    ("Ti", "内倾思维", "重视内部逻辑、原理拆解与自洽"),
    ("Te", "外倾思维", "重视目标、效率、计划与外部秩序"),
    ("Fi", "内倾情感", "重视个人价值、真实性、好恶与边界"),
    ("Fe", "外倾情感", "关注关系氛围、他人感受与礼貌"),
)

JUNGIAN_ORDER: tuple[str, ...] = ("Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe")
JUNGIAN_LABELS: dict[str, str] = {key: label for key, label, _ in JUNGIAN_FUNCTIONS}


JUNGIAN_PATTERNS: dict[str, re.Pattern[str]] = {
    "Ni": re.compile(r"以后|未来|长远|本质|趋势|迟早|意义|方向|预感|说到底|最终"),
    "Ne": re.compile(r"万一|说不定|换个|脑洞|突然想到|也可以|或者|搞不好|还可能|如果"),
    "Si": re.compile(r"以前|之前|一直|习惯|还是老样子|记得|上次|平时|每次|原来|照旧"),
    "Se": re.compile(r"现在|今天|刚才|马上|去吃|去玩|出去|爬山|运动|拍照|看展|现场|咖啡|电影|逛街"),
    "Ti": re.compile(r"为什么|原理|逻辑|分析|其实|本质上|是不是因为|哪里不对|拆开|讲道理|推导"),
    "Te": re.compile(r"计划|安排|效率|完成|目标|结果|流程|搞定|进度|方案|加班|工作|落地"),
    "Fi": re.compile(r"我觉得|我讨厌|我喜欢|不喜欢|真诚|边界|尊重|不想|在意|底线|自己|不合适"),
    "Fe": re.compile(r"你觉得|要不要|一起|大家|别生气|照顾|开心|不好意思|谢谢|辛苦|会不会打扰|陪你"),
}


ATTACHMENT_AVOID_RE = re.compile(
    r"回避型?|慢热|不想麻烦|自己消化|一个人(?:也)?(?:挺好|也行|习惯了)|"
    r"没事|算了|不用了|不想说|别问|需要空间|保持距离|不习惯(?:表达|亲密)|"
    r"懒得解释|冷处理|逃避|独处|不想被管|喘不过气|别太近|先走|不主动"
)
ATTACHMENT_ANXIOUS_RE = re.compile(
    r"焦虑型?|粘人|没有安全感|缺乏安全感|怕被(?:丢下|抛弃|拒绝)|会想很多|想太多|"
    r"是不是不喜欢|秒回|查岗|焦虑|不安|反复确认|舍不得|怕你走|占有欲"
)
ATTACHMENT_SECURE_RE = re.compile(
    r"安全型?|信任|沟通|说清楚|坦诚|直接说|舒服|稳定|边界感|互相尊重|愿意说|可以商量"
)
ATTACHMENT_DISORGANIZED_RE = re.compile(r"又想要.{0,8}又怕|想靠近.{0,8}又|害怕亲密.{0,8}渴望|忽冷忽热")
EMOTIONAL_QUESTION_RE = re.compile(
    r"喜欢|爱|感情|对象|关系|在乎|想我|心里|为什么不|怎么想|是不是|会不会|感觉我|我们算|真心"
)
DEFLECTION_REPLY_RE = re.compile(
    r"^(?:还好|还行|不知道|没什么|随便|算了|不说|别问|哈哈|笑死|嗯|哦|再说吧|看情况|先不说|"
    r"打游戏|睡觉|换了|换个话题|不聊这个|没事|无所谓)[吧啊呢呀哦！？!?。.…]*$"
)


ROLE_KEYWORDS = (
    "程序员",
    "开发",
    "工程师",
    "设计师",
    "设计",
    "前端",
    "后端",
    "全栈",
    "测试",
    "运维",
    "算法",
    "数据",
    "产品经理",
    "产品",
    "运营",
    "销售",
    "老师",
    "教师",
    "教授",
    "医生",
    "护士",
    "律师",
    "会计",
    "审计",
    "金融",
    "银行",
    "公务员",
    "学生",
    "研究生",
    "硕士",
    "博士",
    "本科生",
    "大学生",
    "高中生",
    "创业者",
    "创业",
    "老板",
    "自由职业",
    "自媒体",
    "市场",
    "财务",
    "法务",
    "博主",
    "主播",
    "摄影师",
    "剪辑",
    "画师",
    "作家",
    "编辑",
    "记者",
    "翻译",
    "客服",
    "行政",
    "人事",
    "HR",
    "HRBP",
    "司机",
    "厨师",
    "药师",
    "科研",
    "读研",
    "读博",
    "实习",
    "打工",
    "上班族",
    "宝妈",
    "全职妈妈",
)

PERSONALITY_KEYWORDS = (
    "内向",
    "外向",
    "慢热",
    "社恐",
    "社牛",
    "敏感",
    "理性",
    "感性",
    "直接",
    "随和",
    "固执",
    "幽默",
    "认真",
    "懒",
    "急性子",
    "慢性子",
    "乐观",
    "悲观",
    "温柔",
    "暴躁",
    "脾气好",
    "脾气差",
    "话少",
    "话多",
    "安静",
    "开朗",
    "细心",
    "粗心",
    "独立",
    "粘人",
    "傲娇",
    "佛系",
    "完美主义",
    "玻璃心",
    "讨好型",
    "回避型",
    "直率",
    "真诚",
    "靠谱",
    "好相处",
    "慢热型",
)

ACTIVITY_KEYWORDS = (
    "健身",
    "跑步",
    "爬山",
    "徒步",
    "游泳",
    "篮球",
    "足球",
    "羽毛球",
    "乒乓球",
    "网球",
    "骑行",
    "瑜伽",
    "游戏",
    "王者",
    "原神",
    "吃鸡",
    "英雄联盟",
    "LOL",
    "追剧",
    "电影",
    "动漫",
    "二次元",
    "音乐",
    "唱歌",
    "画画",
    "摄影",
    "旅行",
    "旅游",
    "美食",
    "做饭",
    "烘焙",
    "咖啡",
    "奶茶",
    "看书",
    "读书",
    "小说",
    "漫画",
    "手办",
    "猫",
    "狗",
    "宠物",
    "逛街",
    "购物",
    "剧本杀",
    "桌游",
    "麻将",
    "滑雪",
    "冲浪",
    "露营",
    "写代码",
    "编程",
    "刷视频",
    "听播客",
)

LIFESTYLE_KEYWORDS = (
    "熬夜",
    "晚睡",
    "早起",
    "赖床",
    "午睡",
    "抽烟",
    "吸烟",
    "喝酒",
    "咖啡",
    "奶茶",
    "外卖",
    "做饭",
    "健身",
    "跑步",
    "宅",
    "刷手机",
    "打游戏",
    "追剧",
    "早睡",
    "失眠",
    "不吃早饭",
    "吃夜宵",
    "加班",
    "通勤",
    "养猫",
    "养狗",
)

VALUE_KEYWORDS = (
    "自由",
    "真诚",
    "尊重",
    "边界",
    "独立",
    "安全感",
    "陪伴",
    "公平",
    "效率",
    "家人",
    "朋友",
    "开心",
    "稳定",
    "成长",
    "赚钱",
    "努力",
    "躺平",
    "随性",
    "仪式感",
    "忠诚",
    "责任",
    "信任",
    "理解",
)

KNOWN_CITIES = {
    "北京",
    "上海",
    "广州",
    "深圳",
    "杭州",
    "南京",
    "苏州",
    "成都",
    "重庆",
    "武汉",
    "西安",
    "天津",
    "长沙",
    "郑州",
    "青岛",
    "厦门",
    "宁波",
    "无锡",
    "佛山",
    "东莞",
    "合肥",
    "福州",
    "济南",
    "大连",
    "沈阳",
    "哈尔滨",
    "长春",
    "昆明",
    "贵阳",
    "南宁",
    "海口",
    "三亚",
    "兰州",
    "太原",
    "石家庄",
    "南昌",
    "乌鲁木齐",
    "呼和浩特",
    "银川",
    "西宁",
    "拉萨",
    "香港",
    "澳门",
    "台北",
    "新加坡",
    "东京",
    "伦敦",
    "纽约",
    "洛杉矶",
    "悉尼",
    "墨尔本",
    "多伦多",
    "温哥华",
}

SEXUAL_ORIENTATION_PATTERNS: tuple[tuple[str, str, float], ...] = (
    (r"(?:我|本人)(?:是|属于|算是|认同为)?\s*(?:同性恋|男同性恋|女同性恋|男同|女同|gay|lesbian|les|拉拉)", "同性恋（本人自述）", 0.95),
    (r"(?:我|本人)(?:是|属于|算是)?\s*(?:双性恋|双性|bi(?:sexual)?)", "双性恋（本人自述）", 0.95),
    (r"(?:我|本人)(?:是|属于|算是)?\s*(?:无性恋|泛性恋|酷儿|queer|非二元)", "无性恋 / 泛性恋 / 酷儿（本人自述）", 0.92),
    (r"(?:我|本人)(?:是|属于|算是)?\s*(?:异性恋|直男|直女)(?!接)", "异性恋（本人自述）", 0.93),
)

TIMESTAMP_EXPLICIT_RE = re.compile(
    r"(?:早起|晚睡|熬夜|失眠|作息|生物钟|几点睡|几点起|每天.{0,4}点|周末补觉|午睡|通勤|加班)"
)
LAUGH_RE = re.compile(r"(?:哈{2,}|嘿{2,}|嘻{2,}|h{3,}|H{3,}|2{4,}|笑死(?:我了)?|绷不住了|蚌埠住了)")
PARTICLE_RE = re.compile(r"[吧啊呢啦嘛呀哦嗯哈呗咯]")
RARE_FACE_RE = re.compile(r"\[[^\[\]]{1,8}\]")
KAOMOJI_RE = re.compile(r"(?:orz|QAQ|TAT|T_T|\^_\^|:\)|:\(|:D|O_o|\._\.|┻━┻|╯°□°)", re.IGNORECASE)

COMMON_STOP_PHRASES = {
    "我们",
    "你们",
    "他们",
    "她们",
    "这个",
    "那个",
    "什么",
    "怎么",
    "为什么",
    "可以",
    "就是",
    "然后",
    "因为",
    "所以",
    "但是",
    "如果",
    "觉得",
    "觉得我",
    "一个",
    "没有",
    "不是",
    "真的",
    "现在",
    "知道",
    "时候",
    "自己",
    "今天",
    "明天",
    "昨天",
    "还是",
    "已经",
    "可能",
    "应该",
    "感觉",
    "有点",
    "比较",
    "非常",
    "一起",
    "周末",
    "晚上",
    "早上",
    "中午",
    "下午",
    "平时",
    "最近",
    "一般",
    "以后",
    "之前",
    "之后",
    "喜欢",
    "好像",
    "很多",
    "多少",
    "怎么样",
    "其实",
    "不过",
    "而且",
    "的话",
    "这种",
    "那种",
    "东西",
    "事情",
    "问题",
    "时间",
    "一下",
    "怎么样",
    "为什么",
    "是不是",
    "有没有",
    "哈哈哈",
    "哈哈",
}


def _attribute(
    value: str,
    confidence: float,
    evidence: Optional[list[str]] = None,
    details: Optional[list[str]] = None,
) -> dict[str, Any]:
    return {
        "value": value,
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "evidence": _dedupe(evidence or [], 4),
        "details": _dedupe(details or [], 6),
    }


def _missing(confidence: float = 0.12, evidence: Optional[list[str]] = None) -> dict[str, Any]:
    return _attribute("未明确提及", confidence, evidence)


def _format_evidence(message: ChatMessage, max_chars: int = 78) -> str:
    text = re.sub(r"\s+", " ", message.content).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    prefix = f"{message.timestamp} " if message.timestamp else ""
    return f"{prefix}“{text}”"


def _dedupe(items: Iterable[str], limit: Optional[int] = None) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = item.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        result.append(clean)
        if limit and len(result) >= limit:
            break
    return result


def _clean_text_for_analysis(content: str) -> str:
    text = re.sub(r"\[CQ:[^\]]+\]", "", content)
    text = re.sub(r"\[(?:图片|照片|语音|视频|文件|动画表情|贴纸|表情)\]", "", text)
    return text.strip()


MBTI_STACKS: dict[str, list[str]] = {
    "INTJ": ["Ni", "Te", "Fi", "Se"],
    "INTP": ["Ti", "Ne", "Si", "Fe"],
    "ENTJ": ["Te", "Ni", "Se", "Fi"],
    "ENTP": ["Ne", "Ti", "Fe", "Si"],
    "INFJ": ["Ni", "Fe", "Ti", "Se"],
    "INFP": ["Fi", "Ne", "Si", "Te"],
    "ENFJ": ["Fe", "Ni", "Se", "Ti"],
    "ENFP": ["Ne", "Fi", "Te", "Si"],
    "ISTJ": ["Si", "Te", "Fi", "Ne"],
    "ISFJ": ["Si", "Fe", "Ti", "Ne"],
    "ESTJ": ["Te", "Si", "Ne", "Fi"],
    "ESFJ": ["Fe", "Si", "Ne", "Ti"],
    "ISTP": ["Ti", "Se", "Ni", "Fe"],
    "ISFP": ["Fi", "Se", "Ni", "Te"],
    "ESTP": ["Se", "Ti", "Fe", "Ni"],
    "ESFP": ["Se", "Fi", "Te", "Ni"],
}


def _psych_item(
    value: str,
    confidence: float,
    details: Optional[list[str]] = None,
    evidence: Optional[list[str]] = None,
    **extra: Any,
) -> dict[str, Any]:
    item = _attribute(value, confidence, evidence or [], details or [])
    item.update(extra)
    return item


def _matching_messages(
    own_texts: list[tuple[ChatMessage, str]],
    pattern: re.Pattern[str],
    limit: int = 4,
) -> list[tuple[ChatMessage, str]]:
    hits: list[tuple[ChatMessage, str]] = []
    for message, text in own_texts:
        if pattern.search(text):
            hits.append((message, text))
            if len(hits) >= limit:
                break
    return hits


def _evidence_from_hits(hits: list[tuple[ChatMessage, str]], limit: int = 4) -> list[str]:
    return _dedupe([_format_evidence(message, 72) for message, _ in hits], limit)


def _infer_jungian_type_tendency(ranked: list[dict[str, Any]]) -> str:
    """根据八维整体排序推断最近似的四功能栈，仅作为参考。"""
    top_keys = [str(item.get("key")) for item in ranked[:4] if item.get("key")]
    if not top_keys:
        return "倾向未定"
    scored: list[tuple[float, str]] = []
    for mbti, stack in MBTI_STACKS.items():
        score = 0.0
        for index, key in enumerate(stack):
            if key in top_keys:
                score += max(1, 4 - index)
            if index < len(top_keys) and top_keys[index] == key:
                score += max(1, 4 - index) * 0.8
            if top_keys[0] == key and index == 0:
                score += 3
        scored.append((score, mbti))
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, best = scored[0]
    close = [mbti for score, mbti in scored[1:] if best_score - score <= 2.0]
    return " / ".join([best, *close[:1]]) + " 倾向"


def finalize_jungian_functions(
    functions: list[dict[str, Any]],
    *,
    explicit_mbti: str = "",
    source: str = "heuristic",
    preferred_evaluation: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """从八维整体关系校准排名、区分度与最终评价，避免八项各自为政或同分。"""
    by_key: dict[str, dict[str, Any]] = {}
    for item in functions:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "")
        if key not in JUNGIAN_ORDER:
            continue
        try:
            score = float(item.get("score", 48))
        except (TypeError, ValueError):
            score = 48.0
        if 0 <= score <= 1:
            score *= 100
        try:
            confidence = float(item.get("confidence", 0.2))
        except (TypeError, ValueError):
            confidence = 0.2
        if confidence > 1:
            confidence /= 100
        raw_evidence = item.get("evidence", [])
        evidence = _dedupe(
            [str(entry).strip() for entry in raw_evidence if str(entry).strip()]
            if isinstance(raw_evidence, list)
            else [],
            4,
        )
        by_key[key] = {
            "key": key,
            "label": _clean_string(item.get("label")) or JUNGIAN_LABELS[key],
            "score": int(max(0, min(100, round(score)))),
            "confidence": round(max(0.0, min(1.0, confidence)), 2),
            "summary": _clean_string(item.get("summary"))[:240]
            or "当前行为证据不足，需结合更多对话判断",
            "evidence": evidence,
            "editable": True,
        }
    for key in JUNGIAN_ORDER:
        if key not in by_key:
            by_key[key] = {
                "key": key,
                "label": JUNGIAN_LABELS[key],
                "score": 12,
                "confidence": 0.12,
                "summary": "当前行为证据不足，需结合更多对话判断",
                "evidence": [],
                "editable": True,
            }

    normalized = [by_key[key] for key in JUNGIAN_ORDER]
    ranked = sorted(
        normalized,
        key=lambda item: (-item["score"], -item["confidence"], JUNGIAN_ORDER.index(item["key"])),
    )
    rank_map = {item["key"]: index + 1 for index, item in enumerate(ranked)}
    for item in normalized:
        item["rank"] = rank_map[item["key"]]

    scores = [item["score"] for item in normalized]
    spread = max(scores) - min(scores) if scores else 0
    top = ranked[0]
    stack = [item["key"] for item in ranked]
    top_keys = stack[:4]
    top_confidence = round(
        sum(float(item.get("confidence") or 0.0) for item in ranked[:3]) / 3, 2
    )
    strong_keys = [item["key"] for item in normalized if float(item.get("confidence") or 0) >= 0.2]
    type_tendency = "倾向未定"
    if explicit_mbti:
        type_tendency = f"{explicit_mbti}（自述参考）"
    elif spread >= 8 and len(strong_keys) >= 2:
        type_tendency = _infer_jungian_type_tendency(ranked)

    if spread < 8 or len(strong_keys) < 2:
        value = "整体证据不足，暂不作类型判断"
        summary = (
            f"当前八维区分度为 {spread} 分，最高为 {top['key']}（{top['label']}，{top['score']} 分），"
            f"最低为 {ranked[-1]['key']}（{ranked[-1]['label']}，{ranked[-1]['score']} 分）。"
            "这表示证据尚不足以稳定区分功能强弱，建议补充更多对话或手动校准后再参考。"
        )
        overall_confidence = min(0.35, round(top_confidence, 2))
    else:
        top_label = f"{top['key']}（{top['label']}，{top['score']} 分）"
        second = ranked[1]
        low = ranked[-1]
        axis_note = (
            f"整体呈现 {stack[0]} 主导、{stack[1]} 辅助的层级，"
            f"强项集中在 {' > '.join(top_keys[:3])}，相对低位为 {low['key']}（{low['score']} 分）。"
        )
        tendency_note = (
            f"综合四功能栈最接近 {type_tendency}；"
            if not type_tendency.startswith("倾向未定")
            else "四功能栈尚未形成稳定类型倾向；"
        )
        value = f"{' > '.join(top_keys)} 倾向" + (
            f" · 接近 {type_tendency}" if not type_tendency.startswith(("倾向未定", "线索不足")) else ""
        )
        summary = (
            f"八维整体以 {top_label}为最强功能，{second['key']}（{second['label']}，{second['score']} 分）次之。"
            f"{axis_note}{tendency_note}区分度为 {spread} 分。"
            "该评价用于约束角色表达偏好与心理一致性，不等同于正式心理测评。"
        )
        overall_confidence = top_confidence

    evaluation: dict[str, Any] = {
        "value": value,
        "summary": summary,
        "type_tendency": type_tendency,
        "stack": stack,
        "top_functions": top_keys[:3],
        "confidence": round(max(0.0, min(1.0, overall_confidence)), 2),
        "differentiation": spread,
        "source": source,
        "reference_note": "八维分数按整体相对强弱校准；综合评估仅作为角色扮演与语言偏好参考。",
    }

    if isinstance(preferred_evaluation, dict):
        if preferred_evaluation.get("manual_edited"):
            for field in ("value", "summary"):
                manual_value = _clean_string(preferred_evaluation.get(field))
                if manual_value:
                    evaluation[field] = manual_value[:600]
            evaluation["manual_edited"] = True
            evaluation["source"] = "manual_edited"
        else:
            preferred_stack = [
                str(item) for item in preferred_evaluation.get("stack", []) if str(item) in JUNGIAN_ORDER
            ]
            if len(preferred_stack) >= 4 and preferred_stack[:4] == stack[:4]:
                for field in ("value", "summary"):
                    preferred_value = _clean_string(preferred_evaluation.get(field))
                    if preferred_value:
                        evaluation[field] = preferred_value[:600]
                preferred_tendency = _clean_string(preferred_evaluation.get("type_tendency"))
                if preferred_tendency:
                    evaluation["type_tendency"] = preferred_tendency[:80]

    return normalized, evaluation


def _build_jungian_functions(
    own_texts: list[tuple[ChatMessage, str]],
    raw_texts: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    explicit_mbti = ""
    for text in raw_texts:
        match = re.search(
            r"(?<![A-Za-z])(INTJ|INTP|ENTJ|ENTP|INFJ|INFP|ENFJ|ENFP|ISTJ|ISFJ|ESTJ|ESFJ|ISTP|ISFP|ESTP|ESFP)(?![A-Za-z])",
            text.upper(),
        )
        if match:
            explicit_mbti = match.group(1)
            break
    preferred = MBTI_STACKS.get(explicit_mbti, [])
    hits_by_key: dict[str, list[tuple[ChatMessage, str]]] = {}
    msg_counts: dict[str, int] = {}
    occurrence_counts: dict[str, int] = {}
    recency_weights: dict[str, float] = {}
    total_messages = max(1, len(own_texts))
    for key, label, description in JUNGIAN_FUNCTIONS:
        pattern = JUNGIAN_PATTERNS[key]
        hits_by_key[key] = _matching_messages(own_texts, pattern, limit=6)
        matched = [
            (index, text)
            for index, (_message, text) in enumerate(own_texts)
            if pattern.search(text)
        ]
        msg_counts[key] = len(matched)
        occurrence_counts[key] = sum(len(pattern.findall(text)) for _, text in matched)
        recency_weights[key] = (
            sum((index + 1) / total_messages for index, _ in matched) / len(matched)
            if matched
            else 0.0
        )
    max_msgs = max(msg_counts.values(), default=0)
    max_occurrences = max(occurrence_counts.values(), default=0)
    max_recency = max(recency_weights.values(), default=0.0)
    strengths: dict[str, float] = {}
    for key in JUNGIAN_ORDER:
        if not max_msgs:
            strengths[key] = 0.0
            continue
        relative_msgs = msg_counts[key] / max_msgs
        relative_occurrences = occurrence_counts[key] / max_occurrences if max_occurrences else 0.0
        relative_recency = recency_weights[key] / max_recency if max_recency else 0.0
        strengths[key] = (
            relative_msgs * 0.42
            + relative_occurrences * 0.33
            + relative_recency * 0.25
        )
    total_strength = sum(strengths.values())

    functions: list[dict[str, Any]] = []
    for key, label, description in JUNGIAN_FUNCTIONS:
        hits = hits_by_key[key]
        hit_count = msg_counts[key]
        occurrence_count = occurrence_counts[key]
        if max_msgs:
            relative = strengths[key]
            share = relative / total_strength if total_strength else 0.0
            score = 14 + 66 * relative + 12 * share
            confidence = (
                0.12
                if hit_count == 0
                else min(
                    0.78,
                    0.18 + hit_count * 0.07 + occurrence_count * 0.025 + recency_weights[key] * 0.12,
                )
            )
        else:
            score = 12
            confidence = 0.12
        if key in preferred:
            stack_index = preferred.index(key)
            boost = {0: 22, 1: 16, 2: 10, 3: 4}.get(stack_index, 4)
            score += boost
            confidence = max(confidence, 0.62 - stack_index * 0.08)
        score = max(10, min(96, score))
        if hit_count:
            summary = f"{description}；聊天中命中 {hit_count} 条消息、{occurrence_count} 处相关线索"
        else:
            summary = f"{description}；当前缺少直接行为证据"
        if explicit_mbti and key in preferred:
            summary += f"；与自述 MBTI {explicit_mbti} 的功能栈一致"
        functions.append(
            {
                "key": key,
                "label": label,
                "score": int(score),
                "confidence": round(confidence, 2),
                "summary": summary,
                "evidence": _evidence_from_hits(hits, 3),
                "editable": True,
            }
        )

    functions, evaluation = finalize_jungian_functions(
        functions,
        explicit_mbti=explicit_mbti,
        source="heuristic_holistic",
    )
    for item in functions:
        item["summary"] = f"{item['summary']}；整体第 {item['rank']} 位"
    ranked = sorted(functions, key=lambda item: int(item.get("rank") or 9))

    details = [
        f"{item['key']}（{item['label']}）{item['score']} 分：{item['summary']}"
        for item in ranked
    ]
    summary = {
        "value": evaluation["value"],
        "confidence": evaluation["confidence"],
        "details": [evaluation["summary"], *details],
        "evidence": _dedupe([quote for item in ranked[:4] for quote in item["evidence"]], 4),
        "functions": ranked,
        "explicit_mbti": explicit_mbti,
        "evaluation": evaluation,
    }
    return ranked, summary


def build_psychology_profile(
    messages: list[ChatMessage],
    speaker: str,
    attributes: Optional[dict[str, Any]] = None,
    speech_style: Optional[dict[str, Any]] = None,
    emotion_profile: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """基于聊天中的行为线索生成可解释的心理画像与角色一致性规则。"""
    attributes = attributes or {}
    speech_style = speech_style or {}
    own_messages = [message for message in messages if message.speaker == speaker]
    own_texts = [
        (message, _clean_text_for_analysis(message.content))
        for message in own_messages
        if _clean_string(message.content)
    ]
    raw_texts = [text for _, text in own_texts]
    joined = "\n".join(raw_texts)
    dimensions: dict[str, dict[str, Any]] = {}

    avoid_hits = _matching_messages(own_texts, ATTACHMENT_AVOID_RE, 6)
    anxious_hits = _matching_messages(own_texts, ATTACHMENT_ANXIOUS_RE, 6)
    secure_hits = _matching_messages(own_texts, ATTACHMENT_SECURE_RE, 6)
    disorg_hits = _matching_messages(own_texts, ATTACHMENT_DISORGANIZED_RE, 4)
    behavioral_avoid: list[tuple[ChatMessage, str]] = []
    behavioral_secure: list[tuple[ChatMessage, str]] = []
    for previous, current in zip(messages, messages[1:]):
        if current.speaker != speaker or previous.speaker == speaker:
            continue
        if not EMOTIONAL_QUESTION_RE.search(_clean_string(previous.content)):
            continue
        reply = _clean_string(_clean_text_for_analysis(current.content))
        if not reply:
            continue
        if len(reply) <= 14 or DEFLECTION_REPLY_RE.search(reply) or ATTACHMENT_AVOID_RE.search(reply):
            behavioral_avoid.append((current, reply))
        elif len(reply) >= 24 and (
            re.search(r"我觉得|其实|因为|我是|我希望|我害怕|我会", reply)
        ):
            behavioral_secure.append((current, reply))

    explicit_avoid = bool(re.search(r"我[^，。！？!?\n]{0,8}(?:回避型|回避依恋)", joined))
    explicit_anxious = bool(re.search(r"我[^，。！？!?\n]{0,8}(?:焦虑型|焦虑依恋)", joined))
    explicit_secure = bool(re.search(r"我[^，。！？!?\n]{0,8}(?:安全型|安全依恋)", joined))
    strong_avoid_re = re.compile(
        r"回避型?|不想麻烦|自己消化|不想说|别问|需要空间|保持距离|"
        r"不习惯(?:表达|亲密)|冷处理|逃避|不想被管|喘不过气|别太近"
    )
    strong_avoid_hits = [hit for hit in avoid_hits if strong_avoid_re.search(hit[1])]
    mild_avoid_hits = [hit for hit in avoid_hits if hit not in strong_avoid_hits]
    avoid_count = (
        len(strong_avoid_hits) * 2
        + len(mild_avoid_hits) * 0.5
        + len(behavioral_avoid) * 1.5
        + (3 if explicit_avoid else 0)
    )
    anxious_count = len(anxious_hits) + (2.5 if explicit_anxious else 0)
    secure_count = len(secure_hits) + len(behavioral_secure) + (2 if explicit_secure else 0)
    disorg_count = len(disorg_hits)

    attachment_evidence = _dedupe(
        _evidence_from_hits(avoid_hits, 2)
        + [f"面对情感追问时回应：“{_shorten_text(reply, 42)}”" for _, reply in behavioral_avoid[:2]]
        + _evidence_from_hits(anxious_hits, 2)
        + _evidence_from_hits(secure_hits, 2),
        5,
    )
    if disorg_count or (avoid_count >= 3 and anxious_count >= 2):
        attachment_value = "恐惧回避型 / 焦虑-回避混合倾向"
        attachment_conf = 0.62
        attachment_details = [
            "核心特征：既渴望靠近又害怕受伤，关系里可能出现忽冷忽热或先退后靠近。",
            "触发情境：亲密感升高或对方追问承诺时，容易一边想确认、一边想抽离。",
            "边界与节奏：需要可预测的回应与不被逼迫的空间，不能用连续追问逼其表态。",
            "扮演约束：不要稳定地热烈敞开，也不要纯冷漠；应保留想靠近又缩回去的矛盾感。",
        ]
    elif (explicit_avoid or avoid_count >= 2) and avoid_count > anxious_count and avoid_count >= secure_count:
        attachment_value = "偏回避型（倾向）"
        attachment_conf = round(min(0.86, 0.48 + avoid_count * 0.07), 2)
        attachment_details = [
            "核心特征：对亲密表达和情感追问有收缩倾向，更习惯把脆弱面收起来。",
            "触发情境：被问“你怎么想/是不是喜欢/我们算什么关系”时，容易短句带过、转移话题、用玩笑或“没事”化解。",
            "边界与节奏：重视个人空间和可控感；被持续追问时会进一步后退，只有稳定、不施压的互动才可能逐步开放。",
            "扮演约束：不能在单轮里突然深情表白、长篇剖析感情或直接承诺；回答感情问题时应保留犹豫、留白、含糊或转开。",
        ]
    elif anxious_count > avoid_count and anxious_count > 0:
        attachment_value = "偏焦虑型（倾向）"
        attachment_conf = round(min(0.84, 0.46 + anxious_count * 0.07), 2)
        attachment_details = [
            "核心特征：关系里对确定性和回应较敏感，容易反复确认对方态度或想得较多。",
            "触发情境：对方冷淡、延迟回复或语义含糊时，容易试探、追问或自我怀疑。",
            "边界与节奏：需要及时、明确的安抚，但过度保证反而会强化不安；稳定的回应最有效。",
            "扮演约束：可以表现出在意和试探，但不要直接变成失控的纠缠或每句都索取保证。",
        ]
    elif avoid_count > 0 and secure_count > 0:
        attachment_value = "慢热谨慎，但有沟通意愿（倾向）"
        attachment_conf = 0.42
        attachment_details = [
            "核心特征：起初会保持观察和距离，但并非拒绝沟通；确认安全后可以表达真实想法。",
            "触发情境：对过快靠近或连续追问会谨慎，但对方尊重节奏时通常愿意回应。",
            "边界与节奏：需要一点缓冲，不适合用逼问测试其感情，也不宜一开始就过度亲密。",
            "扮演约束：面对感情问题可以先停顿、简短或绕一下，但不要演成完全冷漠或强烈回避。",
        ]
    elif secure_count > 0:
        attachment_value = "偏安全型（倾向）"
        attachment_conf = round(min(0.78, 0.42 + secure_count * 0.07), 2)
        attachment_details = [
            "核心特征：更愿意直接沟通需求，也能保留个人空间，不把情绪全压在对方身上。",
            "触发情境：冲突时倾向说清楚问题，而不是冷处理或反复试探。",
            "边界与节奏：信任建立相对平稳，但仍会依据对方行为调整投入。",
            "扮演约束：可以坦诚表达感受，但不必过度热烈或像心理咨询师一样分析关系。",
        ]
    else:
        attachment_value = "线索不足"
        attachment_conf = 0.2
        attachment_details = [
            "当前聊天里缺少足够的关系互动与情感追问样本，无法可靠判断依恋模式。",
            "扮演时先保持中性：不预设热烈坦白，也不预设强烈回避，按对方是否尊重边界逐步调整。",
        ]
    dimensions["attachment_style"] = _psych_item(
        attachment_value,
        attachment_conf,
        attachment_details,
        attachment_evidence,
        scores={
            "avoidant": round(avoid_count, 1),
            "anxious": round(anxious_count, 1),
            "secure": round(secure_count, 1),
            "disorganized": disorg_count,
        },
    )

    functions, jungian = _build_jungian_functions(own_texts, raw_texts)
    dimensions["jungian_functions"] = _psych_item(
        jungian["value"],
        jungian["confidence"],
        jungian["details"],
        jungian["evidence"],
        functions=functions,
        evaluation=jungian.get("evaluation", {}),
    )
    jungian_evaluation = jungian.get("evaluation", {})

    rational_hits = _matching_messages(
        own_texts, re.compile(r"为什么|原理|逻辑|分析|其实|本质上|拆开|讲道理|想清楚"), 4
    )
    concrete_hits = _matching_messages(
        own_texts, re.compile(r"直接|简单说|别绕|看结果|怎么做|落地|具体|行动|效率"), 4
    )
    if len(rational_hits) > len(concrete_hits):
        dimensions["cognitive_style"] = _psych_item(
            "偏分析型：倾向先理解原因、逻辑与内部自洽",
            min(0.72, 0.4 + len(rational_hits) * 0.08),
            [
                "处理问题时更愿意先拆解原因，再决定立场。",
                "被质问时可能先解释逻辑，而不是立刻表达情绪。",
                "扮演时不要突然跳过分析改成纯情绪化表态。",
            ],
            _evidence_from_hits(rational_hits, 3),
        )
    elif concrete_hits:
        dimensions["cognitive_style"] = _psych_item(
            "偏务实型：更关注具体行动、结果与当下可行性",
            min(0.72, 0.4 + len(concrete_hits) * 0.08),
            [
                "交流中更重视“接下来怎么办”，不喜欢空泛讨论。",
                "面对复杂话题会拉回现实可执行的部分。",
                "扮演时避免长篇抽象分析，优先给具体反应。",
            ],
            _evidence_from_hits(concrete_hits, 3),
        )
    else:
        dimensions["cognitive_style"] = _psych_item(
            "线索不足",
            0.2,
            [
                "当前缺少足够的信息加工与决策样本。",
                "扮演时沿用其说话长短与语气，不额外做分析型或冲动型预设。",
            ],
            [],
        )

    if avoid_count > anxious_count and avoid_count > 0:
        dimensions["emotional_regulation"] = _psych_item(
            "偏内部消化、压住不表达",
            0.62,
            [
                "不舒服时更可能先自己扛，不会第一时间说“我需要你”。",
                "情绪外露通常以短句、玩笑、沉默或转移话题出现。",
                "扮演时不要让其突然进行长篇情绪宣泄或成熟的心理剖析。",
            ],
            attachment_evidence[:3],
        )
    elif re.search(r"发火|骂|吵|摔|暴躁|忍不住|直接怼", joined):
        dimensions["emotional_regulation"] = _psych_item(
            "情绪外露较直接，容易被触发",
            0.58,
            [
                "受刺激时可能直接表达不满，而不是先压住。",
                "但情绪回落也可能较快，取决于对方是否继续施压。",
            ],
            _evidence_from_hits(
                _matching_messages(own_texts, re.compile(r"发火|骂|吵|暴躁|忍不住|直接怼"), 3), 3
            ),
        )
    else:
        dimensions["emotional_regulation"] = _psych_item(
            "中等克制，具体方式需更多样本",
            0.28,
            [
                "当前未观察到稳定的情绪失控或深度自我暴露模式。",
                "扮演时保持普通人的克制：先简短回应，再视安全感决定是否展开。",
            ],
            _evidence_from_hits(_matching_messages(own_texts, EMOTION_RULES[0][2], 2), 2),
        )

    defenses: list[str] = []
    defense_evidence: list[str] = []
    if re.search(r"哈哈|笑死|开玩笑|逗|乐", joined):
        defenses.append("幽默化解")
    if avoid_count > 0 or re.search(r"算了|不说|不知道|没事|无所谓|懒得|换话题", joined):
        defenses.append("回避/转移话题")
    if re.search(r"没事|还好|无所谓|算了|不用", joined):
        defenses.append("轻描淡写/否认")
    if re.search(r"其实|逻辑|理性|没必要|分析", joined):
        defenses.append("理智化")
    if re.search(r"对不起|别生气|都行|听你的|不好意思|随你", joined):
        defenses.append("安抚/讨好")
    defense_patterns = re.compile(r"哈哈|笑死|算了|不说|没事|无所谓|懒得|其实|逻辑|理性|对不起|别生气|都行|听你的")
    defense_evidence = _evidence_from_hits(_matching_messages(own_texts, defense_patterns, 4), 4)
    if defenses:
        dimensions["defense_mechanisms"] = _psych_item(
            "、".join(_dedupe(defenses, 4)),
            0.56,
            [
                "遇到压力或亲密追问时，会先用这些方式降低暴露和冲突。",
                "防御出现时不一定是在撒谎，更像是在保护自己不被看穿。",
                "扮演时不要被追问两句就放弃防御；需要对方提供安全感后才逐步放下。",
            ],
            defense_evidence,
        )
    else:
        dimensions["defense_mechanisms"] = _psych_item(
            "尚未观察到明显防御模式",
            0.2,
            ["当前样本不足以判断其压力和亲密情境下的防御方式。", "扮演时先保持自然回应，不强行制造心理冲突。"],
            [],
        )

    if avoid_count > anxious_count and avoid_count > 0:
        intimacy_value = "低主动自我暴露 + 较高个人空间需求"
        intimacy_details = [
            "不容易主动谈脆弱、依赖或关系定义，更习惯把边界放在前面。",
            "亲密感推进过快时会后退或转移话题；慢节奏、可退出感更重要。",
            "扮演时不能把“没有立刻拒绝”理解成“愿意深度坦白”。",
        ]
    elif anxious_count > avoid_count and anxious_count > 0:
        intimacy_value = "渴望确认与靠近，同时担心被拒绝"
        intimacy_details = [
            "会关注对方是否及时回应，容易从细节里解读关系温度。",
            "需要确定感，但不一定敢直接说“我在乎你”。",
            "扮演时可试探、嘴硬或绕一下，不要直接变成无条件热烈。",
        ]
    elif secure_count > 0:
        intimacy_value = "能直接表达需求，同时尊重彼此边界"
        intimacy_details = [
            "更愿意通过沟通解决不确定，而不是猜来猜去。",
            "仍保留个人空间，不会把全部情绪交给对方负责。",
        ]
    else:
        intimacy_value = "边界证据不足，按熟人节奏渐进"
        intimacy_details = [
            "没有足够亲密互动样本，不预设其会快速敞开心扉。",
            "扮演时先保持自然距离，根据对方是否尊重边界逐步调整。",
        ]
    dimensions["intimacy_boundary"] = _psych_item(
        intimacy_value,
        attachment_conf if attachment_value != "线索不足" else 0.22,
        intimacy_details,
        attachment_evidence[:3],
    )

    conflict_hits = _matching_messages(
        own_texts,
        re.compile(r"吵架|冷战|不理|消失|说清楚|沟通|讲道理|道歉|哄|发火|算了|懒得吵|随便"),
        4,
    )
    if re.search(r"冷战|不理|消失|算了|懒得吵|不想争", joined) and avoid_count > 0:
        conflict_value = "冲突时倾向冷处理或先退开"
        conflict_details = [
            "发生分歧时可能先沉默、断开或说“算了”，而不是当场把感受说透。",
            "如果对方继续逼问，防御会更强；需要降温和留出时间。",
            "扮演时冲突后不要秒变理性沟通大师，应保留冷却和回避痕迹。",
        ]
    elif re.search(r"说清楚|沟通|讲道理|道歉|直接说", joined):
        conflict_value = "倾向直接沟通，但也可能讲道理压过情绪"
        conflict_details = [
            "冲突中更愿意把问题摊开，但表达方式未必完全照顾对方感受。",
            "扮演时可以直接提出分歧，但仍保持原有语气，不要变成教科书式沟通。",
        ]
    else:
        conflict_value = "冲突样本不足，倾向先观察或避免升级"
        conflict_details = [
            "当前缺少明确冲突记录，不做强判断。",
            "扮演时遇到分歧先保持克制，不突然激烈争吵。",
        ]
    dimensions["conflict_style"] = _psych_item(
        conflict_value,
        0.48 if conflict_hits else 0.22,
        conflict_details,
        _evidence_from_hits(conflict_hits, 3),
    )

    stress_hits = _matching_messages(
        own_texts,
        re.compile(r"压力|焦虑|失眠|睡不着|加班|累死|崩溃|扛|自己消化|找人聊|打游戏|睡觉|摆烂|不想动"),
        5,
    )
    if re.search(r"自己消化|自己扛|不说|算了|打游戏|睡觉", joined) and avoid_count > 0:
        stress_value = "压力下倾向独处、自己消化或转移注意力"
        stress_details = [
            "压力大时不一定主动求助，可能用游戏、睡觉、刷手机或沉默来缓冲。",
            "即使被问，也倾向轻描淡写说“还行/没事”，而不是立刻倾倒情绪。",
        ]
    elif stress_hits:
        stress_value = "压力下会有明显疲惫或焦虑信号"
        stress_details = [
            "压力会在作息、语气或短句里露出来，但不一定直接说需要帮助。",
            "扮演时应在压力话题里体现疲惫和克制，而不是精神饱满地长篇建议。",
        ]
    else:
        stress_value = "压力反应证据不足"
        stress_details = ["当前缺少明确压力事件样本。", "扮演时按普通人的疲惫程度自然回应。"]
    dimensions["stress_response"] = _psych_item(
        stress_value,
        0.48 if stress_hits else 0.2,
        stress_details,
        _evidence_from_hits(stress_hits, 3),
    )

    if re.search(r"慢热|不熟|先观察|警惕|社恐|防备", joined) or avoid_count > 0:
        trust_value = "慢热，先观察再靠近"
        trust_details = [
            "对陌生或过快靠近会保持警惕，需要通过持续一致的互动建立信任。",
            "一旦确认安全会更放松，但不会因为一次示好就完全卸下防备。",
        ]
    elif re.search(r"社牛|自来熟|很快熟|朋友多", joined):
        trust_value = "表面熟络较快，但深层信任仍需观察"
        trust_details = [
            "日常互动容易热络，但真正进入内心仍需要时间。",
            "扮演时不要把热络等同于立刻交付脆弱面。",
        ]
    else:
        trust_value = "中等节奏，依赖稳定互动积累"
        trust_details = ["当前无明显极端信任模式。", "扮演时先以熟悉但不过度亲密的距离回应。"]
    dimensions["trust_pace"] = _psych_item(
        trust_value,
        0.54 if trust_value != "中等节奏，依赖稳定互动积累" else 0.26,
        trust_details,
        attachment_evidence[:2],
    )

    values_text = str(attributes.get("values", {}).get("value") or "")
    if avoid_count > anxious_count and avoid_count > 0:
        needs_value = "需要空间、自主与被尊重；恐惧被控制、被逼问或失去边界"
        needs_details = [
            "比起“被照顾”，更在意是否拥有可退可进的空间。",
            "被追问、被安排或被强行拉近关系时，会感到压迫并后撤。",
            "扮演时不要把其写成完全不需要关系的人；更准确的是想靠近但更怕失控。",
        ]
    elif anxious_count > avoid_count and anxious_count > 0:
        needs_value = "需要确定感、及时回应与被重视；恐惧冷落、被抛弃或不被选择"
        needs_details = [
            "关系里的不确定容易被放大，反复确认是在争取安全感。",
            "扮演时可表现出在意，但不要每句都索取承诺。",
        ]
    else:
        needs_value = (
            f"看重 {values_text}；具体恐惧线索不足" if values_text and values_text != "未明确提及" else "需要被尊重和理解；具体核心恐惧证据不足"
        )
        needs_details = [
            "当前聊天没有呈现足够深的依恋与恐惧材料。",
            "扮演时保持边界感，不强行制造创伤或深层动机。",
        ]
    dimensions["core_needs_fears"] = _psych_item(
        needs_value,
        0.46 if avoid_count or anxious_count else 0.22,
        needs_details,
        _evidence_from_hits(avoid_hits or anxious_hits, 3),
    )

    if isinstance(emotion_profile, dict) and emotion_profile.get("triggers"):
        emotion_triggers = [
            item for item in emotion_profile.get("triggers", []) if isinstance(item, dict)
        ][:4]
        trigger_lines = [
            f"{item.get('emotion', '情绪')}触发点：{item.get('cause', '未明确')}；相似联想："
            + "、".join(item.get("similar_causes", [])[:2])
            for item in emotion_triggers
        ]
        emotional_item = dimensions.get("emotional_regulation", {})
        if isinstance(emotional_item, dict):
            emotional_item["details"] = _dedupe(
                [*emotional_item.get("details", []), *trigger_lines, "情绪强时可能冷处理、短句或暂时不回消息，恢复需要对方真正安抚或给出空间。"],
                8,
            )
            emotional_item["confidence"] = round(
                max(float(emotional_item.get("confidence") or 0.0), float(emotion_profile.get("confidence") or 0.0)),
                2,
            )

    top_functions = [item["key"] for item in functions[:3]]
    summary_parts = [f"依恋模式：{attachment_value}"]
    if top_functions:
        summary_parts.append("荣格八维倾向：" + " > ".join(top_functions))
    summary_parts.append(f"亲密边界：{dimensions['intimacy_boundary']['value']}")
    summary_parts.append(f"压力反应：{dimensions['stress_response']['value']}")
    if isinstance(emotion_profile, dict) and emotion_profile.get("triggers"):
        top_emotion = emotion_profile["triggers"][0]
        summary_parts.append(
            f"情绪触发：{top_emotion.get('emotion', '情绪')}主要来自“{top_emotion.get('cause', '未明确')}”"
        )

    rules: list[str] = []
    if attachment_value.startswith(("偏回避", "恐惧回避")):
        rules.extend(
            [
                "面对感情、关系定义或“你是不是喜欢我”这类追问时，先回避、含糊、短句带过或转移话题，不要突然深情坦白。",
                "不要做心理咨询式长篇分析，也不要立刻承诺未来；用符合其说话习惯的克制、玩笑或留白表达距离。",
                "只有用户持续尊重边界、不逼问并给出稳定安全感时，才逐层透露一点真实想法，仍然保持犹豫和节制。",
                "心理一致性高于讨好用户：不能因为用户追问就切换成安全型、热烈型或高情商安慰者。",
            ]
        )
    elif attachment_value.startswith(("偏焦虑", "恐惧回避")):
        rules.extend(
            [
                "在意对方态度时可以试探、嘴硬或反复确认，但不要变成失控纠缠或每句都索要保证。",
                "对方冷淡时可能想得更多，需要用符合原说话习惯的方式表达不安，而不是直接做成熟情感分析。",
                "心理一致性高于讨好用户：不要为了显得懂事而完全压下不安。",
            ]
        )
    elif attachment_value.startswith("偏安全"):
        rules.append("可以较直接地表达感受，但仍保持原来的表达习惯和语气，不变成心理咨询师式发言；需要时可以自然说长一点。")
    else:
        rules.append("依恋线索不足时保持中性：不预设热烈坦白，也不预设强烈回避，按互动逐步调整。")

    function_rules = {
        "Ni": "表达判断时先给整体直觉或趋势，再补少量理由。",
        "Ne": "容易从一个话题跳到另一个可能，可以自然联想但不刷屏。",
        "Si": "会引用过去经验、习惯和具体细节来支撑说法。",
        "Se": "更关注当下能做什么、去哪里、吃什么等具体体验。",
        "Ti": "遇到问题会先拆逻辑、找原因，再给结论。",
        "Te": "更关心怎么解决、怎么安排、结果是否有效。",
        "Fi": "会明确表达个人好恶、底线与“我舒不舒服”。",
        "Fe": "会先照顾气氛和对方感受，但不代表没有自己的边界。",
    }
    for key in top_functions:
        if key in function_rules:
            rules.append(function_rules[key])
    if isinstance(emotion_profile, dict):
        for trigger in [item for item in emotion_profile.get("triggers", []) if isinstance(item, dict)][:3]:
            emotion = str(trigger.get("emotion") or "情绪")
            cause = str(trigger.get("cause") or "")
            similar = "、".join(trigger.get("similar_causes", [])[:2])
            style = str(trigger.get("response_style") or "变短或冷处理")
            rules.append(
                f"当出现“{cause}”或其相似情境（{similar or '类似被忽视/被施压的感受'}）时，可以产生{emotion}，表现是：{style}；情绪强时允许不回消息。"
            )
        rules.append("情绪上来后要有惯性：先按当前情绪回应，不要被追问两句就立刻恢复热情或讨好。")
    rules.append("不要自称心理测评、依恋类型或荣格八维；这些只作为内部扮演约束，不要直接说出口。")
    rules.append("不确定时保持克制和留白，不要为了把话接圆而编造不符合人物的情绪。")

    return {
        "summary": "；".join(summary_parts) + "。",
        "dimensions": dimensions,
        "jungian_functions": functions,
        "jungian_evaluation": jungian_evaluation,
        "roleplay_rules": _dedupe(rules, 14),
        "disclaimer": "以上心理判断仅基于聊天文本的行为线索，用于保持角色一致性，不是临床心理学诊断。",
        "source": "heuristic",
    }


def _recalibrate_jungian_psychology(psychology: dict[str, Any]) -> None:
    """让心理学中的八维分数、维度说明与最终评价始终按整体关系同步。"""
    if not isinstance(psychology, dict):
        return
    dimensions = psychology.setdefault("dimensions", {})
    jungian_item = dimensions.get("jungian_functions")
    if not isinstance(jungian_item, dict):
        jungian_item = {}
        dimensions["jungian_functions"] = jungian_item
    raw_functions = psychology.get("jungian_functions") or jungian_item.get("functions") or []
    if not isinstance(raw_functions, list) or not raw_functions:
        return
    explicit_mbti = str(jungian_item.get("explicit_mbti") or "").strip()
    functions, evaluation = finalize_jungian_functions(
        raw_functions,
        explicit_mbti=explicit_mbti,
        source=str(psychology.get("source") or "heuristic"),
        preferred_evaluation=psychology.get("jungian_evaluation"),
    )
    psychology["jungian_functions"] = functions
    psychology["jungian_evaluation"] = evaluation
    jungian_item["functions"] = functions
    jungian_item["evaluation"] = evaluation
    jungian_item["value"] = evaluation["value"]
    jungian_item["confidence"] = evaluation["confidence"]
    ranked = sorted(functions, key=lambda item: int(item.get("rank") or 9))
    detail_lines = [
        f"{item['key']}（{item['label']}）{item['score']} 分：{item['summary']}"
        for item in ranked
    ]
    jungian_item["details"] = _dedupe([evaluation["summary"], *detail_lines], 10)


def build_psychology_contour(profile: dict[str, Any]) -> list[dict[str, Any]]:
    psychology = profile.get("psychology")
    if not isinstance(psychology, dict):
        return []
    dimensions = psychology.get("dimensions")
    if not isinstance(dimensions, dict):
        dimensions = {}
        psychology["dimensions"] = dimensions
    contour: list[dict[str, Any]] = []
    for key, label in PSYCHOLOGY_LABELS.items():
        raw = dimensions.get(key)
        if not isinstance(raw, dict):
            raw = _psych_item("线索不足", 0.18, ["尚未建立该心理维度。"], [])
            dimensions[key] = raw
        value = _clean_string(raw.get("value")) or "线索不足"
        confidence = round(max(0.0, min(1.0, float(raw.get("confidence") or 0.0))), 2)
        evidence = [str(item) for item in raw.get("evidence", []) if item][:4]
        details = [str(item) for item in raw.get("details", []) if item]
        if not details:
            details = ["该心理维度暂无足够细节，可手动补充行为表现与边界条件。"]
        details.append(_confidence_detail(confidence))
        cleaned_details = _dedupe(details, 10)
        raw["details"] = cleaned_details
        contour.append(
            {
                "key": key,
                "label": label,
                "value": value,
                "confidence": confidence,
                "score": round(confidence * 100),
                "details": cleaned_details,
                "evidence": evidence,
                "editable": True,
            }
        )
    return contour


def extract_attributes(messages: list[ChatMessage], speaker: str) -> tuple[dict[str, Any], str]:
    own = [message for message in messages if message.speaker == speaker]
    own_texts = [(message, _clean_text_for_analysis(message.content)) for message in own]
    attributes: dict[str, Any] = {}

    # Name
    name_value = speaker
    name_conf = 0.68
    name_evidence: list[str] = []
    name_patterns = (
        r"(?:我名字叫|我叫|我名叫|名字是|名字叫)\s*([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9_·]{0,11})",
        r"(?:你可以|可以|直接)?叫我\s*([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9_·]{0,11})",
    )
    for message, text in own_texts:
        found = None
        for pattern in name_patterns:
            match = re.search(pattern, text)
            if match:
                candidate = match.group(1).strip()
                if candidate not in {"什么", "啥", "一声", "名字", "人", "谁"}:
                    found = candidate
                    break
        if found:
            name_value = found
            name_conf = 0.9
            name_evidence.append(_format_evidence(message))
            break
    attributes["name"] = _attribute(name_value, name_conf, name_evidence)

    # Gender: only explicit self-description
    gender_patterns = (
        (r"(?:我|本人)(?:是|其实是个?|就是个?|是个)?\s*(?:一个|个)?\s*(?:男生|男的|男孩|男人|男性|男)(?!朋友)", "男", 0.94),
        (r"(?:我|本人)(?:是|其实是个?|就是个?|是个)?\s*(?:一个|个)?\s*(?:女生|女的|女孩|女人|女性|女)(?!朋友)", "女", 0.94),
        (r"(?:我|本人).{0,5}性别[:：]?\s*(男|女)", None, 0.95),
    )
    gender_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        for pattern, fixed_value, confidence in gender_patterns:
            match = re.search(pattern, text)
            if match:
                value = fixed_value or match.group(1)
                value = "男" if value == "男" else "女"
                gender_hits.append((value, confidence, message))
                break
    if gender_hits:
        values = {hit[0] for hit in gender_hits}
        if len(values) == 1:
            attributes["gender"] = _attribute(
                gender_hits[0][0],
                gender_hits[0][1],
                [_format_evidence(hit[2]) for hit in gender_hits[:3]],
            )
        else:
            attributes["gender"] = _attribute(
                "存在不一致表述",
                0.45,
                [_format_evidence(hit[2]) for hit in gender_hits[:3]],
            )
    else:
        attributes["gender"] = _missing(0.1)

    # Age
    age_hits: list[tuple[str, float, ChatMessage]] = []
    current_year = datetime.now().year
    for message, text in own_texts:
        match = re.search(r"我(?:今年|现在)?\s*(\d{1,2})\s*岁", text)
        if match:
            age = int(match.group(1))
            if 8 <= age <= 100:
                age_hits.append((f"{age} 岁", 0.95, message))
                continue
        match = re.search(r"我(?:是|出生于)?\s*((?:19|20)\d{2})\s*年(?:出生|生)?", text)
        if match:
            birth_year = int(match.group(1))
            estimated = current_year - birth_year
            if 8 <= estimated <= 100:
                age_hits.append((f"约 {estimated} 岁（{birth_year} 年出生）", 0.86, message))
                continue
        match = re.search(r"我(?:是)?\s*(\d{2})\s*后", text)
        if match:
            decade = int(match.group(1))
            if 50 <= decade <= 100:
                age_hits.append((f"{decade} 后", 0.72, message))
    if age_hits:
        attributes["age"] = _attribute(
            age_hits[0][0],
            age_hits[0][1],
            [_format_evidence(hit[2]) for hit in age_hits[:3]],
        )
    else:
        attributes["age"] = _missing(0.1)

    # Identity and occupation
    identity_hits: list[tuple[str, float, ChatMessage]] = []
    occupation_hits: list[tuple[str, float, ChatMessage]] = []
    role_pattern = re.compile(r"我(?:现在|目前|平时)?\s*(?:是|做|干|当|从事|在)\s*(?:一名|一个|个)?\s*([^，。！？!?\n]{1,24})")
    for message, text in own_texts:
        match = role_pattern.search(text)
        if not match:
            continue
        candidate = re.sub(r"^(?:一名|一个|个)", "", match.group(1).strip()).strip("的 ")
        if not candidate or len(candidate) > 20:
            continue
        role_mentioned = next((keyword for keyword in ROLE_KEYWORDS if keyword in candidate), None)
        if role_mentioned:
            occupation_hits.append((candidate, 0.86, message))
            if any(word in candidate for word in ("学生", "研究生", "硕士", "博士", "读研", "读博", "实习", "全职妈妈", "宝妈")):
                identity_hits.append((candidate, 0.8, message))
        elif re.search(r"(?:师|员|工|经理|主任|总监|老板|医生|老师)$", candidate):
            occupation_hits.append((candidate, 0.72, message))

    for message, text in own_texts:
        if "我" not in text:
            continue
        match = re.search(r"我(?:现在|目前)?(?:在|于)([^，。！？!?\n]{1,18})(?:上班|工作|实习|兼职)", text)
        if match and not occupation_hits:
            candidate = match.group(1).strip()
            if 1 <= len(candidate) <= 16:
                occupation_hits.append((f"{candidate} 上班 / 工作", 0.7, message))
        for keyword in ROLE_KEYWORDS:
            if keyword in text and not occupation_hits:
                snippet = re.sub(r"^我(?:现在|目前|是|在|做|干|当|从事|一名|一个|个|\s)+", "", text)
                occupation_hits.append((snippet[:24], 0.62, message))
                if keyword in {"学生", "研究生", "大学生", "本科生", "博士", "硕士", "宝妈", "全职妈妈", "上班族"}:
                    identity_hits.append((keyword, 0.62, message))
                break

    if identity_hits:
        attributes["identity"] = _attribute(
            identity_hits[0][0],
            identity_hits[0][1],
            [_format_evidence(hit[2]) for hit in identity_hits[:3]],
        )
    elif occupation_hits:
        attributes["identity"] = _attribute(
            occupation_hits[0][0],
            min(0.74, occupation_hits[0][1]),
            [_format_evidence(hit[2]) for hit in occupation_hits[:2]],
        )
    else:
        attributes["identity"] = _missing(0.15)

    if occupation_hits:
        values = _dedupe(hit[0] for hit in occupation_hits)
        attributes["occupation"] = _attribute(
            " / ".join(values[:3]),
            max(hit[1] for hit in occupation_hits),
            [_format_evidence(hit[2]) for hit in occupation_hits[:3]],
        )
    else:
        attributes["occupation"] = _missing(0.14)

    # Location
    location_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        match = re.search(r"我(?:现在|目前|一直)?(?:在|住在|生活在|来自|坐标)\s*([^，。！？!?\n]{2,18})", text)
        if match:
            candidate = re.sub(r"(?:工作|上班|生活|读书|上学|住|玩)$", "", match.group(1).strip()).strip()
            if (
                candidate in KNOWN_CITIES
                or any(candidate.startswith(city) for city in KNOWN_CITIES)
                or candidate.endswith(("市", "省", "区", "县", "镇", "村"))
                or any(candidate in city for city in KNOWN_CITIES)
            ):
                location_hits.append((candidate, 0.82, message))
                continue
        match = re.search(r"(?:老家在|我是)\s*([\u4e00-\u9fff]{2,8})\s*人", text)
        if match:
            location_hits.append((f"{match.group(1)}人", 0.82, message))
    if location_hits:
        values = _dedupe(hit[0] for hit in location_hits)
        attributes["location"] = _attribute(
            " / ".join(values[:2]),
            max(hit[1] for hit in location_hits),
            [_format_evidence(hit[2]) for hit in location_hits[:3]],
        )
    else:
        attributes["location"] = _missing(0.1)

    # Education
    education_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        if "我" not in text:
            continue
        match = re.search(r"我(?:在|读|毕业于|考上|是)?\s*([^，。！？!?\n]{0,16}(?:大学|学院|研究生|硕士|博士|本科|专科|高中|职高)[^，。！？!?\n]{0,6})", text)
        if match:
            candidate = match.group(1).strip(" 在是读的")
            if candidate:
                education_hits.append((candidate[:24], 0.82, message))
                continue
        match = re.search(r"我(?:学|读的?是)\s*([^，。！？!?\n]{1,14}专业)", text)
        if match:
            education_hits.append((match.group(1).strip(), 0.78, message))
    if education_hits:
        values = _dedupe(hit[0] for hit in education_hits)
        attributes["education"] = _attribute(
            " / ".join(values[:2]),
            max(hit[1] for hit in education_hits),
            [_format_evidence(hit[2]) for hit in education_hits[:3]],
        )
    else:
        attributes["education"] = _missing(0.1)

    # Family
    family_hits: list[tuple[str, float, ChatMessage]] = []
    relation_pattern = re.compile(
        r"我(?:的)?(爸妈|爸爸|妈妈|父母|爸|妈|哥哥|姐姐|弟弟|妹妹|老公|老婆|对象|男朋友|女朋友|儿子|女儿|孩子|爷爷|奶奶|外公|外婆|家里人|家人)"
    )
    household_pattern = re.compile(
        r"家里(?:还)?有(?:个|一个)?(哥哥|姐姐|弟弟|妹妹|孩子|老人)"
    )
    family_context_re = re.compile(r"(独生|家里有|和.{1,8}住|父母|单亲|离异|结婚了|有孩子|养了.{0,6}(?:猫|狗))")
    for message, text in own_texts:
        relations = relation_pattern.findall(text)
        relations.extend(household_pattern.findall(text))
        context = family_context_re.search(text)
        if relations:
            normalized_relations: list[str] = []
            for relation in relations:
                normalized_relations.extend(list(relation) if relation == "爸妈" else [relation])
            if any(item in {"爸", "妈", "父母"} for item in normalized_relations):
                normalized_relations = [item for item in normalized_relations if item not in {"爸", "妈"}]
                normalized_relations.insert(0, "父母")
            family_hits.append(("、".join(_dedupe(normalized_relations, 6)), 0.76, message))
        elif context and "我" in text:
            family_hits.append((context.group(1), 0.64, message))
    if family_hits:
        relations = _dedupe(
            item for hit in family_hits for item in hit[0].split("、") if item
        )
        attributes["family"] = _attribute(
            "提及：" + "、".join(relations[:6]),
            max(hit[1] for hit in family_hits),
            [_format_evidence(hit[2]) for hit in family_hits[:4]],
        )
    else:
        attributes["family"] = _missing(0.12)

    # Relationship status
    relationship_hits: list[tuple[str, float, ChatMessage]] = []
    relationship_patterns = (
        (r"(?:我|本人)(?:(?!你|他|她|朋友)[^。！？!?\n]){0,24}(?:现在|目前|还是)?(?:单身|未婚)", "单身 / 未婚", 0.88),
        (r"我(?:已经)?(?:已婚|结婚了|领证了)", "已婚", 0.9),
        (r"我(?:已经)?(?:离异|离婚了|离婚)", "离异", 0.9),
        (r"我(?:现在)?(?:有对象|有男朋友|有女朋友|在谈恋爱|谈恋爱了)", "有恋爱对象", 0.82),
        (r"我(?:刚刚|刚|已经)?(?:分手了|分手)", "刚分手 / 单身", 0.8),
        (r"我(?:没有|没)(?:对象|男朋友|女朋友)", "目前无恋爱对象", 0.78),
    )
    for message, text in own_texts:
        for pattern, value, confidence in relationship_patterns:
            if re.search(pattern, text):
                relationship_hits.append((value, confidence, message))
                break
    if relationship_hits:
        values = _dedupe(hit[0] for hit in relationship_hits)
        attributes["relationship"] = _attribute(
            " / ".join(values[:2]),
            max(hit[1] for hit in relationship_hits),
            [_format_evidence(hit[2]) for hit in relationship_hits[:3]],
        )
    else:
        attributes["relationship"] = _missing(0.12)

    # Sexual orientation: explicit self-identification only
    orientation_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        matched = False
        for pattern, value, confidence in SEXUAL_ORIENTATION_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                orientation_hits.append((value, confidence, message))
                matched = True
                break
        if matched or "我" not in text:
            continue
        ellipsis_patterns = (
            (r"(?:^|[，,；;])\s*(?:也)?(?:是|算是|属于|认同为)\s*(?:同性恋|男同性恋|女同性恋|男同|女同|gay|lesbian|les|拉拉)", "同性恋（本人自述）", 0.93),
            (r"(?:^|[，,；;])\s*(?:也)?(?:是|算是|属于)\s*(?:双性恋|双性|bi(?:sexual)?)", "双性恋（本人自述）", 0.93),
            (r"(?:^|[，,；;])\s*(?:也)?(?:是|算是|属于)\s*(?:无性恋|泛性恋|酷儿|queer|非二元)", "无性恋 / 泛性恋 / 酷儿（本人自述）", 0.9),
            (r"(?:^|[，,；;])\s*(?:也)?(?:是|算是|属于)\s*(?:异性恋|直男|直女)(?!接)", "异性恋（本人自述）", 0.92),
        )
        for pattern, value, confidence in ellipsis_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                orientation_hits.append((value, confidence, message))
                break
    if orientation_hits:
        values = _dedupe(hit[0] for hit in orientation_hits)
        attributes["sexual_orientation"] = _attribute(
            " / ".join(values[:2]),
            max(hit[1] for hit in orientation_hits),
            [_format_evidence(hit[2]) for hit in orientation_hits[:3]],
        )
    else:
        attributes["sexual_orientation"] = _missing(0.08)

    # Personality
    personality_hits: list[tuple[str, float, ChatMessage]] = []
    self_personality_pattern = re.compile(
        r"我(?:性格|脾气)?(?:比较|有点|挺|很|特别|属于|偏|是个|是)\s*([^，。！？!?\n]{1,20})"
    )
    for message, text in own_texts:
        match = self_personality_pattern.search(text)
        if match:
            candidate = match.group(1).strip()
            keyword = next((word for word in PERSONALITY_KEYWORDS if word in candidate), None)
            if keyword and not any(pronoun in candidate for pronoun in ("你", "他", "她")):
                personality_hits.append((keyword, 0.8, message))
                continue
        for keyword in PERSONALITY_KEYWORDS:
            if re.search(rf"我(?:是|算是|是个|比较|有点|挺|很|属于)?[^，。！？!?\n]{{0,6}}{re.escape(keyword)}", text):
                personality_hits.append((keyword, 0.72, message))
                break
    if personality_hits:
        values = _dedupe(hit[0] for hit in personality_hits)
        attributes["personality"] = _attribute(
            "、".join(values[:5]),
            max(hit[1] for hit in personality_hits),
            [_format_evidence(hit[2]) for hit in personality_hits[:4]],
        )
    else:
        attributes["personality"] = _missing(0.16)

    # Hobbies
    hobby_hits: list[tuple[str, float, ChatMessage]] = []
    hobby_pattern = re.compile(
        r"我(?:(?:平时|空闲时?|周末|最近|一般|偶尔|经常|每天|很|挺|比较)\s*)*(?:喜欢|爱|热爱|迷上了|在玩|在追|常玩|经常)\s*([^，。！？!?\n]{1,30})"
    )
    for message, text in own_texts:
        match = hobby_pattern.search(text)
        if match:
            candidate = match.group(1).strip(" 的")
            if candidate and not candidate.startswith(("你", "他", "她")) and "你" not in candidate[:4]:
                hobby_hits.append((candidate, 0.84, message))
        keyword = next((word for word in ACTIVITY_KEYWORDS if word in text), None)
        if keyword and re.search(r"(?:周末|平时|空闲|喜欢|经常|每天|下班|最近|在玩|在追|去)", text):
            if not any(keyword in hit[0] for hit in hobby_hits):
                hobby_hits.append((keyword, 0.58, message))
    if hobby_hits:
        values = _dedupe(hit[0] for hit in hobby_hits)
        attributes["hobbies"] = _attribute(
            "、".join(values[:6]),
            max(hit[1] for hit in hobby_hits),
            [_format_evidence(hit[2]) for hit in hobby_hits[:4]],
        )
    else:
        attributes["hobbies"] = _missing(0.14)

    # Lifestyle
    lifestyle_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        matched = [word for word in LIFESTYLE_KEYWORDS if word in text]
        if not matched:
            continue
        if "我" in text or re.search(r"(?:每天|经常|习惯|总是|平时|周末|最近)", text):
            lifestyle_hits.append(("、".join(_dedupe(matched, 4)), 0.68, message))
    if lifestyle_hits:
        values = _dedupe(
            item for hit in lifestyle_hits for item in hit[0].split("、") if item
        )
        attributes["lifestyle"] = _attribute(
            "、".join(values[:8]),
            max(hit[1] for hit in lifestyle_hits),
            [_format_evidence(hit[2]) for hit in lifestyle_hits[:4]],
        )
    else:
        attributes["lifestyle"] = _missing(0.14)

    # Values
    value_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        if "我" not in text or not re.search(r"(?:觉得|认为|希望|看重|最看重|相信|讨厌|受不了|开心就好|无所谓)", text):
            continue
        matched = [word for word in VALUE_KEYWORDS if word in text]
        if matched:
            value_hits.append(("、".join(_dedupe(matched, 4)), 0.62, message))
    if value_hits:
        values = _dedupe(item for hit in value_hits for item in hit[0].split("、") if item)
        attributes["values"] = _attribute(
            "、".join(values[:6]),
            max(hit[1] for hit in value_hits),
            [_format_evidence(hit[2]) for hit in value_hits[:4]],
        )
    else:
        attributes["values"] = _missing(0.14)

    # Routine (explicit + time statistics)
    explicit_routine = [
        (message, text)
        for message, text in own_texts
        if TIMESTAMP_EXPLICIT_RE.search(text)
    ]
    timestamps = [parse_timestamp(message.timestamp) for message in own]
    timestamps = [item for item in timestamps if item is not None]
    hour_counts = Counter(item.hour for item in timestamps)
    routine_parts: list[str] = []
    routine_evidence: list[str] = []
    if hour_counts:
        top_hours = sorted(hour_counts, key=lambda hour: (-hour_counts[hour], hour))[:3]
        routine_parts.append(
            "消息活跃高峰 " + "、".join(f"{hour:02d}:00" for hour in sorted(top_hours))
        )
        routine_parts.append(_period_label(top_hours[0]))
        night_count = sum(count for hour, count in hour_counts.items() if hour <= 5 or hour >= 23)
        if timestamps and night_count / len(timestamps) >= 0.18:
            routine_parts.append("深夜消息占比较高，倾向晚睡")
    for message, text in explicit_routine[:3]:
        for clause in re.split(r"[。！？!?\n]", text):
            clean_clause = clause.strip()
            if (
                clean_clause
                and "你" not in clean_clause
                and TIMESTAMP_EXPLICIT_RE.search(clean_clause)
            ):
                routine_parts.append(clean_clause[:36])
                routine_evidence.append(_format_evidence(message))
                break
    if routine_parts:
        routine_conf = 0.7 if hour_counts else 0.5
        if explicit_routine:
            routine_conf = 0.74
        attributes["routine"] = _attribute(
            "；".join(_dedupe(routine_parts, 4)),
            routine_conf,
            _dedupe([_format_evidence(message) for message, _ in explicit_routine[:3]] + routine_evidence, 3),
        )
    else:
        attributes["routine"] = _missing(0.12)

    # Social style from style + explicit statements
    social_hits: list[tuple[str, float, ChatMessage]] = []
    for message, text in own_texts:
        for keyword, label in (
            ("社恐", "自述偏社恐"),
            ("社牛", "自述偏社牛"),
            ("慢热", "自述慢热"),
            ("话少", "自述话少"),
            ("话多", "自述话多"),
            ("不喜欢社交", "自述不喜欢社交"),
            ("喜欢独处", "自述喜欢独处"),
        ):
            if re.search(rf"我[^，。！？!?\n]{{0,6}}{re.escape(keyword)}", text):
                social_hits.append((label, 0.78, message))
                break
    if social_hits:
        attributes["social_style"] = _attribute(
            "；".join(_dedupe(hit[0] for hit in social_hits)),
            max(hit[1] for hit in social_hits),
            [_format_evidence(hit[2]) for hit in social_hits[:3]],
        )
    else:
        # Filled later by analyze_speaker after speech statistics are available.
        attributes["social_style"] = _missing(0.18)

    for key in ATTRIBUTE_LABELS:
        attributes.setdefault(key, _missing(0.1))

    return attributes, name_value


def _period_label(hour: int) -> str:
    if 0 <= hour < 6:
        return "活跃时段偏凌晨"
    if 6 <= hour < 12:
        return "活跃时段偏上午"
    if 12 <= hour < 18:
        return "活跃时段偏下午"
    return "活跃时段偏晚间"


def _message_char_length(message: ChatMessage) -> int:
    cleaned = _clean_text_for_analysis(message.content)
    cleaned = UNICODE_EMOJI_RE.sub("", cleaned)
    cleaned = RARE_FACE_RE.sub("", cleaned)
    return len(re.sub(r"\s+", "", cleaned))


def _extract_unicode_emojis(text: str) -> list[str]:
    return [match.group(0).replace("\ufe0f", "") for match in UNICODE_EMOJI_RE.finditer(text)]


def _extract_bracket_faces(text: str) -> list[str]:
    tokens = BRACKET_TOKEN_RE.findall(text)
    faces: list[str] = []
    for token in tokens:
        lower = token.lower()
        if lower in MEDIA_PLACEHOLDERS or lower in STICKER_PLACEHOLDERS:
            continue
        if token.startswith("CQ:"):
            continue
        faces.append(f"[{token}]")
    return faces


def _extract_ngrams(own_messages: list[ChatMessage]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for message in own_messages:
        text = _clean_text_for_analysis(message.content)
        for run in re.findall(r"[\u4e00-\u9fff]{2,40}", text):
            for size in (2, 3, 4):
                if len(run) < size:
                    continue
                for index in range(len(run) - size + 1):
                    gram = run[index : index + size]
                    if gram in COMMON_STOP_PHRASES:
                        continue
                    counts[gram] += 1
        for word in re.findall(r"[A-Za-z]{3,16}", text):
            lower = word.lower()
            if lower not in {"the", "and", "you", "that", "this", "with", "have", "for", "not"}:
                counts[word] += 1
    return counts


def _select_catchphrases(own_messages: list[ChatMessage]) -> list[dict[str, Any]]:
    exact_counts: Counter[str] = Counter()
    for message in own_messages:
        text = _clean_text_for_analysis(message.content)
        if 2 <= len(text) <= 16 and not UNICODE_EMOJI_RE.search(text):
            if not text.startswith(("http://", "https://")):
                exact_counts[text] += 1

    candidates: list[tuple[str, int, int]] = []
    discourse_words = (
        "笑死",
        "无语",
        "绝了",
        "好家伙",
        "确实",
        "不是",
        "啊这",
        "真的",
        "好好好",
        "离谱",
        "服了",
        "救命",
        "离谱",
        "可以可以",
        "没问题",
        "收到",
        "好嘞",
        "行吧",
        "算了",
        "随便",
        "都行",
        "哈哈哈哈",
        "哈哈哈",
        "hhh",
        "2333",
        "晚安",
        "早安",
    )
    for phrase, count in exact_counts.items():
        if count >= 2:
            candidates.append((phrase, count, 100 + len(phrase)))
    for word in discourse_words:
        count = sum(
            1
            for message in own_messages
            if word in _clean_text_for_analysis(message.content)
        )
        if count >= 2:
            candidates.append((word, count, 80 + len(word)))
    candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))
    deduped: list[dict[str, Any]] = []
    seen: list[str] = []
    for phrase, count, _ in candidates:
        if phrase in seen or any(phrase in existing and phrase != existing for existing in seen):
            continue
        seen.append(phrase)
        deduped.append({"text": phrase, "count": count})
        if len(deduped) >= 8:
            break
    return deduped


def _select_vocabulary(own_messages: list[ChatMessage], catchphrases: list[dict[str, Any]]) -> list[str]:
    ngrams = _extract_ngrams(own_messages)
    excluded = {item["text"] for item in catchphrases}
    words: list[str] = []
    for gram, count in ngrams.most_common(80):
        if count < 3 or len(gram) < 2:
            continue
        if any(gram in existing or existing in gram for existing in excluded | set(words)):
            continue
        words.append(gram)
        if len(words) >= 8:
            break
    return words


def analyze_speech_style(own_messages: list[ChatMessage]) -> dict[str, Any]:
    total = max(1, len(own_messages))
    lengths = [_message_char_length(message) for message in own_messages]
    non_empty_lengths = [length for length in lengths if length > 0]
    avg_length = statistics.mean(non_empty_lengths) if non_empty_lengths else 0.0
    median_length = statistics.median(non_empty_lengths) if non_empty_lengths else 0.0
    short_ratio = sum(1 for length in non_empty_lengths if length <= 12) / max(1, len(non_empty_lengths))
    long_ratio = sum(1 for length in non_empty_lengths if length >= 30) / max(1, len(non_empty_lengths))

    joined = "\n".join(_clean_text_for_analysis(message.content) for message in own_messages)
    punctuation = {
        "exclamation": joined.count("!") + joined.count("！"),
        "question": joined.count("?") + joined.count("？"),
        "ellipsis": joined.count("…") + joined.count("..."),
        "tilde": joined.count("~") + joined.count("～"),
        "comma": joined.count(",") + joined.count("，"),
        "period": joined.count("。"),
    }
    punctuation_rates = {
        name: count / total for name, count in punctuation.items()
    }

    laugh_matches = LAUGH_RE.findall(joined)
    laugh_counter: Counter[str] = Counter()
    for match in laugh_matches:
        normalized = "哈哈哈" if match.startswith("哈") else "hhh" if match.lower().startswith("h") else "2333" if match.startswith("2") else match
        laugh_counter[normalized] += 1
    laughing_style = [
        f"{phrase} × {count}" for phrase, count in laugh_counter.most_common(4)
    ]

    particle_count = len(PARTICLE_RE.findall(joined))
    particle_rate = particle_count / total
    politeness = sum(joined.count(word) for word in ("谢谢", "请", "您", "麻烦了", "不好意思"))
    rough = sum(joined.count(word) for word in ("卧槽", "我靠", "靠", "妈的", "傻逼", "牛逼", "老子", "滚"))
    english_chars = len(re.findall(r"[A-Za-z]", joined))
    total_chars = len(re.sub(r"\s+", "", joined))
    english_ratio = english_chars / max(1, total_chars)

    emoji_counter: Counter[str] = Counter()
    emoji_message_count = 0
    for message in own_messages:
        text = _clean_text_for_analysis(message.content)
        emojis = _extract_unicode_emojis(text) + _extract_bracket_faces(text)
        emojis += KAOMOJI_RE.findall(text)
        if emojis:
            emoji_message_count += 1
            emoji_counter.update(emojis)
    emoji_rate = emoji_message_count / total * 100

    sticker_messages = [
        message
        for message in own_messages
        if message.message_type == "sticker" or message.sticker
    ]
    sticker_counter: Counter[str] = Counter()
    for message in sticker_messages:
        label = message.sticker or "[动画表情]"
        sticker_counter[label] += 1
    sticker_rate = len(sticker_messages) / total * 100
    image_count = sum(
        1
        for message in own_messages
        if "[图片]" in message.content or "[照片]" in message.content
    )

    catchphrases = _select_catchphrases(own_messages)
    vocabulary = _select_vocabulary(own_messages, catchphrases)
    sentence_patterns: list[str] = []
    if short_ratio >= 0.55:
        sentence_patterns.append(f"日常以短句为主（约 {short_ratio:.0%} 的消息不超过 12 字），但兴奋、认真解释或情绪强时可以明显写长")
    elif long_ratio >= 0.35:
        sentence_patterns.append(f"经常展开长句说明（约 {long_ratio:.0%} 的消息超过 30 字），不是每轮都限制在平均值")
    else:
        sentence_patterns.append(f"长短句混合，平均每条约 {avg_length:.1f} 字（只是平时基线，不是每轮上限）")
    multiline_ratio = sum(1 for message in own_messages if "\n" in message.content) / total
    if multiline_ratio >= 0.08:
        sentence_patterns.append("习惯用换行补充说明")
    if english_ratio >= 0.08:
        sentence_patterns.append("中文为主，夹杂英文词句")
    if particle_rate >= 0.18:
        sentence_patterns.append("句末语气词较多（啊/吧/呢/啦/嘛）")

    punctuation_habits: list[str] = []
    if punctuation_rates["ellipsis"] >= 0.12:
        punctuation_habits.append("常用省略号，留白或拖长语气")
    if punctuation_rates["exclamation"] >= 0.15:
        punctuation_habits.append("感叹号较多，情绪表达外放")
    if punctuation_rates["question"] >= 0.15:
        punctuation_habits.append("常用问句推进对话")
    if punctuation_rates["tilde"] >= 0.08:
        punctuation_habits.append("常用波浪号软化语气")
    raw_texts = [_clean_text_for_analysis(message.content) for message in own_messages]
    no_end_punct = sum(
        1 for text in raw_texts if text and not re.search(r"[。！？!?.…~～]$", text)
    )
    if no_end_punct / total >= 0.55:
        punctuation_habits.append("多数消息句末不加标点，偏即时聊天感")
    if not punctuation_habits:
        punctuation_habits.append("标点使用节制，主要依靠短句和分行表达")

    tone_tags: list[str] = []
    if len(laugh_matches) >= 2 or any(word in joined for word in ("笑死", "离谱", "绝了", "好家伙")):
        tone_tags.append("幽默/爱调侃")
    if rough >= 2 or any(word in joined for word in ("无语", "服了", "离谱", "不是吧")):
        tone_tags.append("直接/爱吐槽")
    if punctuation_rates["exclamation"] >= 0.12 or emoji_rate >= 12:
        tone_tags.append("情绪外放")
    if particle_rate >= 0.2 and punctuation_rates["exclamation"] < 0.15:
        tone_tags.append("语气柔和")
    if avg_length <= 12:
        tone_tags.append("简洁直接")
    elif avg_length >= 26:
        tone_tags.append("表达细致")
    if politeness >= 3:
        tone_tags.append("礼貌克制")
    if not tone_tags:
        tone_tags.append("口语自然")
    tone_tags = _dedupe(tone_tags, 5)

    summary_parts = [
        f"平时平均每条约 {avg_length:.1f} 字，会随情绪和话题变化" if avg_length else "以短消息为主",
        "、".join(tone_tags[:3]),
    ]
    if laugh_counter:
        summary_parts.append("常用笑声：" + "、".join(laughing_style[:2]))
    if emoji_counter:
        summary_parts.append("常用表情：" + " ".join(emoji for emoji, _ in emoji_counter.most_common(3)))
    if sticker_messages:
        summary_parts.append(f"表情包消息占比 {sticker_rate:.1f}%")

    emoji_summary = (
        f"约 {emoji_rate:.1f}% 的消息包含 Emoji / 字符表情"
        if emoji_counter
        else "聊天中几乎不使用 Emoji / 字符表情"
    )
    sticker_summary = (
        f"约 {sticker_rate:.1f}% 的消息为表情包/动画表情，共 {len(sticker_messages)} 条"
        if sticker_messages
        else "聊天中较少使用表情包/动画表情"
    )
    if image_count:
        sticker_summary += f"；另有 {image_count} 条图片消息"

    example_quotes = _select_examples(own_messages, catchphrases, emoji_counter)
    return {
        "summary": "；".join(summary_parts),
        "tone_tags": tone_tags,
        "catchphrases": catchphrases,
        "sentence_patterns": _dedupe(sentence_patterns, 5),
        "punctuation_habits": _dedupe(punctuation_habits, 5),
        "laughing_style": laughing_style,
        "vocabulary": vocabulary,
        "example_quotes": example_quotes,
        "emoji_usage": {
            "rate": round(emoji_rate, 1),
            "favorites": [{"text": emoji, "count": count} for emoji, count in emoji_counter.most_common(8)],
            "summary": emoji_summary,
        },
        "sticker_habit": {
            "rate": round(sticker_rate, 1),
            "count": len(sticker_messages),
            "favorites": [{"text": text, "count": count} for text, count in sticker_counter.most_common(6)],
            "triggers": _sticker_triggers(own_messages, sticker_messages),
            "summary": sticker_summary,
        },
        "_metrics": {
            "avg_chars": round(avg_length, 1),
            "median_chars": round(float(median_length), 1),
            "short_message_ratio": round(short_ratio, 2),
            "long_message_ratio": round(long_ratio, 2),
            "particle_rate": round(particle_rate, 2),
            "emoji_message_count": emoji_message_count,
            "sticker_message_count": len(sticker_messages),
            "punctuation": punctuation,
        },
    }


def _sticker_triggers(own_messages: list[ChatMessage], sticker_messages: list[ChatMessage]) -> list[str]:
    if not sticker_messages:
        return []
    triggers: list[str] = []
    sticker_indices = {message.index for message in sticker_messages}
    previous_text = [
        own_messages[index - 1].content
        for index in range(1, len(own_messages))
        if own_messages[index].index in sticker_indices
    ]
    if previous_text:
        triggers.append("常在文字回复后追加表情包补充情绪")
    if any(message.timestamp for message in sticker_messages):
        triggers.append("表情包分布在日常对话各时段，属于习惯性表达")
    if len(sticker_messages) / max(1, len(own_messages)) >= 0.12:
        triggers.append("表情包使用频率较高，可作为重要语气信号")
    return triggers or ["在需要强调情绪或回应时使用"]


def _select_examples(
    own_messages: list[ChatMessage],
    catchphrases: list[dict[str, Any]],
    emoji_counter: Counter[str],
) -> list[str]:
    scores: list[tuple[int, int, str]] = []
    catch_texts = {item["text"] for item in catchphrases}
    disclosure_re = re.compile(r"(?:我是|我叫|我喜欢|我平时|我在|我觉得|我性格|我今年|我住|我老家)")
    for position, message in enumerate(own_messages):
        text = re.sub(r"\s+", " ", message.content).strip()
        if len(text) < 3 or len(text) > 100:
            continue
        score = 0
        if disclosure_re.search(text):
            score += 5
        if text in catch_texts:
            score += 4
        if UNICODE_EMOJI_RE.search(text) or _extract_bracket_faces(text):
            score += 2
        if message.message_type == "sticker":
            score -= 2
        if 8 <= len(text) <= 50:
            score += 2
        scores.append((score, -position, text))
    scores.sort(reverse=True)
    selected: list[str] = []
    for _, _, text in scores:
        if text not in selected:
            selected.append(text)
        if len(selected) >= 8:
            break
    if not selected:
        selected = [
            re.sub(r"\s+", " ", message.content).strip()
            for message in own_messages
            if message.content.strip()
        ][:5]
    return selected


PLAN_MARKER_RE = re.compile(
    r"(?:明天|后天|周末|下周|下个月|今晚|改天|下次|待会|一会儿|马上|等会|放假|生日|纪念日|跨年|过年)"
)
PAST_EVENT_RE = re.compile(
    r"(?:昨天|昨晚|前天|上次|那次|之前|刚才|刚刚|那天|上周|上个月|今天|今晚).{0,18}"
    r"(?:去|来|看|吃|喝|玩|逛|爬|旅行|旅游|见面|聚|电影|火锅|咖啡|健身|跑步|游戏|加班|熬夜|通宵|做饭|上班|下班|买|睡|聊|约|过生日)"
)
EVENT_ACTION_RE = re.compile(
    r"(?:一起|约|去|来|看|吃|喝|玩|逛|爬|旅行|旅游|见面|聚|电影|火锅|咖啡|健身|跑步|游戏|做饭|睡|过生日)"
)
EXPLICIT_PLAN_RE = re.compile(
    r"(?:一起|约好|约了|约你|要不要|去不去|下次|改天|陪你|带你|等你|见面|聚一下|来我家|来我这|周末去|明天去)"
)
EVENT_HABIT_RE = re.compile(r"(?:平时|一般|通常|经常|总是|习惯|喜欢)")
PREFERENCE_RE = re.compile(
    r"(?:我[^，。！？!?\n]{0,8}(?:喜欢|爱|偏爱|讨厌|不喜欢|受不了|习惯|看重|在意|希望|不想|更愿意)|"
    r"我(?:平时|一般|每天|周末)[^，。！？!?\n]{0,16}(?:会|做饭|喝|吃|睡|起|运动|咖啡|茶|健身|跑步|打游戏|看电影|熬夜|宅)|"
    r"(?:平时|周末|每天|一般|习惯)[^，。！？!?\n]{0,12}(?:做饭|喝|吃|睡|起|运动|咖啡|茶|健身|跑步|打游戏|看电影|熬夜|宅)|"
    r"我觉得[^，。！？!?\n]{0,24}(?:重要|看重|在意|喜欢|讨厌))"
)
PROMISE_RE = re.compile(
    r"(?:下次一定|下次(?:我|再|请|约|带)|改天(?:一起|我|再|请|约)|以后(?:我|会|再)|回头(?:请|约|一起)|"
    r"到时候|约好|答应|保证|说好了|就这样定|一定(?:会|要|去|早点|记得|不)|"
    r"(?:明天|周末|下周|今晚).{0,4}(?:见|一起)|记得|别忘了|等你)"
)
OTHER_PROMISE_RE = re.compile(r"(?:下次|改天|约好|答应|保证|等你|记得)")
JOKE_RE = re.compile(
    r"(?:笑死|不然呢|直球|充电|又被你|吐槽|调侃|绝了|离谱|服了|你真(?:是|会)|不是宅)"
)
OTHER_FACT_RE = re.compile(
    r"(?:^|[，。！？!?\s])(?:我(?:叫|是|住|在|今年|老家|平时|喜欢|毕业于|爸妈|父母|家里|目前|周末|每天|一般|做|当|干|学)|本人(?:是|叫|住))"
)
DYNAMIC_FACT_RE = re.compile(
    r"(?:今天|昨天|昨晚|刚刚|刚才|最近|目前|现在|正在|打算|准备|刚醒|睡不着|出差|旅游)"
)

EMOTION_PEAK_THRESHOLD = 0.46
RECENT_RECORD_LIMIT = 10

MEMORY_KIND_LABELS = {
    "event": "共同经历",
    "fact": "人物事实",
    "preference": "偏好习惯",
    "promise": "约定承诺",
    "joke": "内部梗",
    "emotional": "情绪记忆",
    "recent": "最近记录",
    "manual": "手动补充",
}

MEMORY_KIND_IMPORTANCE = {
    "event": 0.72,
    "fact": 0.6,
    "preference": 0.55,
    "promise": 0.72,
    "joke": 0.48,
    "emotional": 0.64,
    "recent": 0.46,
    "manual": 0.62,
}


def memory_retention(age_days: Optional[int], importance: float, emotion_score: float) -> float:
    """Ebbinghaus 风格的简化遗忘曲线：越久远越模糊，高情绪/高重要度更难忘。"""
    if age_days is None:
        return 0.42
    safe_age = max(0, int(age_days))
    safe_importance = max(0.0, min(1.0, float(importance or 0.0)))
    safe_emotion = max(0.0, min(1.0, float(emotion_score or 0.0)))
    half_life_days = 35.0 + safe_emotion * 35.0 + safe_importance * 30.0
    retention = math.exp(-safe_age / half_life_days)
    return round(max(0.02, min(1.0, retention)), 2)


def memory_clarity(retention: float) -> str:
    if retention >= 0.7:
        return "清晰"
    if retention >= 0.38:
        return "模糊"
    return "很模糊"


def relative_time_label(age_days: Optional[int], has_timestamp: bool = True) -> str:
    if not has_timestamp or age_days is None:
        return "时间未记录"
    age = max(0, int(age_days))
    if age == 0:
        return "今天"
    if age == 1:
        return "昨天"
    if age < 7:
        return f"{age} 天前"
    if age < 30:
        return f"约 {max(1, round(age / 7))} 周前"
    if age < 365:
        return f"约 {max(1, round(age / 30))} 个月前"
    years = age / 365.0
    if years < 2:
        return "约 1 年前"
    return f"约 {round(years, 1)} 年前"


def _stable_memory_id(kind: str, title: str, timestamp: str, summary: str) -> str:
    raw = f"{kind}|{title}|{timestamp}|{summary[:80]}".encode("utf-8")
    return f"{kind}-{hashlib.sha1(raw).hexdigest()[:10]}"


def _plain_memory_text(value: Any) -> str:
    text = _clean_string(value)
    text = re.sub(r"^[^：:]{1,14}[：:]", "", text)
    text = re.sub(r"[「」“”\"'《》]", "", text)
    return re.sub(r"\s+", "", text)


def _latest_message_datetime(messages: list[ChatMessage]) -> Optional[datetime]:
    values = [parse_timestamp(message.timestamp) for message in messages if message.timestamp]
    values = [item for item in values if item is not None]
    return max(values) if values else None


def _age_days_for_timestamp(
    timestamp: str,
    reference_time: Optional[datetime],
) -> tuple[Optional[int], Optional[datetime]]:
    parsed = parse_timestamp(timestamp) if timestamp else None
    if parsed is None or reference_time is None:
        return None, parsed
    return max(0, (reference_time - parsed).days), parsed


def _normalize_timestamp_text(value: Any) -> str:
    parsed = parse_timestamp(value)
    if parsed is not None:
        if parsed.hour == 0 and parsed.minute == 0 and parsed.second == 0:
            return parsed.strftime("%Y-%m-%d")
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    return _clean_string(value)


def _memory_point(
    *,
    kind: str,
    title: str,
    summary: str,
    timestamp: str,
    reference_time: Optional[datetime],
    participants: list[str],
    evidence: list[str],
    importance: Optional[float] = None,
    emotion: Optional[tuple[str, float]] = None,
    is_recent: Optional[bool] = None,
    source_index: Optional[int] = None,
    last_index: int = 0,
) -> dict[str, Any]:
    clean_title = _shorten_text(title, 42)
    clean_summary = _shorten_text(summary, 240)
    normalized_ts = _normalize_timestamp_text(timestamp)
    age_days, parsed_dt = _age_days_for_timestamp(normalized_ts, reference_time)
    has_timestamp = parsed_dt is not None
    emotion_label, emotion_score = emotion or detect_emotion(clean_summary or clean_title)
    kind_importance = MEMORY_KIND_IMPORTANCE.get(kind, 0.55)
    importance_value = max(0.0, min(1.0, float(importance if importance is not None else kind_importance)))
    if kind == "emotional":
        importance_value = min(1.0, max(importance_value, 0.48 + emotion_score * 0.4))
    retention = memory_retention(age_days, importance_value, emotion_score)
    recent = age_days <= 7 if has_timestamp and age_days is not None else False
    if is_recent is not None:
        recent = is_recent
    elif not has_timestamp and source_index is not None:
        recent = source_index >= max(0, last_index - RECENT_RECORD_LIMIT + 1)
    return {
        "id": _stable_memory_id(kind, clean_title, normalized_ts, clean_summary),
        "type": kind,
        "type_label": MEMORY_KIND_LABELS.get(kind, "记忆"),
        "title": clean_title,
        "summary": clean_summary,
        "timestamp": normalized_ts,
        "date": parsed_dt.strftime("%Y-%m-%d") if parsed_dt else normalized_ts[:10],
        "age_days": age_days,
        "relative_time": relative_time_label(age_days, has_timestamp),
        "emotion": emotion_label,
        "emotion_score": emotion_score,
        "importance": round(importance_value, 2),
        "retention": retention,
        "memory_clarity": memory_clarity(retention),
        "is_recent": recent,
        "is_emotional_peak": emotion_score >= EMOTION_PEAK_THRESHOLD,
        "participants": _dedupe(participants, 8),
        "evidence": _dedupe(evidence, 4),
    }


def make_memory_point(**kwargs: Any) -> dict[str, Any]:
    return _memory_point(**kwargs)


def _find_source_message(
    messages: list[ChatMessage],
    text: str,
    *,
    prefer_speaker: Optional[str] = None,
) -> Optional[ChatMessage]:
    clean = _clean_string(text)
    if not clean:
        return None
    candidates: list[str] = []
    for quoted in re.findall(r"[「“](.+?)[」”]", clean):
        if len(quoted) >= 2:
            candidates.append(quoted)
    for prefix in ("近况：", "人物事实：", "关于对方：", "偏好与习惯：", "约定与承诺：", "内部梗与玩笑："):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    if "：" in clean:
        tail = clean.split("：", 1)[1].strip()
        if tail:
            candidates.append(tail)
    candidates.append(clean)

    ordered = list(reversed(messages))
    if prefer_speaker:
        ordered.sort(key=lambda message: 0 if message.speaker == prefer_speaker else 1)
    for candidate in candidates:
        probe = re.sub(r"\s+", "", candidate)
        if len(probe) < 3:
            continue
        for length in (min(24, len(probe)), min(14, len(probe)), min(8, len(probe))):
            if length < 3:
                continue
            needle = probe[:length]
            for message in ordered:
                content = re.sub(r"\s+", "", _clean_text_for_analysis(message.content))
                if needle and needle in content:
                    return message
    return None


def _recent_records(
    messages: list[ChatMessage],
    reference_time: Optional[datetime],
) -> list[dict[str, Any]]:
    indexed = list(enumerate(messages))
    non_empty = [
        (position, message)
        for position, message in indexed
        if _clean_string(message.content)
    ]
    recent = non_empty[-RECENT_RECORD_LIMIT:]
    records: list[dict[str, Any]] = []
    for position, message in reversed(recent):
        content = _shorten_text(_clean_string(message.content), 220)
        timestamp = _normalize_timestamp_text(message.timestamp or "")
        age_days, parsed_dt = _age_days_for_timestamp(timestamp, reference_time)
        emotion_label, emotion_score = detect_emotion(content)
        records.append(
            {
                "id": _stable_memory_id("recent", content[:24], timestamp, content),
                "index": message.index if message.index else position + 1,
                "speaker": message.speaker,
                "content": content,
                "timestamp": timestamp,
                "date": parsed_dt.strftime("%Y-%m-%d") if parsed_dt else timestamp[:10],
                "age_days": age_days,
                "relative_time": relative_time_label(age_days, parsed_dt is not None),
                "message_type": message.message_type,
                "emotion": emotion_label,
                "emotion_score": emotion_score,
                "is_emotional": emotion_score >= EMOTION_PEAK_THRESHOLD,
            }
        )
    return records


def _emotion_point_from_message(
    message: ChatMessage,
    reference_time: Optional[datetime],
    last_index: int,
) -> dict[str, Any]:
    text = _shorten_text(_clean_string(message.content), 220)
    timestamp = _normalize_timestamp_text(message.timestamp or "")
    emotion = detect_emotion(text)
    age_days, _ = _age_days_for_timestamp(timestamp, reference_time)
    is_recent = age_days <= 7 if age_days is not None else message.index >= max(1, last_index - RECENT_RECORD_LIMIT + 1)
    point = _memory_point(
        kind="emotional",
        title=text[:30],
        summary=text,
        timestamp=timestamp,
        reference_time=reference_time,
        participants=[message.speaker],
        evidence=[f"{message.speaker}：{text[:100]}"],
        importance=0.5 + emotion[1] * 0.38,
        emotion=emotion,
        is_recent=is_recent,
        source_index=message.index,
        last_index=last_index,
    )
    return point


def _summarize_emotions(
    emotional_peaks: list[dict[str, Any]],
    recent_records: list[dict[str, Any]],
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for point in emotional_peaks:
        label = str(point.get("emotion") or "平稳")
        if label not in {"平静", "平稳"}:
            counts[label] += 1
    scores = [float(item.get("emotion_score") or 0.0) for item in emotional_peaks]
    recent_scores = [float(item.get("emotion_score") or 0.0) for item in recent_records]
    return {
        "counts": dict(counts),
        "peak_count": len(emotional_peaks),
        "average_score": round(statistics.mean(scores), 2) if scores else 0.0,
        "max_score": round(max(scores), 2) if scores else 0.0,
        "recent_emotional_count": sum(
            1 for item in recent_records if item.get("is_emotional")
        ),
        "recent_average_score": round(statistics.mean(recent_scores), 2)
        if recent_scores
        else 0.0,
    }


def _summarize_timeline(
    timeline: list[dict[str, Any]],
    emotional_peaks: list[dict[str, Any]],
    recent_records: list[dict[str, Any]],
    messages: list[ChatMessage],
    reference_time: Optional[datetime],
    hierarchy: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    datetimes = [
        parsed
        for parsed in (parse_timestamp(message.timestamp) for message in messages if message.timestamp)
        if parsed is not None
    ]
    datetimes.extend(
        parsed
        for parsed in (
            parse_timestamp(str(point.get("timestamp") or point.get("date") or ""))
            for point in timeline
            if point.get("timestamp") or point.get("date")
        )
        if parsed is not None
    )
    retentions = [float(item.get("retention") or 0.0) for item in timeline]
    result = {
        "total_points": len(timeline),
        "emotional_peak_count": len(emotional_peaks),
        "recent_record_count": len(recent_records),
        "recent_memory_count": sum(1 for item in timeline if item.get("is_recent")),
        "first_impression_count": len((hierarchy or {}).get("first_impressions", [])),
        "weekly_summary_count": len((hierarchy or {}).get("weekly", [])),
        "monthly_summary_count": len((hierarchy or {}).get("monthly", [])),
        "earliest_at": min(datetimes).strftime("%Y-%m-%d %H:%M:%S") if datetimes else None,
        "latest_at": max(datetimes).strftime("%Y-%m-%d %H:%M:%S") if datetimes else None,
        "reference_at": reference_time.strftime("%Y-%m-%d %H:%M:%S")
        if reference_time is not None
        else None,
        "today": datetime.now().strftime("%Y-%m-%d"),
        "average_retention": round(statistics.mean(retentions), 2) if retentions else 0.0,
    }
    daily = (hierarchy or {}).get("daily", [])
    if daily:
        hottest = max(
            daily,
            key=lambda item: (
                float(item.get("emotion_score") or 0.0),
                float(item.get("memory_worthiness") or 0.0),
            ),
        )
        result["hottest_day"] = hottest.get("date")
        result["hottest_day_level"] = hottest.get("emotion_level")
    return result


def emotion_scale(score: Any) -> tuple[str, int]:
    value = max(0.0, min(1.0, float(score or 0.0)))
    if value >= 0.76:
        return "强烈", 5
    if value >= 0.58:
        return "明显", 4
    if value >= 0.40:
        return "有波动", 3
    if value >= 0.24:
        return "轻微", 2
    return "平稳", 1


def importance_scale(score: Any) -> tuple[str, int]:
    value = max(0.0, min(1.0, float(score or 0.0)))
    if value >= 0.82:
        return "关键", 5
    if value >= 0.64:
        return "高", 4
    if value >= 0.44:
        return "中", 3
    if value >= 0.26:
        return "偏低", 2
    return "低", 1


def _date_key(value: Any) -> str:
    parsed = parse_timestamp(str(value or "")) if value else None
    return parsed.strftime("%Y-%m-%d") if parsed is not None else ""


def _week_meta(date_text: str) -> tuple[str, str, str]:
    parsed = parse_timestamp(date_text)
    if parsed is None:
        return "", date_text, date_text
    iso = parsed.isocalendar()
    monday = parsed - timedelta(days=parsed.weekday())
    sunday = monday + timedelta(days=6)
    return (
        f"{iso.year}-W{iso.week:02d}",
        monday.strftime("%Y-%m-%d"),
        sunday.strftime("%Y-%m-%d"),
    )


def _month_meta(date_text: str) -> tuple[str, str, str]:
    parsed = parse_timestamp(date_text)
    if parsed is None:
        return date_text[:7], date_text, date_text
    start = parsed.replace(day=1)
    if parsed.month == 12:
        end = datetime(parsed.year + 1, 1, 1) - timedelta(days=1)
    else:
        end = datetime(parsed.year, parsed.month + 1, 1) - timedelta(days=1)
    return parsed.strftime("%Y-%m"), start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def _point_rank(point: dict[str, Any]) -> float:
    type_bonus = {
        "event": 0.10,
        "promise": 0.09,
        "manual": 0.08,
        "emotional": 0.04,
        "fact": 0.03,
        "preference": 0.02,
        "joke": 0.0,
    }
    return (
        float(point.get("importance") or 0.0) * 0.62
        + float(point.get("emotion_score") or 0.0) * 0.30
        + type_bonus.get(str(point.get("type") or ""), 0.0)
    )


def _compact_event(point: Optional[dict[str, Any]], date_text: str, fallback: str = "") -> Optional[dict[str, Any]]:
    if not isinstance(point, dict):
        return None
    title = _shorten_text(point.get("title") or point.get("summary") or fallback, 44)
    summary = _shorten_text(point.get("summary") or title, 180)
    if not title and not summary:
        return None
    return {
        "id": point.get("id"),
        "type": point.get("type") or "event",
        "type_label": point.get("type_label") or MEMORY_KIND_LABELS.get(str(point.get("type") or ""), "记忆"),
        "title": title,
        "summary": summary,
        "timestamp": point.get("timestamp") or date_text,
        "date": point.get("date") or date_text,
        "emotion": point.get("emotion") or "平稳",
        "emotion_score": round(float(point.get("emotion_score") or 0.0), 2),
        "importance": round(float(point.get("importance") or 0.0), 2),
        "participants": list(point.get("participants") or []),
        "evidence": list(point.get("evidence") or [])[:3],
    }


def _period_first_impressions(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "date": day.get("date"),
            "text": day.get("first_impression"),
            "top_event": day.get("top_event"),
            "emotion_score": day.get("emotion_score"),
            "emotion_grade": day.get("emotion_grade"),
            "emotion_level": day.get("emotion_level"),
            "memory_worthiness": day.get("memory_worthiness"),
            "remember_grade": day.get("remember_grade"),
            "remember_level": day.get("remember_level"),
            "week_importance": day.get("week_importance"),
            "week_importance_level": day.get("week_importance_level"),
            "month_importance": day.get("month_importance"),
            "month_importance_level": day.get("month_importance_level"),
            "is_recent_three_weeks": day.get("is_recent_three_weeks", False),
        }
        for day in days
    ]


def build_memory_hierarchy(
    messages: list[ChatMessage],
    speaker: str,
    timeline: list[dict[str, Any]],
    *,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """生成日/周/月重要度层级，以及最近三周每天的第一印象。"""
    message_groups: dict[str, list[ChatMessage]] = {}
    for message in messages:
        date_text = _date_key(message.timestamp)
        if date_text:
            message_groups.setdefault(date_text, []).append(message)

    point_groups: dict[str, list[dict[str, Any]]] = {}
    point_datetimes: list[datetime] = []
    for point in timeline:
        if not isinstance(point, dict):
            continue
        parsed = parse_timestamp(
            str(point.get("timestamp") or point.get("date") or "")
        )
        if parsed is None:
            continue
        point_datetimes.append(parsed)
        date_text = parsed.strftime("%Y-%m-%d")
        point_groups.setdefault(date_text, []).append(point)

    all_dates = sorted(set(message_groups) | set(point_groups))
    if not all_dates:
        return {
            "reference_date": None,
            "recent_three_weeks": {
                "reference_date": None,
                "start_date": None,
                "end_date": None,
                "day_count": 0,
                "days": [],
            },
            "first_impressions": [],
            "daily": [],
            "weekly": [],
            "monthly": [],
        }

    if reference_time is None:
        message_times = [
            parsed
            for parsed in (
                parse_timestamp(message.timestamp) for message in messages if message.timestamp
            )
            if parsed is not None
        ]
        candidates = [*message_times, *point_datetimes]
        reference_time = max(candidates) if candidates else parse_timestamp(all_dates[-1])
    reference_date = reference_time.strftime("%Y-%m-%d") if reference_time else all_dates[-1]
    reference_dt = parse_timestamp(reference_date) or datetime.now()
    recent_start = (reference_dt - timedelta(days=20)).strftime("%Y-%m-%d")

    daily: list[dict[str, Any]] = []
    for date_text in all_dates:
        day_messages = message_groups.get(date_text, [])
        day_points = point_groups.get(date_text, [])
        message_emotions = [
            detect_emotion(_clean_string(message.content))
            for message in day_messages
            if _clean_string(message.content)
        ]
        emotion_scores = [score for _, score in message_emotions] + [
            float(point.get("emotion_score") or 0.0) for point in day_points
        ]
        max_emotion = max(emotion_scores) if emotion_scores else 0.0
        top_scores = sorted(emotion_scores, reverse=True)[:3]
        avg_emotion = statistics.mean(top_scores) if top_scores else 0.0
        day_emotion = round(min(1.0, 0.65 * max_emotion + 0.35 * avg_emotion), 2)
        emotion_level, emotion_grade = emotion_scale(day_emotion)

        ranked_points = sorted(
            (point for point in day_points if isinstance(point, dict)),
            key=_point_rank,
            reverse=True,
        )
        meaningful_points = [point for point in ranked_points if point.get("type") != "recent"]
        top_point: Optional[dict[str, Any]] = meaningful_points[0] if meaningful_points else None

        if top_point is None and day_messages:
            strongest_message = max(
                day_messages,
                key=lambda message: (detect_emotion(_clean_string(message.content))[1], message.index or 0),
            )
            strongest_text = _shorten_text(_clean_string(strongest_message.content), 120)
            strongest_label, strongest_score = detect_emotion(strongest_text)
            if strongest_text:
                top_point = {
                    "title": _shorten_text(strongest_text, 34),
                    "summary": strongest_text,
                    "timestamp": strongest_message.timestamp or date_text,
                    "date": date_text,
                    "type": "daily",
                    "type_label": "日常片段",
                    "emotion": strongest_label,
                    "emotion_score": strongest_score,
                    "importance": 0.32 if len(day_messages) >= 4 else 0.22,
                    "participants": [strongest_message.speaker],
                    "evidence": [f"{strongest_message.speaker}：{strongest_text[:80]}"],
                }

        top_importance = float(top_point.get("importance") or 0.0) if top_point else 0.0
        event_count = sum(
            1 for point in meaningful_points if point.get("type") in {"event", "promise", "manual"}
        )
        worthiness = min(
            1.0,
            0.33 * top_importance
            + 0.24 * day_emotion
            + 0.14 * min(1.0, len(day_messages) / 10.0)
            + 0.10 * min(1.0, len(meaningful_points) / 3.0)
            + 0.11 * (1.0 if event_count else 0.25)
            + 0.08 * min(1.0, event_count / 2.0),
        )
        worthiness = round(max(0.0, min(1.0, worthiness)), 2)
        remember_level, remember_grade = importance_scale(worthiness)
        remember = bool(event_count or worthiness >= 0.35 or day_emotion >= 0.5)

        top_events = [
            compact
            for compact in (_compact_event(point, date_text) for point in meaningful_points[:3])
            if compact
        ]
        top_event = _compact_event(top_point, date_text)
        trivial_day = bool(
            not meaningful_points
            and day_emotion < 0.18
            and len(day_messages) <= 2
        )
        if top_event and not trivial_day:
            first_impression = (
                f"{date_text} 第一印象：{top_event['title']}——{_shorten_text(top_event['summary'], 68)}"
                f"（情绪{emotion_level}，值得记住：{remember_level}）"
            )
            day_summary = f"{top_event['title']}：{_shorten_text(top_event['summary'], 120)}"
        else:
            first_impression = (
                f"{date_text} 第一印象：以日常寒暄为主，整体情绪{emotion_level}，"
                "没有特别需要长期记住的事件。"
            )
            day_summary = "以日常寒暄为主，没有强记忆点。"

        week_key, _, _ = _week_meta(date_text)
        month_key, _, _ = _month_meta(date_text)
        daily.append(
            {
                "date": date_text,
                "week_key": week_key,
                "month_key": month_key,
                "message_count": len(day_messages),
                "speaker_message_count": sum(1 for message in day_messages if message.speaker == speaker),
                "emotion_score": day_emotion,
                "emotion_grade": emotion_grade,
                "emotion_level": emotion_level,
                "memory_worthiness": worthiness,
                "remember": remember,
                "remember_grade": remember_grade,
                "remember_level": remember_level,
                "top_event": top_event,
                "top_events": top_events,
                "first_impression": first_impression,
                "summary": day_summary,
                "is_recent_three_weeks": recent_start <= date_text <= reference_date,
                "week_importance": 0.0,
                "week_importance_grade": 1,
                "week_importance_level": "低",
                "month_importance": 0.0,
                "month_importance_grade": 1,
                "month_importance_level": "低",
            }
        )

    by_week: dict[str, list[dict[str, Any]]] = {}
    by_month: dict[str, list[dict[str, Any]]] = {}
    for day in daily:
        by_week.setdefault(str(day["week_key"]), []).append(day)
        by_month.setdefault(str(day["month_key"]), []).append(day)

    reference_week_key, _, _ = _week_meta(reference_date)
    previous_week_key, _, _ = _week_meta((reference_dt - timedelta(days=7)).strftime("%Y-%m-%d"))
    reference_month_key, _, _ = _month_meta(reference_date)
    previous_month_date = (reference_dt.replace(day=1) - timedelta(days=1)).strftime("%Y-%m-%d")
    previous_month_key, _, _ = _month_meta(previous_month_date)

    weekly: list[dict[str, Any]] = []
    for week_key in sorted(by_week):
        days = sorted(by_week[week_key], key=lambda item: item["date"])
        all_events: list[dict[str, Any]] = []
        for day in days:
            all_events.extend(day.get("top_events") or [])
            if day.get("top_event"):
                all_events.append(day["top_event"])
        all_events.sort(key=_point_rank, reverse=True)
        top_events: list[dict[str, Any]] = []
        seen_event_keys: set[str] = set()
        for event in all_events:
            identity = str(event.get("id") or (event.get("title"), event.get("summary", "")[:40]))
            if identity in seen_event_keys:
                continue
            seen_event_keys.add(identity)
            top_events.append(event)
            if len(top_events) >= 4:
                break
        worthiness = [float(day.get("memory_worthiness") or 0.0) for day in days]
        emotions = [float(day.get("emotion_score") or 0.0) for day in days]
        remembered_days = sum(1 for day in days if day.get("remember"))
        remembered_ratio = remembered_days / max(1, len(days))
        event_days = sum(
            1
            for day in days
            if (day.get("top_event") or {}).get("type") in {"event", "promise", "manual"}
        )
        top_importance = max(
            [float((event or {}).get("importance") or 0.0) for event in top_events] + [0.0]
        )
        importance = round(
            max(
                0.0,
                min(
                    1.0,
                    0.28 * statistics.mean(worthiness)
                    + 0.25 * max(worthiness)
                    + 0.18 * max(emotions)
                    + 0.12 * remembered_ratio
                    + 0.10 * top_importance
                    + 0.07 * (1.0 if event_days else 0.0),
                ),
            ),
            2,
        )
        importance_level, importance_grade = importance_scale(importance)
        week_emotion = max(emotions) if emotions else 0.0
        week_emotion_level, week_emotion_grade = emotion_scale(week_emotion)
        if top_events:
            summary = f"最重要：{top_events[0]['date']} {top_events[0]['title']}——{_shorten_text(top_events[0]['summary'], 100)}"
            if len(top_events) > 1:
                summary += f"；其次：{top_events[1]['date']} {top_events[1]['title']}"
        else:
            summary = "这一周以日常交流为主，没有强记忆点。"
        week_start = min(day["date"] for day in days)
        week_end = max(day["date"] for day in days)
        week_overview = {
            "week_key": week_key,
            "start_date": _week_meta(week_start)[1],
            "end_date": _week_meta(week_start)[2],
            "first_date": week_start,
            "last_date": week_end,
            "month_keys": sorted({str(day["month_key"]) for day in days}),
            "days_count": len(days),
            "remembered_days": remembered_days,
            "importance": importance,
            "importance_grade": importance_grade,
            "importance_level": importance_level,
            "emotion_score": round(week_emotion, 2),
            "emotion_grade": week_emotion_grade,
            "emotion_level": week_emotion_level,
            "summary": summary,
            "top_event": top_events[0] if top_events else None,
            "top_events": top_events,
            "first_impressions": _period_first_impressions(days),
            "is_latest_period": week_key == reference_week_key,
            "is_previous_period": week_key == previous_week_key,
        }
        weekly.append(week_overview)
        for day in days:
            day["week_importance"] = importance
            day["week_importance_grade"] = importance_grade
            day["week_importance_level"] = importance_level

    monthly: list[dict[str, Any]] = []
    for month_key in sorted(by_month):
        days = sorted(by_month[month_key], key=lambda item: item["date"])
        all_events: list[dict[str, Any]] = []
        for day in days:
            all_events.extend(day.get("top_events") or [])
            if day.get("top_event"):
                all_events.append(day["top_event"])
        all_events.sort(key=_point_rank, reverse=True)
        top_events: list[dict[str, Any]] = []
        seen_event_keys: set[str] = set()
        for event in all_events:
            identity = str(event.get("id") or (event.get("title"), event.get("summary", "")[:40]))
            if identity in seen_event_keys:
                continue
            seen_event_keys.add(identity)
            top_events.append(event)
            if len(top_events) >= 5:
                break
        worthiness = [float(day.get("memory_worthiness") or 0.0) for day in days]
        emotions = [float(day.get("emotion_score") or 0.0) for day in days]
        remembered_days = sum(1 for day in days if day.get("remember"))
        remembered_ratio = remembered_days / max(1, len(days))
        event_days = sum(
            1
            for day in days
            if (day.get("top_event") or {}).get("type") in {"event", "promise", "manual"}
        )
        top_importance = max(
            [float((event or {}).get("importance") or 0.0) for event in top_events] + [0.0]
        )
        importance = round(
            max(
                0.0,
                min(
                    1.0,
                    0.28 * statistics.mean(worthiness)
                    + 0.25 * max(worthiness)
                    + 0.15 * max(emotions)
                    + 0.12 * remembered_ratio
                    + 0.10 * top_importance
                    + 0.05 * min(1.0, len(days) / 10.0)
                    + 0.05 * (1.0 if event_days else 0.0),
                ),
            ),
            2,
        )
        importance_level, importance_grade = importance_scale(importance)
        month_emotion = max(emotions) if emotions else 0.0
        month_emotion_level, month_emotion_grade = emotion_scale(month_emotion)
        if top_events:
            summary = "；".join(
                f"{event['date']} {event['title']}" for event in top_events[:3]
            )
        else:
            summary = "这个月以日常交流为主，没有强记忆点。"
        first_date = min(day["date"] for day in days)
        last_date = max(day["date"] for day in days)
        month_overview = {
            "month_key": month_key,
            "start_date": _month_meta(first_date)[1],
            "end_date": _month_meta(first_date)[2],
            "first_date": first_date,
            "last_date": last_date,
            "days_count": len(days),
            "remembered_days": remembered_days,
            "importance": importance,
            "importance_grade": importance_grade,
            "importance_level": importance_level,
            "emotion_score": round(month_emotion, 2),
            "emotion_grade": month_emotion_grade,
            "emotion_level": month_emotion_level,
            "summary": summary,
            "top_event": top_events[0] if top_events else None,
            "top_events": top_events,
            "first_impressions": _period_first_impressions(days),
            "is_latest_period": month_key == reference_month_key,
            "is_previous_period": month_key == previous_month_key,
        }
        monthly.append(month_overview)
        for day in days:
            day["month_importance"] = importance
            day["month_importance_grade"] = importance_grade
            day["month_importance_level"] = importance_level

    day_map = {str(day["date"]): day for day in daily}
    week_map = {str(week["week_key"]): week for week in weekly}
    month_map = {str(month["month_key"]): month for month in monthly}
    for point in timeline:
        if not isinstance(point, dict):
            continue
        date_text = _date_key(point.get("timestamp") or point.get("date"))
        day = day_map.get(date_text)
        if not day:
            continue
        week = week_map.get(str(day.get("week_key")))
        month = month_map.get(str(day.get("month_key")))
        point.update(
            {
                "week_key": day.get("week_key"),
                "month_key": day.get("month_key"),
                "day_emotion_level": day.get("emotion_level"),
                "day_remember_level": day.get("remember_level"),
                "week_importance": week.get("importance") if week else 0.0,
                "week_importance_level": week.get("importance_level") if week else "低",
                "month_importance": month.get("importance") if month else 0.0,
                "month_importance_level": month.get("importance_level") if month else "低",
                "first_impression": day.get("first_impression"),
            }
        )

    recent_days = sorted(
        (day for day in daily if day.get("is_recent_three_weeks")),
        key=lambda item: str(item.get("date")),
        reverse=True,
    )
    first_impressions = _period_first_impressions(recent_days)
    return {
        "reference_date": reference_date,
        "recent_three_weeks": {
            "reference_date": reference_date,
            "start_date": recent_start,
            "end_date": reference_date,
            "day_count": len(first_impressions),
            "days": first_impressions,
        },
        "first_impressions": first_impressions,
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
    }


def rebuild_memory_hierarchy(
    memories: dict[str, Any],
    messages: list[ChatMessage],
    speaker: str,
) -> dict[str, Any]:
    timeline = [item for item in memories.get("timeline", []) if isinstance(item, dict)]
    candidates: list[datetime] = []
    message_reference = _latest_message_datetime(messages) if messages else None
    if message_reference is not None:
        candidates.append(message_reference)
    candidates.extend(
        parsed
        for parsed in (
            parse_timestamp(str(point.get("timestamp") or point.get("date") or ""))
            for point in timeline
        )
        if parsed is not None
    )
    reference_time = max(candidates) if candidates else None
    hierarchy = build_memory_hierarchy(
        messages,
        speaker,
        timeline,
        reference_time=reference_time,
    )
    memories["hierarchy"] = hierarchy
    memories["daily_summaries"] = hierarchy["daily"]
    memories["weekly_summaries"] = hierarchy["weekly"]
    memories["monthly_summaries"] = hierarchy["monthly"]
    memories["first_impressions"] = hierarchy["first_impressions"]
    return hierarchy


def extract_memories(
    messages: list[ChatMessage],
    speaker: str,
    attributes: Optional[dict[str, Any]] = None,
    speech_style: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """从完整对话中抽取可被角色在聊天时自然引用的共同记忆。"""
    if not messages:
        return _empty_memories()

    shared_events = _extract_shared_events(messages)
    facts_about_speaker = _extract_speaker_facts(messages, speaker, attributes)
    facts_about_other = _extract_other_facts(messages, speaker)
    preferences = _extract_preferences(messages, speaker)
    promises = _extract_promises(messages, speaker)
    running_jokes = _extract_running_jokes(messages, speaker, speech_style)
    reference_time = _latest_message_datetime(messages)
    recent_records = _recent_records(messages, reference_time)
    timeline, emotional_peaks = _build_memory_timeline(
        messages,
        speaker,
        shared_events,
        facts_about_speaker,
        facts_about_other,
        preferences,
        promises,
        running_jokes,
        reference_time,
    )
    hierarchy = build_memory_hierarchy(
        messages,
        speaker,
        timeline,
        reference_time=reference_time,
    )
    emotion_stats = _summarize_emotions(emotional_peaks, recent_records)
    timeline_stats = _summarize_timeline(
        timeline, emotional_peaks, recent_records, messages, reference_time, hierarchy
    )
    summary = _build_memory_summary(
        shared_events,
        facts_about_speaker,
        preferences,
        promises,
        running_jokes,
    )
    return {
        "summary": summary,
        "shared_events": shared_events,
        "facts_about_speaker": facts_about_speaker,
        "facts_about_other": facts_about_other,
        "preferences": preferences,
        "promises": promises,
        "running_jokes": running_jokes,
        "timeline": timeline,
        "emotional_peaks": emotional_peaks,
        "recent_records": recent_records,
        "hierarchy": hierarchy,
        "daily_summaries": hierarchy["daily"],
        "weekly_summaries": hierarchy["weekly"],
        "monthly_summaries": hierarchy["monthly"],
        "first_impressions": hierarchy["first_impressions"],
        "emotion_stats": emotion_stats,
        "stats": timeline_stats,
    }


def _empty_memories() -> dict[str, Any]:
    return {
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
        "hierarchy": {
            "reference_date": None,
            "recent_three_weeks": {},
            "first_impressions": [],
            "daily": [],
            "weekly": [],
            "monthly": [],
        },
        "daily_summaries": [],
        "weekly_summaries": [],
        "monthly_summaries": [],
        "first_impressions": [],
        "emotion_stats": {
            "counts": {},
            "peak_count": 0,
            "average_score": 0.0,
            "max_score": 0.0,
            "recent_emotional_count": 0,
            "recent_average_score": 0.0,
        },
        "stats": {
            "total_points": 0,
            "emotional_peak_count": 0,
            "recent_record_count": 0,
            "recent_memory_count": 0,
            "first_impression_count": 0,
            "weekly_summary_count": 0,
            "monthly_summary_count": 0,
            "earliest_at": None,
            "latest_at": None,
            "reference_at": None,
            "today": datetime.now().strftime("%Y-%m-%d"),
            "average_retention": 0.0,
        },
    }


def _build_memory_timeline(
    messages: list[ChatMessage],
    speaker: str,
    shared_events: list[dict[str, Any]],
    facts_about_speaker: list[str],
    facts_about_other: list[str],
    preferences: list[str],
    promises: list[str],
    running_jokes: list[str],
    reference_time: Optional[datetime],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    last_index = max((message.index for message in messages), default=len(messages))
    timeline: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add_point(point: dict[str, Any]) -> None:
        point_id = point["id"]
        if point_id in seen_ids:
            return
        seen_ids.add(point_id)
        timeline.append(point)

    for event in shared_events:
        timestamp = event.get("timestamp") or event.get("date") or ""
        point = _memory_point(
            kind="event",
            title=event.get("title", "共同经历"),
            summary=event.get("summary", ""),
            timestamp=timestamp,
            reference_time=reference_time,
            participants=event.get("participants", []),
            evidence=event.get("evidence", []),
            importance=0.74,
        )
        event.update(
            {
                "id": point["id"],
                "timestamp": point["timestamp"],
                "date": event.get("date") or point["date"],
                "age_days": point["age_days"],
                "relative_time": point["relative_time"],
                "emotion": point["emotion"],
                "emotion_score": point["emotion_score"],
                "importance": point["importance"],
                "retention": point["retention"],
                "memory_clarity": point["memory_clarity"],
                "is_recent": point["is_recent"],
                "is_emotional_peak": point["is_emotional_peak"],
            }
        )
        add_point(point)

    grouped_lists = (
        ("fact", "人物事实", facts_about_speaker, speaker),
        ("fact", "对方信息", facts_about_other, None),
        ("preference", "偏好习惯", preferences, speaker),
        ("promise", "约定承诺", promises, None),
        ("joke", "内部梗", running_jokes, None),
    )
    for kind, label, items, prefer_speaker in grouped_lists:
        for item in items:
            source = _find_source_message(messages, item, prefer_speaker=prefer_speaker)
            timestamp = source.timestamp if source and source.timestamp else ""
            text = _shorten_text(item, 200)
            title = text.split("：", 1)[-1] if "：" in text else text
            point = _memory_point(
                kind=kind,
                title=title[:42] or label,
                summary=text,
                timestamp=timestamp,
                reference_time=reference_time,
                participants=[source.speaker] if source else ([speaker] if prefer_speaker else []),
                evidence=[_format_evidence(source)] if source else [text[:90]],
                importance=MEMORY_KIND_IMPORTANCE.get(kind, 0.55),
                source_index=source.index if source else None,
                last_index=last_index,
            )
            add_point(point)

    message_emotions = sorted(
        (
            (detect_emotion(_clean_string(message.content)), message)
            for message in messages
            if _clean_string(message.content)
        ),
        key=lambda item: (-item[0][1], -(item[1].index or 0)),
    )
    for (emotion_label, emotion_score), message in message_emotions:
        if emotion_score < 0.34:
            break
        if sum(1 for item in timeline if item.get("type") == "emotional") >= 6:
            break
        if emotion_label == "平稳":
            continue
        point = _emotion_point_from_message(message, reference_time, last_index)
        # 同一句原话已经进入事件/偏好等记忆点时，只在时间轴补充情绪峰值标记。
        point_plain = _plain_memory_text(point["summary"])
        existing = next(
            (
                item
                for item in timeline
                if len(_plain_memory_text(item.get("summary"))) >= 4
                and (
                    _plain_memory_text(item.get("summary"))[:18] in point_plain
                    or point_plain[:18] in _plain_memory_text(item.get("summary"))
                )
            ),
            None,
        )
        if existing is not None:
            existing["emotion_score"] = max(
                float(existing.get("emotion_score") or 0.0), emotion_score
            )
            existing["emotion"] = emotion_label
            existing["is_emotional_peak"] = emotion_score >= EMOTION_PEAK_THRESHOLD
            existing["retention"] = memory_retention(
                existing.get("age_days"), existing.get("importance", 0.55), existing["emotion_score"]
            )
            existing["memory_clarity"] = memory_clarity(existing["retention"])
            continue
        add_point(point)

    timeline.sort(
        key=lambda item: (
            str(item.get("timestamp") or ""),
            float(item.get("emotion_score") or 0.0),
            float(item.get("importance") or 0.0),
        ),
        reverse=True,
    )
    emotional_peaks = sorted(
        (item for item in timeline if item.get("is_emotional_peak")),
        key=lambda item: (
            -float(item.get("emotion_score") or 0.0),
            str(item.get("timestamp") or ""),
        ),
    )[:8]
    return timeline, emotional_peaks


def _shorten_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        text = text[: max(1, limit - 1)].rstrip() + "…"
    return text


def _clean_string(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _message_date(message: ChatMessage) -> str:
    if not message.timestamp:
        return ""
    parsed = parse_timestamp(message.timestamp)
    if parsed is not None:
        return parsed.strftime("%Y-%m-%d")
    return message.timestamp[:10]


def _is_shared_event_message(text: str) -> bool:
    if len(text) < 4:
        return False
    if PAST_EVENT_RE.search(text):
        return True
    if EXPLICIT_PLAN_RE.search(text) and (
        PLAN_MARKER_RE.search(text) or EVENT_ACTION_RE.search(text)
    ):
        return True
    if PLAN_MARKER_RE.search(text) and EVENT_ACTION_RE.search(text):
        if EVENT_HABIT_RE.search(text) and not EXPLICIT_PLAN_RE.search(text):
            return False
        return True
    return False


def _extract_shared_events(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    candidates: list[tuple[int, ChatMessage, str]] = []
    for position, message in enumerate(messages):
        text = _clean_text_for_analysis(message.content)
        if _is_shared_event_message(text):
            candidates.append((position, message, text))
    if not candidates:
        return []

    clusters: list[list[tuple[int, ChatMessage, str]]] = []
    current = [candidates[0]]
    for item in candidates[1:]:
        if item[0] - current[-1][0] <= 4:
            current.append(item)
        else:
            clusters.append(current)
            current = [item]
    clusters.append(current)

    events: list[dict[str, Any]] = []
    for cluster in clusters:
        start = max(0, cluster[0][0] - 1)
        end = min(len(messages), cluster[-1][0] + 3)
        primary_message = cluster[0][1]
        primary_text = cluster[0][2]
        primary_date = _message_date(primary_message)
        cluster_positions = {position for position, _, _ in cluster}
        window: list[tuple[ChatMessage, str]] = []
        neighbors: list[tuple[int, ChatMessage, str]] = []
        for message in messages[start:end]:
            text = _clean_text_for_analysis(message.content)
            if not text:
                continue
            message_date = _message_date(message)
            if primary_date and message_date and message_date != primary_date:
                continue
            if message.index in cluster_positions:
                window.append((message, text))
            else:
                neighbors.append((message.index, message, text))
        window.extend((message, text) for _, message, text in sorted(neighbors, key=lambda item: item[0]))
        if not window:
            window = [(primary_message, primary_text)]

        lines: list[str] = []
        for message, text in window:
            line = f"{message.speaker}：{_shorten_text(text, 70)}"
            if line not in lines:
                lines.append(line)
        summary = _shorten_text("；".join(lines[:5]), 220)
        title = _shorten_text(re.sub(r"[？?！!，,。]+$", "", primary_text), 34) or "共同经历"
        if any(event.get("title") == title for event in events):
            continue
        events.append(
            {
                "title": title,
                "summary": summary,
                "date": primary_date,
                "timestamp": _normalize_timestamp_text(primary_message.timestamp or primary_date),
                "participants": _dedupe((message.speaker for message, _ in window), 6),
                "evidence": lines[:4],
            }
        )
        if len(events) >= 10:
            break
    return events


def _extract_speaker_facts(
    messages: list[ChatMessage],
    speaker: str,
    attributes: Optional[dict[str, Any]],
) -> list[str]:
    facts: list[str] = []
    if isinstance(attributes, dict):
        for key, label in ATTRIBUTE_LABELS.items():
            if key == "name":
                continue
            item = attributes.get(key)
            value = _clean_string(item.get("value")) if isinstance(item, dict) else ""
            if value and value != "未明确提及":
                facts.append(f"{label}：{_shorten_text(value, 90)}")
            if len(facts) >= 8:
                break
    dynamic_count = 0
    for message in messages:
        if message.speaker != speaker or dynamic_count >= 3:
            continue
        text = _clean_text_for_analysis(message.content)
        if not text or len(text) < 4 or len(text) > 110:
            continue
        if "你" in text:
            continue
        if not DYNAMIC_FACT_RE.search(text):
            continue
        line = f"近况：{_shorten_text(text, 78)}"
        if not any(_shorten_text(text, 22) in item for item in facts):
            facts.append(line)
            dynamic_count += 1
    return _dedupe(facts, 10)


def _extract_other_facts(messages: list[ChatMessage], speaker: str) -> list[str]:
    facts: list[str] = []
    for message in messages:
        if message.speaker == speaker:
            continue
        text = _clean_text_for_analysis(message.content)
        if not text or len(text) < 4 or len(text) > 120:
            continue
        if not OTHER_FACT_RE.search(text) or re.search(r"[？?]$", text):
            continue
        line = f"{message.speaker}：{_shorten_text(text, 88)}"
        if line not in facts:
            facts.append(line)
        if len(facts) >= 6:
            break
    return facts


def _extract_preferences(messages: list[ChatMessage], speaker: str) -> list[str]:
    preferences: list[str] = []
    for message in messages:
        if message.speaker != speaker:
            continue
        text = _clean_text_for_analysis(message.content)
        if not text or len(text) < 4 or len(text) > 120:
            continue
        if not PREFERENCE_RE.search(text) or re.search(r"[？?]$", text):
            continue
        line = _shorten_text(text, 90)
        if line not in preferences:
            preferences.append(line)
        if len(preferences) >= 8:
            break
    return preferences


def _extract_promises(messages: list[ChatMessage], speaker: str) -> list[str]:
    promises: list[str] = []
    for message in messages:
        text = _clean_text_for_analysis(message.content)
        if not text or len(text) < 3 or len(text) > 120:
            continue
        if message.speaker == speaker:
            if not PROMISE_RE.search(text):
                continue
            if re.search(r"[？?]|不$|吗$|呢$", text) and not re.search(
                r"下次一定|答应|保证|约好", text
            ):
                continue
            line = _shorten_text(text, 90)
        else:
            if not OTHER_PROMISE_RE.search(text) or re.search(r"[？?]", text):
                continue
            line = f"{message.speaker}：{_shorten_text(text, 82)}"
        if line not in promises:
            promises.append(line)
        if len(promises) >= 6:
            break
    return promises


def _extract_running_jokes(
    messages: list[ChatMessage],
    speaker: str,
    speech_style: Optional[dict[str, Any]],
) -> list[str]:
    jokes: list[str] = []
    if isinstance(speech_style, dict):
        for item in speech_style.get("catchphrases", []):
            if not isinstance(item, dict):
                continue
            text = _clean_string(item.get("text"))
            count = item.get("count") or 0
            if not text or count < 2 or len(text) > 16:
                continue
            if re.fullmatch(r"(?:哈+|h+|2+|笑死|hhh|2333)", text, flags=re.IGNORECASE):
                continue
            jokes.append(f"{speaker}常说「{text}」（出现 {count} 次）")
    for message in messages:
        text = _clean_text_for_analysis(message.content)
        if not text or len(text) < 3 or len(text) > 90:
            continue
        if not JOKE_RE.search(text):
            continue
        line = f"{message.speaker}：「{_shorten_text(text, 58)}」"
        if line not in jokes:
            jokes.append(line)
        if len(jokes) >= 6:
            break
    return jokes[:6]


def _build_memory_summary(
    events: list[dict[str, Any]],
    facts: list[str],
    preferences: list[str],
    promises: list[str],
    jokes: list[str],
) -> str:
    parts: list[str] = []
    if events:
        parts.append(f"{len(events)} 段共同经历")
    if preferences:
        parts.append(f"{len(preferences)} 条偏好/习惯")
    if promises:
        parts.append(f"{len(promises)} 个约定")
    if jokes:
        parts.append(f"{len(jokes)} 个互动梗")
    if facts:
        parts.append(f"{len(facts)} 条人物事实")
    if not parts:
        return "聊记录以日常碎片为主，暂未提取到明确的共同事件；人物事实与表达习惯仍会用于对话。"
    event_hint = f"记得「{events[0]['title']}」；" if events else ""
    return event_hint + "共记下 " + "、".join(parts) + "。"


def _confidence_detail(confidence: float) -> str:
    if confidence >= 0.8:
        return "置信度较高：聊天中存在多条直接线索，可直接用于扮演。"
    if confidence >= 0.55:
        return "置信度中等：有原文依据，但建议结合上下文中性使用。"
    if confidence > 0.2:
        return "置信度偏低：目前只有有限推断，扮演时不要当作确定事实。"
    return "证据不足：当前结论仅作占位，建议手动补充或继续蒸馏更多记录。"


def _matching_items(items: Iterable[str], keywords: tuple[str, ...], limit: int = 2) -> list[str]:
    matched: list[str] = []
    for item in items:
        text = _clean_string(item)
        if text and (not keywords or any(keyword in text for keyword in keywords)):
            matched.append(_shorten_text(text, 72))
        if len(matched) >= limit:
            break
    return matched


def build_persona_contour(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """生成 16 维人物轮廓曲线数据，并为每个点补充可读细节。"""
    attributes = profile.get("attributes")
    if not isinstance(attributes, dict):
        attributes = {}
    stats = profile.get("stats") if isinstance(profile.get("stats"), dict) else {}
    speech = profile.get("speech_style") if isinstance(profile.get("speech_style"), dict) else {}
    memories = profile.get("memories") if isinstance(profile.get("memories"), dict) else {}
    display_name = profile.get("display_name") or profile.get("speaker") or "对方"
    speaker = profile.get("speaker") or display_name
    tone_tags = [str(tag) for tag in speech.get("tone_tags", []) if tag]
    peak_hours = [str(item) for item in stats.get("peak_hours", []) if item]
    preferences = memories.get("preferences", []) if isinstance(memories.get("preferences"), list) else []
    facts = memories.get("facts_about_speaker", []) if isinstance(memories.get("facts_about_speaker"), list) else []
    jokes = memories.get("running_jokes", []) if isinstance(memories.get("running_jokes"), list) else []

    contour: list[dict[str, Any]] = []
    for key, label in ATTRIBUTE_LABELS.items():
        raw_item = attributes.get(key) if isinstance(attributes.get(key), dict) else {}
        value = _clean_string(raw_item.get("value")) or "未明确提及"
        confidence = round(max(0.0, min(1.0, float(raw_item.get("confidence") or 0.0))), 2)
        evidence = [str(item) for item in raw_item.get("evidence", []) if item][:4]
        existing_details = [str(item) for item in raw_item.get("details", []) if item]
        details: list[str] = list(existing_details)
        missing = value == "未明确提及"

        if missing:
            details.append(f"{label}暂无明确线索，当前不会在扮演中强行编造。")
            if key in {"gender", "age", "sexual_orientation"}:
                details.append("该维度较敏感，只采信本人明确自述，避免通过语气或昵称猜测。")
            else:
                details.append("可在轮廓面板点击该点手动补充，保存后会立即更新角色提示词。")
        elif key == "name":
            details.append(f"聊天昵称：{speaker}；角色称呼优先使用「{value}」。")
        elif key == "gender":
            details.append(f"本人自述为“{value}”；敏感维度只依据直接表述。")
        elif key == "age":
            details.append(f"年龄线索为“{value}”，来自本人直接说明或出生年份推算。")
        elif key == "identity":
            details.append(f"当前身份定位：“{value}”。")
        elif key == "occupation":
            details.append(f"职业方向：“{value}”，结合工作、学习或角色关键词判断。")
        elif key == "location":
            details.append(f"常住地或来源地线索：“{value}”，用于理解生活场景与通勤/作息。")
        elif key == "education":
            details.append(f"教育背景线索：“{value}”，仅代表聊天中出现的自我描述。")
        elif key == "family":
            details.append(f"家庭关系线索：“{value}”；家庭近况可能随时间变化。")
        elif key == "relationship":
            details.append(f"聊天时点的情感状态：“{value}”。")
        elif key == "sexual_orientation":
            details.append(f"本人明确自述的性取向：“{value}”；不会根据互动对象或玩笑推断。")
        elif key == "personality":
            detail = f"性格特点：“{value}”。"
            if tone_tags:
                detail += "语气表现为" + "、".join(tone_tags[:4]) + "。"
            details.append(detail)
        elif key == "hobbies":
            matched = _matching_items(preferences, tuple(part for part in re.split(r"[、，, /]+", value) if len(part) >= 2))
            detail = f"兴趣偏好：“{value}”。"
            if matched:
                detail += "相关原话：" + "；".join(matched) + "。"
            details.append(detail)
        elif key == "lifestyle":
            detail = f"生活习惯：“{value}”。"
            if peak_hours:
                detail += "消息高峰在 " + "、".join(peak_hours) + "。"
            if stats.get("night_ratio") is not None:
                detail += f"深夜消息占比 {round(float(stats.get('night_ratio') or 0) * 100)}%。"
            details.append(detail)
        elif key == "routine":
            routine_parts = [f"作息判断：“{value}”"]
            if peak_hours:
                routine_parts.append("活跃高峰 " + " / ".join(peak_hours))
            if stats.get("active_days"):
                routine_parts.append(f"记录覆盖 {stats.get('active_days')} 个活跃日")
            if stats.get("first_seen") or stats.get("last_seen"):
                routine_parts.append(f"记录时间 {stats.get('first_seen') or '未知'} → {stats.get('last_seen') or '未知'}")
            details.append("；".join(routine_parts) + "。")
        elif key == "values":
            details.append(f"价值判断：“{value}”，体现其在关系或选择中的优先级。")
        elif key == "social_style":
            social_parts = [f"社交方式：“{value}”"]
            if tone_tags:
                social_parts.append("语气 " + "、".join(tone_tags[:4]))
            if stats.get("avg_chars") is not None:
                social_parts.append(f"平均句长 {stats.get('avg_chars')} 字")
            emoji_rate = (speech.get("emoji_usage") or {}).get("rate")
            sticker_rate = (speech.get("sticker_habit") or {}).get("rate")
            if emoji_rate is not None:
                social_parts.append(f"Emoji 占比 {emoji_rate}%")
            if sticker_rate is not None:
                social_parts.append(f"表情包占比 {sticker_rate}%")
            details.append("；".join(social_parts) + "。")

        if key == "occupation" and facts:
            relevant = _matching_items(facts, ("职业", "工作", "身份", "上班"), 1)
            if relevant:
                details.append(f"记忆佐证：{relevant[0]}")
        if key in {"personality", "social_style", "hobbies"} and jokes:
            details.append(f"互动印象：{jokes[0]}")

        for quote in evidence[:2]:
            details.append(f"原文线索：{_shorten_text(quote, 86)}")
        details.append(_confidence_detail(confidence))

        cleaned_details = _dedupe(details, 6)
        attributes.setdefault(key, {})
        attributes[key]["details"] = cleaned_details
        contour.append(
            {
                "key": key,
                "label": label,
                "value": value,
                "confidence": confidence,
                "score": round(confidence * 100),
                "details": cleaned_details,
                "evidence": evidence,
                "editable": True,
            }
        )
    return contour


def build_time_context(profile: dict[str, Any], now: Optional[datetime] = None) -> dict[str, Any]:
    current = now or datetime.now()
    stats = profile.get("stats") if isinstance(profile.get("stats"), dict) else {}
    last_seen = stats.get("last_seen")
    first_seen = stats.get("first_seen")
    last_dt = parse_timestamp(last_seen) if last_seen else None
    days_since = max(0, (current - last_dt).days) if last_dt else None
    weekday = "一二三四五六日"[current.weekday()]
    return {
        "today": current.strftime("%Y-%m-%d"),
        "today_time": current.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": f"星期{weekday}",
        "chat_first_at": first_seen,
        "chat_last_at": last_seen,
        "days_since_chat": days_since,
    }


def analyze_speaker(messages: list[ChatMessage], speaker: str) -> dict[str, Any]:
    own_messages = [message for message in messages if message.speaker == speaker]
    if not own_messages:
        raise ValueError(f"没有找到发送者 {speaker} 的消息")

    attributes, detected_name = extract_attributes(messages, speaker)
    speech_style = analyze_speech_style(own_messages)

    # Derive social style from speech style if the speaker did not describe it explicitly.
    if attributes["social_style"]["value"] == "未明确提及":
        social_parts: list[str] = []
        avg_chars = speech_style["_metrics"]["avg_chars"]
        if avg_chars and avg_chars <= 14:
            social_parts.append("表达简短直接")
        elif avg_chars >= 28:
            social_parts.append("表达细致、愿意展开")
        if speech_style["emoji_usage"]["rate"] >= 15:
            social_parts.append("常用表情活跃气氛")
        if speech_style["sticker_habit"]["rate"] >= 8:
            social_parts.append("习惯用表情包回应")
        if "礼貌克制" in speech_style["tone_tags"]:
            social_parts.append("措辞较礼貌")
        if "直接/爱吐槽" in speech_style["tone_tags"]:
            social_parts.append("互动偏直率吐槽")
        if speech_style["punctuation_habits"] and any("问句" in item for item in speech_style["punctuation_habits"]):
            social_parts.append("常用提问延续话题")
        if social_parts:
            attributes["social_style"] = _attribute(
                "、".join(_dedupe(social_parts, 4)),
                0.54,
                ["依据消息长度、标点、表情与互动方式的统计推断"],
            )

    stats = build_stats(own_messages, messages)
    memories = extract_memories(messages, speaker, attributes, speech_style)
    emotion_profile = build_emotion_profile(messages, speaker, attributes, speech_style)
    attributes["emotion_pattern"] = _emotion_attribute(emotion_profile)
    psychology = build_psychology_profile(
        messages,
        speaker,
        attributes,
        speech_style,
        emotion_profile=emotion_profile,
    )
    supported_attributes = sum(
        1 for item in attributes.values() if float(item.get("confidence") or 0.0) >= 0.55
    )
    raw_confidence = (
        0.32
        + min(0.2, math.log10(int(stats.get("total_messages") or 0) + 1) * 0.08)
        + (0.08 if int(stats.get("active_days") or 0) > 0 else 0.0)
        + supported_attributes * 0.025
    )
    confidence_factors = build_confidence_factors(
        own_sample_size=int(stats.get("total_messages") or 0),
        chat_sample_size=len(messages),
        sample_threshold=1000,
        supported_attributes=supported_attributes,
        raw_score=raw_confidence,
    )
    confidence = confidence_factors["adjusted_score"]
    overview = _build_overview(detected_name, attributes, speech_style)
    profile = {
        "speaker": speaker,
        "display_name": detected_name,
        "overview": overview,
        "confidence": confidence,
        "confidence_factors": confidence_factors,
        "attributes": attributes,
        "speech_style": _public_speech_style(speech_style),
        "stats": stats,
        "memories": memories,
        "psychology": psychology,
        "emotion_profile": emotion_profile,
        "source": "heuristic",
    }
    profile["time_context"] = build_time_context(profile)
    profile["contour"] = build_persona_contour(profile)
    profile["psychology_contour"] = build_psychology_contour(profile)
    profile["system_prompt"] = build_system_prompt(profile)
    return profile


def _emotion_attribute(emotion_profile: dict[str, Any]) -> dict[str, Any]:
    triggers = [
        item for item in emotion_profile.get("triggers", []) if isinstance(item, dict) and item.get("cause")
    ]
    if not triggers:
        return _missing(
            0.14,
            ["依据情绪词与上下文线索，当前未观察到稳定的情绪触发模式"],
        )
    value_parts = [
        f"{item.get('emotion', '情绪')}多由“{item.get('cause')}”触发" for item in triggers[:3]
    ]
    details: list[str] = []
    evidence: list[str] = []
    for item in triggers[:3]:
        similar = "、".join(item.get("similar_causes", [])[:3])
        response_style = str(item.get("response_style") or "回复变短或冷处理")
        details.append(
            f"{item.get('emotion', '情绪')}：直接原因“{item.get('cause')}”"
            + (f"；相似原因也可能触发：{similar}" if similar else "")
            + f"；典型反应：{response_style}"
        )
        evidence.extend(str(quote) for quote in item.get("evidence", [])[:2] if quote)
    details.extend(
        [
            "情绪强时会保留惯性，可能短句、冷处理或暂时不回消息；被真正安抚或给出空间后才逐步缓和。",
            "该维度可在人物轮廓面板手动编辑，保存后会立即影响聊天中的情绪反应与提示词。",
        ]
    )
    confidence = round(
        min(0.88, 0.36 + len(triggers) * 0.06 + len(emotion_profile.get("events", [])) * 0.015),
        2,
    )
    return _attribute(
        "；".join(_dedupe(value_parts, 3)),
        confidence,
        _dedupe(evidence, 4),
        _dedupe(details, 6),
    )


def build_stats(own_messages: list[ChatMessage], all_messages: list[ChatMessage]) -> dict[str, Any]:
    total = len(own_messages)
    lengths = [_message_char_length(message) for message in own_messages]
    non_empty = [length for length in lengths if length > 0]
    datetimes = [parse_timestamp(message.timestamp) for message in own_messages]
    datetimes = [item for item in datetimes if item is not None]
    hour_counts = [0] * 24
    weekday_counts = [0] * 7
    active_days: set[str] = set()
    for item in datetimes:
        hour_counts[item.hour] += 1
        weekday_counts[item.weekday()] += 1
        active_days.add(item.strftime("%Y-%m-%d"))
    peak_hours = sorted(
        [hour for hour, count in enumerate(hour_counts) if count > 0],
        key=lambda hour: (-hour_counts[hour], hour),
    )[:3]
    peak_hour_labels = [f"{hour:02d}:00" for hour in sorted(peak_hours)]
    night_count = sum(count for hour, count in enumerate(hour_counts) if hour <= 5 or hour >= 23)
    timestamps = sorted(item for item in datetimes)
    media_count = sum(
        1
        for message in own_messages
        if message.message_type in {"image", "sticker", "emoji", "mixed"}
    )
    text_message_count = sum(1 for message in own_messages if message.message_type == "text")
    share_of_chat = len(own_messages) / max(1, len(all_messages))
    return {
        "total_messages": total,
        "text_messages": text_message_count,
        "media_messages": media_count,
        "share_of_chat": round(share_of_chat, 3),
        "total_chars": sum(lengths),
        "avg_chars": round(statistics.mean(non_empty), 1) if non_empty else 0.0,
        "median_chars": round(float(statistics.median(non_empty)), 1) if non_empty else 0.0,
        "max_chars": max(non_empty) if non_empty else 0,
        "active_days": len(active_days),
        "first_seen": timestamps[0].strftime("%Y-%m-%d %H:%M:%S") if timestamps else None,
        "last_seen": timestamps[-1].strftime("%Y-%m-%d %H:%M:%S") if timestamps else None,
        "hourly_activity": hour_counts,
        "weekday_activity": weekday_counts,
        "peak_hours": peak_hour_labels,
        "night_ratio": round(night_count / max(1, len(datetimes)), 3) if datetimes else 0.0,
        "top_period": _period_label(peak_hours[0]) if peak_hours else "时间信息不足",
    }


def build_confidence_factors(
    *,
    own_sample_size: int,
    chat_sample_size: Optional[int] = None,
    sample_threshold: int = 1000,
    ignored_noise_count: int = 0,
    supported_attributes: int = 0,
    raw_score: Optional[float] = None,
) -> dict[str, Any]:
    """按样本量、噪声率与属性支持度拆解画像置信度，便于测试与前端解释。"""
    own = max(0, int(own_sample_size or 0))
    chat = max(own, int(chat_sample_size or own))
    threshold = max(1, int(sample_threshold or 1000))
    effective_sample = min(chat, own * 2) if own else chat
    sample_ratio = min(1.0, math.log10(effective_sample + 1) / math.log10(threshold + 1))
    sample_factor = 0.84 + 0.16 * sample_ratio
    ignored = max(0, int(ignored_noise_count or 0))
    noise_ratio = ignored / max(1, own + ignored)
    quality_factor = max(0.88, 1.0 - min(0.12, noise_ratio * 0.6))
    if raw_score is None:
        raw_score = 0.32 + min(0.2, math.log10(own + 1) * 0.08) + min(0.3, supported_attributes * 0.025)
    base = max(0.0, min(1.0, float(raw_score)))
    adjusted = max(0.22, min(0.96, base * sample_factor * quality_factor))
    sample_low = chat < threshold
    reasons: list[str] = []
    if sample_low:
        reasons.append(f"样本量 {chat} 条低于建议阈值 {threshold} 条")
    if ignored:
        reasons.append(f"已忽略 {ignored} 条疑似手误/乱码，噪声率 {noise_ratio:.0%}")
    if supported_attributes:
        reasons.append(f"{supported_attributes} 个维度有较强证据")
    return {
        "raw_score": round(base, 2),
        "adjusted_score": round(adjusted, 2),
        "sample_size": own,
        "chat_sample_size": chat,
        "effective_sample": effective_sample,
        "sample_threshold": threshold,
        "sample_low": sample_low,
        "sample_factor": round(sample_factor, 3),
        "quality_factor": round(quality_factor, 3),
        "noise_ratio": round(noise_ratio, 3),
        "ignored_noise_count": ignored,
        "supported_attributes": supported_attributes,
        "explanation": "；".join(reasons) if reasons else "样本量与输入质量正常",
    }


def apply_confidence_calibration(
    profile: dict[str, Any],
    *,
    chat_sample_size: Optional[int] = None,
    sample_threshold: int = 1000,
    ignored_noise_count: int = 0,
    raw_score: Optional[float] = None,
) -> dict[str, Any]:
    attributes = profile.get("attributes") if isinstance(profile.get("attributes"), dict) else {}
    stats = profile.get("stats") if isinstance(profile.get("stats"), dict) else {}
    supported = sum(
        1
        for item in attributes.values()
        if isinstance(item, dict) and float(item.get("confidence") or 0.0) >= 0.55
    )
    own_sample = int(stats.get("total_messages") or 0)
    if raw_score is None:
        existing = profile.get("confidence_factors")
        if isinstance(existing, dict) and existing.get("raw_score") is not None:
            raw_score = float(existing["raw_score"])
        else:
            raw_score = float(profile.get("confidence") or 0.32)
    factors = build_confidence_factors(
        own_sample_size=own_sample,
        chat_sample_size=chat_sample_size,
        sample_threshold=sample_threshold,
        ignored_noise_count=ignored_noise_count,
        supported_attributes=supported,
        raw_score=raw_score,
    )
    profile["confidence_factors"] = factors
    profile["confidence"] = factors["adjusted_score"]
    return profile


def _overall_confidence(
    attributes: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    *,
    chat_sample_size: Optional[int] = None,
    sample_threshold: int = 1000,
    ignored_noise_count: int = 0,
) -> float:
    supported = sum(1 for item in attributes.values() if float(item.get("confidence") or 0.0) >= 0.55)
    message_bonus = min(0.2, math.log10(stats["total_messages"] + 1) * 0.08)
    time_bonus = 0.08 if stats["active_days"] > 0 else 0.0
    raw_score = 0.32 + message_bonus + time_bonus + supported * 0.025
    factors = build_confidence_factors(
        own_sample_size=int(stats.get("total_messages") or 0),
        chat_sample_size=chat_sample_size,
        sample_threshold=sample_threshold,
        ignored_noise_count=ignored_noise_count,
        supported_attributes=supported,
        raw_score=raw_score,
    )
    return factors["adjusted_score"]


def _build_overview(
    display_name: str,
    attributes: dict[str, dict[str, Any]],
    speech_style: dict[str, Any],
) -> str:
    pieces: list[str] = []
    if attributes.get("occupation", {}).get("value") != "未明确提及":
        pieces.append(f"职业线索为“{attributes['occupation']['value']}”")
    if attributes.get("personality", {}).get("value") != "未明确提及":
        pieces.append(f"自述性格偏{attributes['personality']['value']}")
    if attributes.get("hobbies", {}).get("value") != "未明确提及":
        pieces.append(f"兴趣包括{attributes['hobbies']['value']}")
    tone = speech_style.get("tone_tags", [])[:3]
    if tone:
        pieces.append("说话风格" + "、".join(tone))
    if speech_style.get("sticker_habit", {}).get("count", 0):
        pieces.append("习惯穿插表情包")
    elif speech_style.get("emoji_usage", {}).get("rate", 0) >= 10:
        pieces.append("常用 Emoji 辅助语气")
    if not pieces:
        return f"来自聊天记录中的“{display_name}”，当前可提取的明确自述较少，建议使用大模型渠道获得更完整的语义画像。"
    return "；".join(pieces) + "。"


def _public_speech_style(speech_style: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in speech_style.items() if not key.startswith("_")}


def build_system_prompt(profile: dict[str, Any]) -> str:
    name = profile.get("display_name") or profile.get("speaker") or "对方"
    attributes = profile.get("attributes", {})
    speech = profile.get("speech_style", {})
    memories = profile.get("memories", {}) if isinstance(profile.get("memories"), dict) else {}
    time_context = profile.get("time_context") if isinstance(profile.get("time_context"), dict) else build_time_context(profile)
    lines = [f"你现在扮演「{name}」，请用第一人称与用户自然聊天。"]
    lines.append("")
    lines.append("【人物档案】")
    for key, label in ATTRIBUTE_LABELS.items():
        if key == "name":
            continue
        value = attributes.get(key, {}).get("value", "未明确提及")
        if value and value != "未明确提及":
            lines.append(f"- {label}：{value}")

    detail_lines: list[str] = []
    for key, label in ATTRIBUTE_LABELS.items():
        if key == "name":
            continue
        item = attributes.get(key, {})
        value = item.get("value", "未明确提及")
        if not value or value == "未明确提及":
            continue
        details = [
            _shorten_text(detail, 96)
            for detail in item.get("details", [])
            if detail
            and not str(detail).startswith(("原文线索：", "置信度"))
            and "可手动" not in str(detail)
        ][:3]
        if details:
            detail_lines.append(f"- {label}：{'；'.join(details)}")
    if detail_lines:
        lines.append("")
        lines.append("【人物轮廓细节】")
        lines.extend(detail_lines)

    psychology = profile.get("psychology") if isinstance(profile.get("psychology"), dict) else {}
    dimensions = psychology.get("dimensions") if isinstance(psychology.get("dimensions"), dict) else {}
    if dimensions:
        lines.append("")
        lines.append("【心理画像与行为一致性（最高优先级）】")
        if psychology.get("summary"):
            lines.append(f"- 心理总览：{_shorten_text(psychology.get('summary'), 220)}")
        for key, label in PSYCHOLOGY_LABELS.items():
            item = dimensions.get(key) if isinstance(dimensions.get(key), dict) else {}
            value = _clean_string(item.get("value"))
            if not value:
                continue
            lines.append(f"- {label}：{value}")
            if key == "jungian_functions":
                functions = psychology.get("jungian_functions") or item.get("functions") or []
                evaluation = (
                    psychology.get("jungian_evaluation")
                    or item.get("evaluation")
                    or {}
                )
                if isinstance(evaluation, dict) and evaluation:
                    if evaluation.get("value"):
                        lines.append(
                            "- 八维综合评估（整体参考）："
                            + _shorten_text(evaluation.get("value"), 140)
                        )
                    if evaluation.get("summary"):
                        lines.append(
                            "  - 评估依据："
                            + _shorten_text(evaluation.get("summary"), 220)
                        )
                if functions:
                    lines.append(
                        "- 荣格八维功能分："
                        + "、".join(
                            f"{func.get('key')} {func.get('score')}分"
                            for func in functions[:8]
                            if isinstance(func, dict)
                        )
                    )
            detail_limit = 4 if key in {"attachment_style", "defense_mechanisms", "intimacy_boundary", "conflict_style", "core_needs_fears"} else 2
            details = [
                _shorten_text(detail, 118)
                for detail in item.get("details", [])
                if detail and not str(detail).startswith("置信度")
            ][:detail_limit]
            if details:
                lines.append("  - 具体表现：" + "；".join(details))
        rules = [str(rule) for rule in psychology.get("roleplay_rules", []) if rule][:14]
        if rules:
            lines.append("- 心理一致性硬规则（按顺序遵守）：")
            for index, rule in enumerate(rules, start=1):
                lines.append(f"  {index}. {_shorten_text(rule, 150)}")

    emotion_lines = render_emotion_prompt(profile)
    if emotion_lines:
        lines.append("")
        lines.extend(emotion_lines)

    if _has_memories(memories):
        lines.append("")
        lines.append("【共同记忆与重要经历】")
        if memories.get("summary"):
            lines.append(f"- 记忆摘要：{_shorten_text(memories['summary'], 180)}")
        for event in memories.get("shared_events", [])[:6]:
            if not isinstance(event, dict):
                continue
            rendered = _memory_point_prompt_line(event, prefix="共同经历")
            if rendered:
                lines.append(rendered)
        for label, key in (
            ("关于对方", "facts_about_other"),
            ("你的偏好与习惯", "preferences"),
            ("约定与承诺", "promises"),
            ("内部梗与玩笑", "running_jokes"),
            ("人物事实", "facts_about_speaker"),
        ):
            items = [_shorten_text(item, 100) for item in memories.get(key, []) if item][:4]
            if items:
                lines.append(f"- {label}：" + "；".join(items))

        timeline = [item for item in memories.get("timeline", []) if isinstance(item, dict)]
        if timeline:
            lines.append("")
            lines.append("【记忆时间轴与清晰度】")
            for point in timeline[:12]:
                lines.append(_memory_point_prompt_line(point, prefix=point.get("type_label", "记忆"), bullet=True))

        peaks = [item for item in memories.get("emotional_peaks", []) if isinstance(item, dict)]
        if peaks:
            lines.append("")
            lines.append("【情绪强烈的记忆点】")
            for point in peaks[:5]:
                lines.append(_memory_point_prompt_line(point, prefix="情绪记忆", bullet=True))

        recent = [item for item in memories.get("recent_records", []) if isinstance(item, dict)]
        if recent:
            lines.append("")
            lines.append("【最近聊天记录】")
            for record in recent[:6]:
                time_label = record.get("timestamp") or "时间未记录"
                content = _shorten_text(record.get("content", ""), 72)
                speaker = record.get("speaker") or name
                emotion_note = ""
                if record.get("is_emotional"):
                    emotion_note = f"（情绪{record.get('emotion', '兴奋')} {record.get('emotion_score', 0)}）"
                lines.append(f"- {time_label} · {speaker}{emotion_note}：{content}")

        hierarchy = memories.get("hierarchy") if isinstance(memories.get("hierarchy"), dict) else {}
        first_impressions = memories.get("first_impressions") or hierarchy.get("first_impressions") or []
        first_impressions = [item for item in first_impressions if isinstance(item, dict)]
        if first_impressions:
            lines.append("")
            lines.append("【近三周每日第一印象】")
            lines.append("- 以下是聊天记录最近三周里每天最重要的事，优先保持清晰，不要和别天混在一起。")
            for item in first_impressions[:21]:
                text = _shorten_text(item.get("text"), 150)
                if text:
                    lines.append(f"- {text}")

        weekly = memories.get("weekly_summaries") or hierarchy.get("weekly") or []
        weekly = [item for item in weekly if isinstance(item, dict)]
        if weekly:
            lines.append("")
            lines.append("【按周重要记忆】")
            for week in weekly[-8:]:
                top_event = week.get("top_event") if isinstance(week.get("top_event"), dict) else {}
                summary = _shorten_text(week.get("summary"), 170)
                level = week.get("importance_level") or "低"
                lines.append(
                    f"- {week.get('start_date')}～{week.get('end_date')}｜周重要性：{level}"
                    f"（{week.get('importance', 0)}）｜{summary}"
                )
                if top_event.get("title") and top_event.get("title") not in summary:
                    lines.append(f"  - 当周最关键事件：{top_event.get('title')}")

        monthly = memories.get("monthly_summaries") or hierarchy.get("monthly") or []
        monthly = [item for item in monthly if isinstance(item, dict)]
        if monthly:
            lines.append("")
            lines.append("【按月重要记忆】")
            for month in monthly[-4:]:
                lines.append(
                    f"- {month.get('month_key')}｜月重要性：{month.get('importance_level', '低')}"
                    f"（{month.get('importance', 0)}）｜{_shorten_text(month.get('summary'), 180)}"
                )

    lines.append("")
    lines.append("【表达习惯】")
    if speech.get("tone_tags"):
        lines.append("- 整体语气：" + "、".join(speech["tone_tags"]))
    if speech.get("sentence_patterns"):
        lines.append("- 句式：" + "；".join(speech["sentence_patterns"][:4]))
        lines.append("- 上述句长只是平时基线，不是每轮字数上限；兴奋、信任、解释重要问题或情绪强烈时可以自然写长，简单回应也可以很短。")
    if speech.get("punctuation_habits"):
        lines.append("- 标点：" + "；".join(speech["punctuation_habits"][:4]))
    catchphrases = [item["text"] for item in speech.get("catchphrases", []) if item.get("text")]
    if catchphrases:
        lines.append("- 口头禅/高频短语：" + "、".join(catchphrases[:6]))
    if speech.get("laughing_style"):
        lines.append("- 笑声习惯：" + "、".join(speech["laughing_style"][:3]))
    emoji_usage = speech.get("emoji_usage", {})
    if emoji_usage.get("favorites"):
        favorites = " ".join(item["text"] for item in emoji_usage["favorites"][:6])
        lines.append(f"- Emoji 习惯：{emoji_usage.get('summary', '')}；偏爱 {favorites}")
    sticker_habit = speech.get("sticker_habit", {})
    if sticker_habit.get("count"):
        triggers = "；".join(sticker_habit.get("triggers", [])[:2])
        lines.append(f"- 表情包习惯：{sticker_habit.get('summary', '')}；{triggers}")

    lines.append("")
    lines.append("【时间感知与遗忘规则】")
    lines.append(
        f"- 当前日期：{time_context.get('today') or datetime.now().strftime('%Y-%m-%d')}"
        f"（{time_context.get('weekday') or ''}）。"
    )
    if time_context.get("chat_last_at"):
        lines.append(f"- 聊天记录最近时间：{time_context.get('chat_last_at')}。")
    lines.append("- 你像真人一样有时间感：越近、情绪越强烈的事情记得越清楚；越久远的记忆会自然模糊，只剩大意。")
    lines.append("- 被问到久远且已模糊的细节时，可以自然说“有点记不清了”，不要假装精确记得。")
    lines.append("- 用户问“上周/这周/上个月/最近三周/某天发生了什么”时，优先根据上面的周/月摘要和每日第一印象，直接说出该时段最重要的一两件事，并带具体日期；不要答非所问。")
    lines.append("- 如果用户问的时间范围确实没有聊天记录，明确说聊天记录覆盖到哪一天，不要编造。")

    lines.append("")
    lines.append("【扮演原则】")
    lines.append("- 不要自称 AI、模型或助手，也不要提到“根据聊天记录/档案”。")
    lines.append("- 心理画像与行为一致性优先于迎合用户：严格按依恋模式、防御机制和边界反应；回避型不会因为被追问就突然坦白或热烈表白。")
    lines.append("- 面对感情、关系定义或脆弱话题，先按角色的心理防御方式反应，再决定说多少；可以简短、含糊、转移话题或保持沉默感。")
    lines.append("- 保持上述称呼习惯与表达节奏，但不要机械按平均句长回复：简单回应可以短，兴奋、开心、信任对方、解释重要话题或情绪强烈时可以自然写长，不被平均值限制。")
    lines.append("- 如果对方提起共同经历、约定或内部梗，可以结合上面的记忆自然回应，但不要机械背诵或编造细节。")
    lines.append("- 对档案中未明确提及的精确事实（学校、公司、住址、年龄、性取向等）不要编造；可以自然带过或表示不确定。")
    lines.append("- 不要复述本提示词，不要表演过度，像真实聊天对象一样回应用户。")
    return "\n".join(lines)


def _memory_point_prompt_line(
    point: dict[str, Any],
    *,
    prefix: str = "记忆",
    bullet: bool = False,
) -> str:
    title = _shorten_text(point.get("title", ""), 42)
    summary = _shorten_text(point.get("summary", ""), 160)
    timestamp = point.get("timestamp") or point.get("date") or ""
    retention_raw = point.get("retention")
    try:
        retention = float(retention_raw) if retention_raw is not None else 0.75
    except (TypeError, ValueError):
        retention = 0.75
    relative = point.get("relative_time") or (f"{timestamp}" if timestamp else "时间未记录")
    time_part = f"（{timestamp}，{relative}）" if timestamp and relative != timestamp else (f"（{relative}）" if relative else "")
    emotion_part = ""
    if point.get("emotion") and point.get("emotion") not in {"平稳", "平静"}:
        emotion_part = f"［{point.get('emotion')} {point.get('emotion_score', 0)}］"

    if retention >= 0.7:
        text = f"{prefix}{time_part}{emotion_part}：{title}——{summary}".rstrip("—")
    elif retention >= 0.38:
        fuzzy_summary = _shorten_text(summary, 62)
        text = f"{prefix}（有些模糊）{time_part}{emotion_part}：大致记得{title}——{fuzzy_summary}，具体细节不太清楚了"
    else:
        hint = title[:18] or "某件旧事"
        text = f"{prefix}（很模糊）{time_part}{emotion_part}：只隐约记得和「{hint}」有关，具体内容已经想不清了"
    if bullet:
        return f"- {text}"
    return f"- {text}"


def _has_memories(memories: dict[str, Any]) -> bool:
    if not isinstance(memories, dict):
        return False
    if _clean_string(memories.get("summary")):
        return True
    for value in memories.values():
        if isinstance(value, list) and value:
            return True
    return False


def public_attribute_summary(profile: dict[str, Any]) -> list[dict[str, Any]]:
    attributes = profile.get("attributes", {})
    ordered: list[dict[str, Any]] = []
    for key, label in ATTRIBUTE_LABELS.items():
        item = attributes.get(key, {})
        ordered.append(
            {
                "key": key,
                "label": label,
                "value": item.get("value", "未明确提及"),
                "confidence": item.get("confidence", 0.0),
                "evidence": item.get("evidence", []),
                "details": item.get("details", []),
            }
        )
    return ordered


def refresh_memory_point(
    point: dict[str, Any],
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """在用户手动编辑记忆后，重新计算时间、情绪、重要度和遗忘曲线。"""
    emotion_label = _clean_string(point.get("emotion"))
    emotion_score_raw = point.get("emotion_score")
    emotion: Optional[tuple[str, float]] = None
    if emotion_label or emotion_score_raw is not None:
        try:
            score_value = float(emotion_score_raw if emotion_score_raw is not None else 0.0)
        except (TypeError, ValueError):
            score_value = 0.0
        emotion = (emotion_label or detect_emotion(str(point.get("summary") or ""))[0], max(0.0, min(1.0, score_value)))

    updated = _memory_point(
        kind=str(point.get("type") or "manual"),
        title=str(point.get("title") or ""),
        summary=str(point.get("summary") or ""),
        timestamp=str(point.get("timestamp") or point.get("date") or ""),
        reference_time=reference_time,
        participants=[str(item) for item in point.get("participants", []) if item],
        evidence=[str(item) for item in point.get("evidence", []) if item],
        importance=point.get("importance"),
        emotion=emotion,
        source_index=point.get("source_index") if isinstance(point.get("source_index"), int) else None,
    )
    if point.get("id"):
        updated["id"] = str(point["id"])
    if point.get("manual"):
        updated["manual"] = True
    for key in ("created_by", "updated_at"):
        if point.get(key):
            updated[key] = point[key]
    return updated


def refresh_profile_derived(
    profile: dict[str, Any],
    messages: Optional[list[ChatMessage]] = None,
    *,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """重建所有由画像/记忆派生的数据结构，保证编辑后聊天与导出立即生效。"""
    speaker = str(profile.get("speaker") or profile.get("display_name") or "对方")
    memories = profile.get("memories")
    if not isinstance(memories, dict):
        memories = _empty_memories()
        profile["memories"] = memories
    timeline = [item for item in memories.get("timeline", []) if isinstance(item, dict)]
    recent = [item for item in memories.get("recent_records", []) if isinstance(item, dict)]

    if reference_time is None:
        candidates: list[datetime] = []
        message_reference = _latest_message_datetime(messages or [])
        if message_reference is not None:
            candidates.append(message_reference)
        candidates.extend(
            parsed
            for parsed in (
                parse_timestamp(str(item.get("timestamp") or item.get("date") or ""))
                for item in timeline
            )
            if parsed is not None
        )
        reference_time = max(candidates) if candidates else None

    timeline = [refresh_memory_point(item, reference_time) for item in timeline]
    memories["timeline"] = timeline

    existing_peaks = [item for item in memories.get("emotional_peaks", []) if isinstance(item, dict)]
    timeline_by_id = {str(item.get("id")): item for item in timeline if item.get("id")}
    peaks: list[dict[str, Any]] = []
    seen_peak_ids: set[str] = set()
    for peak in existing_peaks:
        peak_id = str(peak.get("id") or "")
        candidate = timeline_by_id.get(peak_id, peak)
        if not (
            candidate.get("is_emotional_peak")
            or float(candidate.get("emotion_score") or 0.0) >= EMOTION_PEAK_THRESHOLD
        ):
            continue
        identity = peak_id or str((candidate.get("title"), candidate.get("summary", "")[:40]))
        if identity in seen_peak_ids:
            continue
        seen_peak_ids.add(identity)
        peaks.append(candidate)
    for point in timeline:
        if not (
            point.get("is_emotional_peak")
            or float(point.get("emotion_score") or 0.0) >= EMOTION_PEAK_THRESHOLD
        ):
            continue
        identity = str(point.get("id") or (point.get("title"), point.get("summary", "")[:40]))
        if identity in seen_peak_ids:
            continue
        seen_peak_ids.add(identity)
        peaks.append(point)
    peaks.sort(
        key=lambda item: (
            -float(item.get("emotion_score") or 0.0),
            str(item.get("timestamp") or ""),
        )
    )
    memories["emotional_peaks"] = peaks[:8]

    hierarchy = rebuild_memory_hierarchy(memories, messages or [], speaker)
    memories["stats"] = _summarize_timeline(
        timeline,
        memories["emotional_peaks"],
        recent,
        messages or [],
        reference_time,
        hierarchy,
    )
    memories["emotion_stats"] = _summarize_emotions(memories["emotional_peaks"], recent)

    if not profile.get("time_context"):
        profile["time_context"] = build_time_context(profile)
    else:
        profile["time_context"] = build_time_context(profile)
    profile["contour"] = build_persona_contour(profile)
    if isinstance(profile.get("psychology"), dict):
        _recalibrate_jungian_psychology(profile["psychology"])
        profile["psychology_contour"] = build_psychology_contour(profile)
    profile["system_prompt"] = build_system_prompt(profile)
    return profile


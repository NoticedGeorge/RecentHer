from __future__ import annotations

import csv
import html
import io
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from .models import ChatMessage, ParseError, ParseResult
from .noise import detect_typo_noise


MAX_UPLOAD_BYTES = 30 * 1024 * 1024

DATE_PATTERN = (
    r"(?:\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})"
)
TIME_PATTERN = r"\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?"
TIMESTAMP_PATTERN = rf"{DATE_PATTERN}(?:[ T,，]+{TIME_PATTERN})?"

BRACKET_HEADER_RE = re.compile(
    rf"^[\[\(【](?P<ts>{TIMESTAMP_PATTERN})[\]\)】]\s*(?P<rest>.+)$"
)
TIMESTAMP_PREFIX_RE = re.compile(rf"^(?P<ts>{TIMESTAMP_PATTERN})\s+(?P<rest>.+)$")
TIMESTAMP_ONLY_RE = re.compile(rf"^(?P<ts>{TIMESTAMP_PATTERN})\s*$")
SPEAKER_TIMESTAMP_RE = re.compile(
    rf"^(?P<speaker>[^:：]{{1,40}}?)\s+(?P<ts>{TIMESTAMP_PATTERN})\s*$"
)
COLON_LINE_RE = re.compile(r"^(?P<speaker>[^:：]{1,36})[:：]\s*(?P<content>.+)$")
PUBLIC_ID_SUFFIX_RE = re.compile(r"\s*[\(（<\[][^\)）>\]]{1,24}[\)）>\]]\s*$")

CQ_CODE_RE = re.compile(r"\[CQ:([A-Za-z0-9_]+)(?:,([^\]]*))?\]")
UNICODE_EMOJI_RE = re.compile(
    "(?:[\U0001f1e6-\U0001f1ff]{2}|"
    "[\U0001f300-\U0001faff\u2600-\u27bf]"
    "(?:[\ufe0f\u200d\U0001f3fb-\U0001f3ff]"
    "[\U0001f300-\U0001faff\u2600-\u27bf])*)"
)
BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]]{1,12})\]")

MEDIA_PLACEHOLDERS = {
    "图片",
    "照片",
    "image",
    "photo",
    "pic",
    "语音",
    "视频",
    "文件",
    "位置",
    "链接",
    "红包",
    "转账",
    "video",
    "voice",
    "file",
    "location",
}
STICKER_PLACEHOLDERS = {
    "动画表情",
    "贴纸",
    "表情",
    "sticker",
    "gif",
    "meme",
}

SYSTEM_LINE_PREFIXES = (
    "消息记录",
    "聊天记录",
    "导出时间",
    "以下为新消息",
    "====",
    "----",
    "——",
    "[系统消息]",
    "[系统]",
    "系统消息",
    "你已添加",
    "你撤回",
    "对方撤回",
)
COLON_FALSE_SPEAKERS = {
    "注意",
    "提示",
    "说明",
    "备注",
    "标题",
    "时间",
    "日期",
    "链接",
    "地址",
    "文件",
    "发送者",
    "接收者",
    "内容",
    "消息",
    "规则",
    "公告",
}

SENDER_KEYS = (
    "speaker",
    "sender",
    "senderUin",
    "sender_uin",
    "from",
    "author",
    "nickname",
    "nickName",
    "sendNickName",
    "sendMemberName",
    "senderName",
    "fromName",
    "from_name",
    "displayName",
    "display_name",
    "userName",
    "username",
    "userId",
    "user_id",
    "uin",
    "address",
    "contact",
    "contactName",
    "contact_name",
    "phoneNumber",
    "phone",
    "msisdn",
    "peer",
    "conversation",
    "name",
    "talker",
    "发送者",
    "发送人",
    "发言人",
    "昵称",
    "用户",
)
CONTENT_KEYS = (
    "content",
    "text",
    "message",
    "msg",
    "body",
    "raw_message",
    "textContent",
    "sms",
    "message_body",
    "消息",
    "内容",
    "正文",
    "聊天内容",
)
TIME_KEYS = (
    "timestamp",
    "time",
    "datetime",
    "date",
    "date_unixtime",
    "date_sent",
    "readable_date",
    "received",
    "createTime",
    "created_at",
    "sendTime",
    "发送时间",
    "时间",
    "日期",
)

HTML_HEADER_SENDER = {"sender", "from", "speaker", "author", "name", "昵称", "发送者", "发送人", "用户"}
HTML_HEADER_CONTENT = {"content", "message", "text", "msg", "消息", "内容", "正文", "聊天内容"}


def decode_bytes(data: bytes) -> tuple[str, str]:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ParseError(f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 限制")
    if not data:
        raise ParseError("文件内容为空")

    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"

    null_ratio = data[:4096].count(b"\x00") / max(1, len(data[:4096]))
    candidates = ["utf-8"]
    if null_ratio > 0.08:
        candidates += ["utf-16-le", "utf-16-be"]
    candidates += ["gb18030", "big5"]

    for encoding in candidates:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ParseError("无法识别文件编码，请转换为 UTF-8 或 GB18030 后重试")


def parse_chat_bytes(
    data: bytes, filename: Optional[str] = None
) -> ParseResult:
    text, encoding = decode_bytes(data)
    result = parse_chat_text(text, filename=filename)
    result.encoding = encoding
    return result


def parse_chat_text(text: str, filename: Optional[str] = None) -> ParseResult:
    if not text or not text.strip():
        raise ParseError("聊天内容为空")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    suffix = Path(filename or "").suffix.lower()
    stripped = normalized.lstrip()
    result = _parse_chat_text_normalized(normalized, suffix, stripped)
    return _filter_typo_noise(result)


def _parse_chat_text_normalized(
    normalized: str,
    suffix: str,
    stripped: str,
) -> ParseResult:

    if suffix in {".json", ".jsonl", ".ndjson"} or stripped[:1] in {"{", "["}:
        if suffix in {".jsonl", ".ndjson"} or _looks_like_jsonl(normalized):
            return _parse_jsonl(normalized)
        try:
            payload = json.loads(normalized)
        except json.JSONDecodeError as exc:
            if suffix in {".json", ".jsonl", ".ndjson"}:
                raise ParseError(f"JSON 解析失败: 第 {exc.lineno} 行第 {exc.colno} 列") from exc
            payload = None
        if payload is not None:
            return _parse_json_payload(payload)

    if suffix in {".html", ".htm"} or _looks_like_html(stripped):
        return _parse_html(normalized)

    if suffix == ".xml" or (stripped.startswith("<?xml") and "<" in stripped):
        try:
            return _parse_xml(normalized)
        except (ET.ParseError, ValueError):
            if suffix == ".xml":
                raise ParseError("XML 结构无法识别")

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else _detect_delimiter(normalized)
        return _parse_delimited(normalized, delimiter)

    if suffix not in {".txt", ".log", ".md", ""}:
        detected = _try_delimited(normalized)
        if detected:
            return detected
    else:
        detected = _try_delimited(normalized)
        if detected:
            return detected

    return _parse_lines(normalized)


def _filter_typo_noise(result: ParseResult) -> ParseResult:
    kept: list[ChatMessage] = []
    ignored: list[dict[str, str]] = []
    for message in result.messages:
        if message.message_type in {"image", "sticker", "emoji"} or (
            message.content.startswith("[") and message.content.endswith("]")
        ):
            kept.append(message)
            continue
        noise = detect_typo_noise(message.content)
        if noise is None:
            kept.append(message)
            continue
        ignored.append(
            {
                "speaker": message.speaker,
                "content": message.content[:60],
                "reason": noise.get("reason", "疑似手误"),
            }
        )

    result.messages = kept
    for index, message in enumerate(kept):
        message.index = index
    result.ignored_noise_count = len(ignored)
    result.ignored_noise_examples = ignored[:5]
    if ignored:
        result.warnings.append(f"已忽略 {len(ignored)} 条疑似手误/乱码消息")
    if not kept:
        raise ParseError("没有识别到有效聊天消息（已过滤疑似手误或乱码）")
    return result


def _looks_like_jsonl(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    sample = lines[: min(20, len(lines))]
    dict_lines = 0
    for line in sample:
        if not line.startswith("{"):
            return False
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                dict_lines += 1
        except json.JSONDecodeError:
            return False
    return dict_lines >= max(1, len(sample) - 1)


def _looks_like_html(text: str) -> bool:
    lowered = text[:2000].lower()
    return any(token in lowered for token in ("<!doctype html", "<html", "<table", "<body"))


def _try_delimited(text: str) -> Optional[ParseResult]:
    sample_lines = [line for line in text.splitlines() if line.strip()][:8]
    if not sample_lines:
        return None
    for delimiter in ("\t", ",", ";"):
        if delimiter not in sample_lines[0]:
            continue
        try:
            rows = list(csv.reader(io.StringIO("\n".join(sample_lines)), delimiter=delimiter))
        except csv.Error:
            continue
        if not rows:
            continue
        header = [_normalize_header(cell) for cell in rows[0]]
        if _header_has_sender_content(header):
            return _parse_delimited(text, delimiter)
    return None


def _detect_delimiter(text: str) -> str:
    sample = "\n".join([line for line in text.splitlines() if line.strip()][:12])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        return dialect.delimiter
    except csv.Error:
        counts = {delimiter: sample.count(delimiter) for delimiter in (",", "\t", ";", "|")}
        return max(counts, key=counts.get) if max(counts.values(), default=0) > 0 else ","


def _parse_delimited(text: str, delimiter: str) -> ParseResult:
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error as exc:
        raise ParseError(f"CSV/TSV 格式错误: {exc}") from exc
    if not rows:
        raise ParseError("CSV/TSV 文件为空")

    header_index = -1
    sender_index = time_index = content_index = -1
    for index, row in enumerate(rows[:5]):
        normalized = [_normalize_header(cell) for cell in row]
        if _header_has_sender_content(normalized):
            header_index = index
            sender_index = _find_header_index(normalized, _sender_synonyms())
            content_index = _find_header_index(normalized, _content_synonyms())
            time_index = _find_header_index(normalized, _time_synonyms())
            break

    if header_index < 0:
        return _parse_lines(text)

    messages: list[ChatMessage] = []
    dropped = 0
    for row in rows[header_index + 1 :]:
        if not any(cell.strip() for cell in row):
            continue
        sender = row[sender_index].strip() if sender_index < len(row) else ""
        content = row[content_index].strip() if content_index < len(row) else ""
        raw_time = row[time_index].strip() if 0 <= time_index < len(row) else ""
        sender = _clean_speaker(sender)
        if not sender or not content:
            dropped += 1
            continue
        normalized_content, message_type, sticker = classify_content(content)
        messages.append(
            ChatMessage(
                index=len(messages),
                speaker=sender,
                content=normalized_content,
                timestamp=normalize_timestamp(raw_time) if raw_time else None,
                message_type=message_type,
                sticker=sticker,
                raw=content,
            )
        )

    if not messages:
        raise ParseError("CSV/TSV 中没有可识别的消息行")
    warnings = [f"跳过 {dropped} 行缺少发送者或内容的记录"] if dropped else []
    return ParseResult(
        messages=messages,
        format_detected="csv" if delimiter == "," else "tsv",
        warnings=warnings,
        dropped_lines=dropped,
        total_lines=len(rows),
    )


def _normalize_header(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value.strip().lstrip("\ufeff").lower())


def _sender_synonyms() -> set[str]:
    return {_normalize_header(item) for item in SENDER_KEYS} | {
        "发送者",
        "发送人",
        "发言人",
        "用户",
        "昵称",
    }


def _content_synonyms() -> set[str]:
    return {_normalize_header(item) for item in CONTENT_KEYS} | {
        "内容",
        "消息",
        "正文",
        "聊天内容",
    }


def _time_synonyms() -> set[str]:
    return {_normalize_header(item) for item in TIME_KEYS} | {"时间", "日期", "发送时间"}


def _header_has_sender_content(header: Iterable[str]) -> bool:
    values = set(header)
    return bool(values & _sender_synonyms()) and bool(values & _content_synonyms())


def _find_header_index(header: list[str], synonyms: set[str]) -> int:
    for index, cell in enumerate(header):
        if cell in synonyms:
            return index
    return -1


def _parse_jsonl(text: str) -> ParseResult:
    messages: list[ChatMessage] = []
    warnings: list[str] = []
    dropped = 0
    total = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        clean = line.strip()
        if not clean:
            continue
        total += 1
        try:
            payload = json.loads(clean)
        except json.JSONDecodeError:
            dropped += 1
            continue
        candidates = _collect_message_dicts(payload)
        if not candidates:
            dropped += 1
            continue
        for record in candidates:
            message = _message_from_json_record(record)
            if message is None:
                dropped += 1
            else:
                messages.append(message)
    if not messages:
        raise ParseError("JSONL 中没有可识别的聊天消息")
    if dropped:
        warnings.append(f"跳过 {dropped} 条无法识别的 JSONL 记录")
    for index, message in enumerate(messages):
        message.index = index
    return ParseResult(
        messages=messages,
        format_detected="jsonl",
        warnings=warnings,
        dropped_lines=dropped,
        total_lines=total,
    )


def _parse_json_payload(payload: Any) -> ParseResult:
    records = _collect_message_dicts(payload)
    if not records:
        raise ParseError(
            "JSON 中没有找到消息数组（需要包含发送者与内容字段，如 messages/chat/data）"
        )
    messages: list[ChatMessage] = []
    dropped = 0
    for record in records:
        message = _message_from_json_record(record)
        if message is None:
            dropped += 1
        else:
            messages.append(message)
    if not messages:
        raise ParseError("JSON 消息记录缺少发送者或内容，无法解析")
    for index, message in enumerate(messages):
        message.index = index

    format_name = "json"
    first = records[0] if records else {}
    is_telegram = "from_id" in first or (
        "from" in first and first.get("type") == "message" and "date" in first
    )
    if is_telegram:
        format_name = "json (telegram)"
    elif isinstance(first.get("author"), dict):
        format_name = "json (discord)"
    warnings = [f"跳过 {dropped} 条缺少发送者或内容的记录"] if dropped else []
    return ParseResult(
        messages=messages,
        format_detected=format_name,
        warnings=warnings,
        dropped_lines=dropped,
        total_lines=len(records),
    )


def _collect_message_dicts(value: Any, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 5:
        return []
    if isinstance(value, list):
        direct = [item for item in value if isinstance(item, dict)]
        if direct and sum(1 for item in direct if _looks_like_message(item)) >= max(
            1, len(direct) // 2
        ):
            return direct
        collected: list[dict[str, Any]] = []
        for item in value:
            collected.extend(_collect_message_dicts(item, depth + 1))
        return collected
    if isinstance(value, dict):
        if _looks_like_message(value):
            return [value]
        nested_message = value.get("message")
        if isinstance(nested_message, dict) and _looks_like_message(nested_message):
            merged = {key: val for key, val in value.items() if key != "message"}
            merged.update(nested_message)
            return [merged]
        for key in ("messages", "chat", "data", "records", "items", "history", "logs", "result"):
            nested = value.get(key)
            if isinstance(nested, (list, dict)):
                found = _collect_message_dicts(nested, depth + 1)
                if found:
                    return found
        collected = []
        for nested in value.values():
            if isinstance(nested, (list, dict)):
                found = _collect_message_dicts(nested, depth + 1)
                if found:
                    collected.extend(found)
        return collected
    return []


def _looks_like_message(record: dict[str, Any]) -> bool:
    has_sender = any(key in record for key in SENDER_KEYS)
    if not has_sender and isinstance(record.get("author"), dict):
        has_sender = True
    has_content = any(key in record for key in CONTENT_KEYS)
    has_media = any(
        key in record
        for key in ("photo", "image", "sticker", "media", "media_type", "attachments", "file")
    )
    return has_sender and (has_content or has_media)


def _message_from_json_record(record: dict[str, Any]) -> Optional[ChatMessage]:
    if record.get("is_system") is True or record.get("system") is True:
        return None

    sender_value: Any = None
    for key in SENDER_KEYS:
        if key in record and record[key] not in (None, ""):
            sender_value = record[key]
            break
    sender = _extract_sender_value(sender_value)
    if not sender:
        return None

    content_value: Any = None
    for key in CONTENT_KEYS:
        if key in record and record[key] not in (None, ""):
            content_value = record[key]
            break
    content = _extract_json_content(content_value)
    sticker = None
    if not content:
        content, sticker = _extract_json_media_label(record)
    if not content:
        return None

    timestamp_value = None
    for key in TIME_KEYS:
        if key in record and record[key] not in (None, ""):
            timestamp_value = record[key]
            break
    timestamp = normalize_timestamp(timestamp_value) if timestamp_value is not None else None
    normalized_content, message_type, sticker_label = classify_content(content)
    return ChatMessage(
        index=0,
        speaker=sender,
        content=normalized_content,
        timestamp=timestamp,
        message_type=message_type,
        sticker=sticker or sticker_label,
        raw=content,
    )


def _extract_sender_value(value: Any) -> str:
    if isinstance(value, dict):
        for key in (
            "name",
            "nickname",
            "displayName",
            "username",
            "userName",
            "id",
        ):
            if value.get(key) not in (None, ""):
                return _clean_speaker(str(value[key]))
        return ""
    if value is None:
        return ""
    return _clean_speaker(str(value))


def _extract_json_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in {"image", "photo"}:
                    parts.append("[图片]")
                elif item_type in {"sticker", "custom_emoji"}:
                    parts.append("[动画表情]")
                elif item.get("text") not in (None, ""):
                    parts.append(str(item["text"]))
                elif item.get("emoji") not in (None, ""):
                    parts.append(str(item["emoji"]))
        return "".join(parts).strip()
    if isinstance(value, dict):
        for key in ("text", "content", "message", "body"):
            if value.get(key) not in (None, ""):
                return _extract_json_content(value[key])
        item_type = str(value.get("type", "")).lower()
        if item_type in {"image", "photo"}:
            return "[图片]"
        if item_type in {"sticker", "custom_emoji"}:
            return "[动画表情]"
    return ""


def _extract_json_media_label(record: dict[str, Any]) -> tuple[str, Optional[str]]:
    sticker = record.get("sticker")
    if sticker:
        emoji = ""
        if isinstance(sticker, dict):
            emoji = str(sticker.get("emoji") or sticker.get("name") or "").strip()
        return ("[动画表情]", f"[动画表情:{emoji}]" if emoji else "[动画表情]")
    media_type = str(record.get("media_type") or "").lower()
    if "sticker" in media_type:
        return "[动画表情]", "[动画表情]"
    if any(key in record for key in ("photo", "image")) or "photo" in media_type:
        return "[图片]", None
    attachments = record.get("attachments")
    if isinstance(attachments, list):
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            kind = str(attachment.get("type") or attachment.get("mime_type") or "").lower()
            if "image" in kind or "photo" in kind:
                return "[图片]", None
            if "sticker" in kind:
                return "[动画表情]", "[动画表情]"
    if record.get("file"):
        return "[文件]", None
    return "", None


def _parse_xml(text: str) -> ParseResult:
    root = ET.fromstring(text)
    messages: list[ChatMessage] = []
    dropped = 0
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1].lower()
        if tag not in {"message", "msg", "chatmessage", "record", "item", "sms"}:
            continue
        attributes = {key.lower(): value for key, value in element.attrib.items()}
        children = {child.tag.rsplit("}", 1)[-1].lower(): (child.text or "").strip() for child in element}
        record = {**children, **attributes}
        message = _message_from_json_record(record)
        if message:
            messages.append(message)
        else:
            dropped += 1
    if not messages:
        raise ParseError("XML 中没有找到 message/msg 节点")
    for index, message in enumerate(messages):
        message.index = index
    return ParseResult(
        messages=messages,
        format_detected="xml",
        warnings=[f"跳过 {dropped} 条缺少发送者或内容的节点"] if dropped else [],
        dropped_lines=dropped,
        total_lines=len(messages) + dropped,
    )


def _parse_html(text: str) -> ParseResult:
    cleaned = re.sub(
        r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(r"</t[dh]\s*>", "\t", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</tr\s*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<br\s*/?>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</(?:p|div|li|h[1-6])\s*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = html.unescape(cleaned)

    converted_lines: list[str] = []
    header_skipped = False
    for line in cleaned.splitlines():
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split("\t")]
        cells = [cell for cell in cells if cell]
        if len(cells) >= 3 and re.match(rf"^{TIMESTAMP_PATTERN}$", cells[0]):
            converted_lines.append(f"{cells[0]} {cells[1]}: {cells[2]}")
        elif len(cells) >= 2 and not header_skipped:
            normalized = [_normalize_header(cell) for cell in cells]
            if _header_has_sender_content(normalized):
                header_skipped = True
                continue
            converted_lines.append(line)
        else:
            converted_lines.append(line)
    return _parse_lines("\n".join(converted_lines), format_name="html")


def _parse_lines(text: str, format_name: str = "text") -> ParseResult:
    lines = text.splitlines()
    messages: list[ChatMessage] = []
    current: Optional[ChatMessage] = None
    current_has_content = False
    pending_speaker: Optional[str] = None
    pending_ts: Optional[str] = None
    dropped = 0

    def flush() -> None:
        nonlocal current, current_has_content, pending_speaker, pending_ts
        if current is not None:
            current.content = current.content.strip()
            if not current.content and pending_speaker:
                current.speaker = pending_speaker
                current.timestamp = pending_ts
            if current.content:
                normalized, message_type, sticker = classify_content(current.content)
                current.content = normalized
                current.message_type = message_type
                current.sticker = sticker or current.sticker
                current.index = len(messages)
                messages.append(current)
        current = None
        current_has_content = False
        pending_speaker = None
        pending_ts = None

    def start_message(speaker: str, content: str, timestamp: Optional[str], raw: str) -> None:
        nonlocal current, current_has_content
        flush()
        current = ChatMessage(
            index=0,
            speaker=speaker,
            content=content,
            timestamp=timestamp,
            raw=raw,
        )
        current_has_content = bool(content.strip())

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip("\ufeff").rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if _is_system_line(stripped):
            if current is not None:
                flush()
            dropped += 1
            continue

        header = _parse_line_header(stripped)
        if header is not None:
            kind = header["kind"]
            if kind == "speaker_header":
                flush()
                pending_speaker = header["speaker"]
                pending_ts = header["timestamp"]
                current = ChatMessage(
                    index=0,
                    speaker=pending_speaker,
                    content="",
                    timestamp=pending_ts,
                    source_line=line_number,
                    raw=stripped,
                )
                current_has_content = False
                continue
            start_message(
                speaker=header["speaker"],
                content=header["content"],
                timestamp=header["timestamp"],
                raw=stripped,
            )
            if current is not None:
                current.source_line = line_number
            continue

        if current is not None:
            separator = "\n" if current.content else ""
            current.content = f"{current.content}{separator}{stripped}"
            current_has_content = True
        else:
            dropped += 1

    flush()
    if not messages:
        raise ParseError(
            "没有识别到聊天消息。请确认文件包含“发送者 + 内容”行，或使用 JSON/CSV 导出格式。"
        )

    format_detected = format_name
    if format_name == "text":
        format_detected = _detect_text_format(messages)
    warnings: list[str] = []
    if dropped:
        warnings.append(f"跳过 {dropped} 行系统提示或无法归属的内容")
    return ParseResult(
        messages=messages,
        format_detected=format_detected,
        warnings=warnings,
        dropped_lines=dropped,
        total_lines=len(lines),
    )


def _parse_line_header(line: str) -> Optional[dict[str, Any]]:
    timestamp: Optional[str] = None
    rest = ""

    bracket_match = BRACKET_HEADER_RE.match(line)
    prefix_match = TIMESTAMP_PREFIX_RE.match(line)
    if bracket_match:
        timestamp = normalize_timestamp(bracket_match.group("ts"))
        rest = bracket_match.group("rest").strip()
    elif prefix_match:
        timestamp = normalize_timestamp(prefix_match.group("ts"))
        rest = prefix_match.group("rest").strip()
    else:
        timestamp_only = TIMESTAMP_ONLY_RE.match(line)
        if timestamp_only:
            return None
        speaker_time = SPEAKER_TIMESTAMP_RE.match(line)
        if speaker_time:
            speaker = _clean_speaker(speaker_time.group("speaker"))
            return {
                "kind": "speaker_header",
                "speaker": speaker,
                "timestamp": normalize_timestamp(speaker_time.group("ts")),
            }

    if timestamp is not None:
        rest = re.sub(r"^[-–—]+\s*", "", rest)
        if not rest:
            return None
        inline = _split_speaker_content(rest)
        if inline is not None:
            speaker, content = inline
            if _is_system_speaker(speaker):
                return None
            return {
                "kind": "message",
                "speaker": speaker,
                "content": content,
                "timestamp": timestamp,
            }
        if _looks_like_speaker_only(rest):
            return {
                "kind": "speaker_header",
                "speaker": _clean_speaker(rest),
                "timestamp": timestamp,
            }
        # 兼容 “2024-01-01 12:00:00 张三 你好”
        parts = rest.split(None, 1)
        if len(parts) == 2 and _looks_like_speaker_only(parts[0]):
            return {
                "kind": "message",
                "speaker": _clean_speaker(parts[0]),
                "content": parts[1].strip(),
                "timestamp": timestamp,
            }
        return None

    inline = _split_speaker_content(line)
    if inline is not None:
        speaker, content = inline
        if _is_system_speaker(speaker):
            return None
        return {
            "kind": "message",
            "speaker": speaker,
            "content": content,
            "timestamp": None,
        }
    return None


def _split_speaker_content(value: str) -> Optional[tuple[str, str]]:
    match = COLON_LINE_RE.match(value)
    if not match:
        return None
    speaker = match.group("speaker").strip()
    content = match.group("content").strip()
    if not speaker or not content:
        return None
    lowered = speaker.lower()
    if lowered.startswith(("http", "https", "ftp", "mailto")):
        return None
    if speaker.startswith("[") or speaker.startswith("CQ:"):
        return None
    if any(char in speaker for char in "，。！？,!?~～"):
        return None
    if speaker in COLON_FALSE_SPEAKERS:
        return None
    if len(speaker) > 32:
        return None
    return _clean_speaker(speaker), content


def _looks_like_speaker_only(value: str) -> bool:
    clean = value.strip()
    if not clean or len(clean) > 32:
        return False
    if re.search(r"[:：]", clean):
        return False
    if any(char in clean for char in "，。！？,!?；;"):
        return False
    if re.search(r"撤回了一条消息|添加了|开启了|拍了拍", clean):
        return False
    words = clean.split()
    if len(words) > 3:
        return False
    if re.search(r"[\u4e00-\u9fff]", clean) and len(words) >= 2:
        return False
    return True


def _is_system_line(line: str) -> bool:
    if line.startswith(SYSTEM_LINE_PREFIXES):
        return True
    if re.search(r"(?:撤回了一条消息|你已添加了|开启了朋友验证|拍了拍.{0,12}的)", line):
        return True
    return False


def _is_system_speaker(speaker: str) -> bool:
    lowered = speaker.lower()
    return lowered in {"系统", "system", "系统消息", "消息记录"} or speaker.startswith(SYSTEM_LINE_PREFIXES)


def _clean_speaker(value: str) -> str:
    speaker = re.sub(r"\s+", " ", value.strip())
    speaker = speaker.strip("<>[]【】\"'")
    speaker = PUBLIC_ID_SUFFIX_RE.sub("", speaker).strip()
    if speaker.startswith("@") and len(speaker) > 1:
        speaker = speaker[1:]
    return speaker[:60] or "未知发送者"


def _detect_text_format(messages: list[ChatMessage]) -> str:
    with_time = sum(1 for message in messages if message.timestamp)
    if with_time == 0:
        return "text (name: content)"
    if any(message.timestamp and "/" in message.timestamp for message in messages[:10]):
        return "text (whatsapp-like)"
    return "text (wechat/qq-like)"


def classify_content(content: str) -> tuple[str, str, Optional[str]]:
    normalized = content.strip()
    if not normalized:
        return normalized, "text", None

    cq_media_types: list[str] = []
    sticker_label: Optional[str] = None
    has_text = False

    def replace_cq(match: re.Match[str]) -> str:
        nonlocal has_text, sticker_label
        cq_type = match.group(1).lower()
        params = match.group(2) or ""
        if cq_type == "image":
            cq_media_types.append("image")
            return "[图片]"
        if cq_type in {"face", "bface", "mface", "marketface"}:
            cq_media_types.append("sticker")
            if cq_type in {"mface", "marketface"}:
                sticker_label = "[动画表情]"
                return "[动画表情]"
            sticker_label = "[表情]"
            return "[表情]"
        if cq_type in {"record", "video", "file"}:
            cq_media_types.append("media")
            labels = {"record": "[语音]", "video": "[视频]", "file": "[文件]"}
            return labels[cq_type]
        if cq_type == "at":
            has_text = True
            name = re.search(r"(?:name|qq)=([^,]+)", params)
            return f"@{name.group(1)}" if name else "@某人"
        return ""

    normalized = CQ_CODE_RE.sub(replace_cq, normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized).strip()
    if not normalized:
        kind = cq_media_types[-1] if cq_media_types else "text"
        return normalized, kind, sticker_label

    if CQ_CODE_RE.search(content):
        has_text = has_text or bool(re.sub(r"\[[^\]]+\]", "", normalized).strip())
        if len(cq_media_types) == 1 and not has_text:
            return normalized, cq_media_types[0], sticker_label
        if cq_media_types:
            return normalized, "mixed", sticker_label

    compact = normalized.strip()
    if re.fullmatch(r"\[(?:动画表情|贴纸)[^\]]*\]", compact):
        return normalized, "sticker", "[动画表情]"
    bracket_tokens = BRACKET_TOKEN_RE.findall(compact)
    remainder = BRACKET_TOKEN_RE.sub("", compact).strip()
    lower_tokens = [token.lower() for token in bracket_tokens]
    sticker_tokens = [token for token in lower_tokens if token in STICKER_PLACEHOLDERS]
    media_tokens = [token for token in lower_tokens if token in MEDIA_PLACEHOLDERS]
    sticker_label = None
    if sticker_tokens:
        if any("动画" in token or token in {"sticker", "gif", "meme"} for token in sticker_tokens):
            sticker_label = "[动画表情]"
        else:
            first_index = lower_tokens.index(sticker_tokens[0])
            sticker_label = f"[{bracket_tokens[first_index]}]"
    if bracket_tokens and not remainder:
        if sticker_tokens:
            return normalized, "sticker", sticker_label
        if media_tokens:
            return normalized, "image", None
        return normalized, "emoji", None
    if sticker_tokens:
        return normalized, "mixed", sticker_label
    if media_tokens and remainder:
        return normalized, "mixed", None

    visible = UNICODE_EMOJI_RE.sub("", compact).replace("\ufe0f", "").strip()
    if not visible and UNICODE_EMOJI_RE.search(compact):
        return normalized, "emoji", None

    lower = compact.lower()
    if lower in STICKER_PLACEHOLDERS:
        return normalized, "sticker", f"[{compact}]"
    if "[动画表情" in compact or "[贴纸]" in compact:
        return normalized, "mixed", "[动画表情]"
    if "sticker" in lower and len(compact) < 40:
        return normalized, "sticker", compact
    return normalized, "text", None


def normalize_timestamp(value: Any) -> Optional[str]:
    parsed = parse_timestamp(value)
    if parsed is None:
        return None if value in (None, "") else str(value).strip()
    if parsed.hour == 0 and parsed.minute == 0 and parsed.second == 0:
        raw = str(value)
        if not re.search(r"\d{1,2}:\d{2}", raw) and not re.fullmatch(r"\d{9,13}", raw):
            return parsed.strftime("%Y-%m-%d")
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def parse_timestamp(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp > 1e12:
            stamp /= 1000.0
        try:
            return datetime.fromtimestamp(stamp)
        except (OverflowError, OSError, ValueError):
            return None
    raw = str(value).strip().strip("[]()【】")
    if not raw:
        return None
    if re.fullmatch(r"\d{10}(?:\d{3})?", raw):
        return parse_timestamp(int(raw))

    candidate = raw.replace("，", ",").replace("年", "-").replace("月", "-").replace("日", "")
    candidate = candidate.replace(",", " ")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    candidate = re.sub(r"^(\d{4})/(\d{1,2})/(\d{1,2})", r"\1-\2-\3", candidate)

    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone().replace(tzinfo=None)
        return parsed
    except ValueError:
        pass

    formats = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y.%m.%d",
        "%m/%d/%y %I:%M:%S %p",
        "%m/%d/%y %I:%M %p",
        "%m/%d/%y %H:%M:%S",
        "%m/%d/%y %H:%M",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%m/%d/%Y",
        "%d/%m/%Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(candidate, fmt)
        except ValueError:
            continue
    return None


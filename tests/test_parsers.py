from __future__ import annotations

import json
from pathlib import Path

import pytest

from persona_distiller.models import ParseError
from persona_distiller.noise import detect_typo_noise
from persona_distiller.parsers import (
    classify_content,
    decode_bytes,
    normalize_timestamp,
    parse_chat_bytes,
    parse_chat_text,
)


ROOT = Path(__file__).resolve().parents[1]


def test_wechat_block_format_multiline_text_and_media() -> None:
    text = """消息记录
2025-01-02 09:30:00 张三
早上好
[图片]

2025-01-02 09:31:10 李四
早呀[微笑]

2025-01-02 09:32:00 张三
[动画表情]
"""
    result = parse_chat_text(text, filename="wechat.txt")
    assert result.format_detected.startswith("text")
    assert len(result.messages) == 3
    assert [message.speaker for message in result.messages] == ["张三", "李四", "张三"]
    assert result.messages[0].content == "早上好\n[图片]"
    assert result.messages[0].message_type == "mixed"
    assert result.messages[1].message_type == "text"
    assert result.messages[2].message_type == "sticker"
    assert result.messages[2].sticker == "[动画表情]"
    assert normalize_timestamp("2025-01-02 09:30:00") == "2025-01-02 09:30:00"


def test_inline_timestamp_and_qq_cq_codes() -> None:
    text = (
        "2025-02-01 12:01:02 小明(10001): 你好[CQ:image,file=abc.jpg]\n"
        "2025-02-01 12:02:03 小红：收到[CQ:face,id=14]\n"
        "2025-02-01 12:03:04 小明: [CQ:mface,id=7]\n"
    )
    result = parse_chat_text(text, filename="qq.txt")
    assert [item.name for item in result.participants()] == ["小明", "小红"]
    assert result.messages[0].speaker == "小明"
    assert result.messages[0].content == "你好[图片]"
    assert result.messages[0].message_type == "mixed"
    assert result.messages[1].message_type == "mixed"
    assert result.messages[1].sticker == "[表情]"
    assert result.messages[2].message_type == "sticker"


def test_generic_name_colon_text() -> None:
    text = """Alice: hello there
Bob: hi Alice
Alice: how are you?
Bob: good!
"""
    result = parse_chat_text(text)
    assert len(result.messages) == 4
    assert result.participants()[0].name in {"Alice", "Bob"}
    assert {message.speaker for message in result.messages} == {"Alice", "Bob"}


def test_csv_gbk_encoding() -> None:
    csv_text = "时间,发送者,内容\n2025-03-01 10:00:00,张三,你好\n2025-03-01 10:01:00,李四,早上好\n"
    result = parse_chat_bytes(csv_text.encode("gb18030"), filename="chat.csv")
    assert result.encoding == "gb18030"
    assert result.format_detected == "csv"
    assert len(result.messages) == 2
    assert result.messages[0].speaker == "张三"
    assert result.messages[0].timestamp == "2025-03-01 10:00:00"


def test_telegram_json_with_segments_photo_and_sticker() -> None:
    payload = {
        "name": "Chat",
        "type": "personal_chat",
        "messages": [
            {
                "id": 1,
                "type": "message",
                "date": "2025-01-01T10:00:00",
                "from": "Alice",
                "from_id": "user1",
                "text": [
                    {"type": "plain", "text": "hello "},
                    {"type": "bold", "text": "world"},
                ],
            },
            {
                "id": 2,
                "type": "message",
                "date": "2025-01-01T10:01:00",
                "from": "Bob",
                "from_id": "user2",
                "text": "",
                "photo": "photos/file.jpg",
            },
            {
                "id": 3,
                "type": "message",
                "date": "2025-01-01T10:02:00",
                "from": "Alice",
                "from_id": "user1",
                "text": "",
                "sticker": {"emoji": "😀", "file": "stickers/a.webp"},
            },
        ],
    }
    result = parse_chat_text(json.dumps(payload, ensure_ascii=False), filename="result.json")
    assert result.format_detected == "json (telegram)"
    assert len(result.messages) == 3
    assert result.messages[0].content == "hello world"
    assert result.messages[1].message_type == "image"
    assert result.messages[2].message_type == "sticker"
    assert result.messages[2].sticker == "[动画表情:😀]"
    assert [item.name for item in result.participants()] == ["Alice", "Bob"]


def test_jsonl_and_discord_shape() -> None:
    rows = [
        {"author": {"name": "Mika"}, "content": "hello", "timestamp": "2025-04-01T08:00:00Z"},
        {"author": {"name": "Ren"}, "content": "yo", "timestamp": "2025-04-01T08:01:00Z"},
    ]
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    result = parse_chat_text(text, filename="chat.jsonl")
    assert result.format_detected == "jsonl"
    assert [message.speaker for message in result.messages] == ["Mika", "Ren"]


def test_whatsapp_like_format_and_timestamp() -> None:
    text = "[12/31/23, 10:30:22 PM] Alice: Happy new year\n[12/31/23, 10:31:00 PM] Bob: Same to you\n"
    result = parse_chat_text(text)
    assert len(result.messages) == 2
    assert result.messages[0].speaker == "Alice"
    assert result.messages[0].content == "Happy new year"
    assert result.messages[0].timestamp == "2023-12-31 22:30:22"


def test_html_table_export() -> None:
    html_text = """<!doctype html><html><body><table>
    <tr><th>时间</th><th>发送者</th><th>内容</th></tr>
    <tr><td>2025-01-01 12:00:00</td><td>张三</td><td>你好<br>在吗</td></tr>
    <tr><td>2025-01-01 12:01:00</td><td>李四</td><td>在的</td></tr>
    </table></body></html>"""
    result = parse_chat_text(html_text, filename="chat.html")
    assert result.format_detected == "html"
    assert len(result.messages) == 2
    assert result.messages[0].speaker == "张三"
    assert "你好" in result.messages[0].content


def test_sms_xml_backup() -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<smses count="2">
  <sms address="+8613800000000" date="1735689600000" type="1" body="明天见" />
  <sms address="+8613900000000" date="1735689660000" type="2" body="好的" />
</smses>"""
    result = parse_chat_text(xml_text, filename="sms.xml")
    assert result.format_detected == "xml"
    assert len(result.messages) == 2
    assert result.messages[0].speaker == "+8613800000000"
    assert result.messages[0].content == "明天见"
    assert result.messages[1].content == "好的"


def test_utf16_decoding_and_timestamp_am_pm() -> None:
    text = "张三：你好\n李四：在吗\n"
    decoded, encoding = decode_bytes(text.encode("utf-16"))
    assert decoded.startswith("\ufeff") or decoded.startswith("张")
    assert encoding == "utf-16"
    assert normalize_timestamp("12/31/23, 10:30:22 PM") == "2023-12-31 22:30:22"


def test_classify_media_and_emoji_tokens() -> None:
    assert classify_content("[图片]")[1] == "image"
    assert classify_content("[动画表情]")[1] == "sticker"
    assert classify_content("[捂脸]")[1] == "emoji"
    assert classify_content("😂😂")[1] == "emoji"
    normalized, kind, sticker = classify_content("哈哈[动画表情]")
    assert kind == "mixed"
    assert sticker == "[动画表情]"
    assert normalized == "哈哈[动画表情]"


def test_empty_or_invalid_input_raises() -> None:
    with pytest.raises(ParseError):
        parse_chat_text("   ")
    with pytest.raises(ParseError):
        parse_chat_text("random text without any message structure")


def test_sample_file_parses_with_both_speakers() -> None:
    sample = (ROOT / "data" / "samples" / "chat_demo.txt").read_bytes()
    result = parse_chat_bytes(sample, filename="chat_demo.txt")
    participants = {item.name: item.message_count for item in result.participants()}
    assert participants["陈默"] >= 20
    assert participants["林夏"] >= 10
    sticker_count = sum(1 for message in result.messages if message.message_type == "sticker")
    assert sticker_count == 3


def test_typo_noise_detection_protects_valid_short_messages() -> None:
    assert detect_typo_noise("ok") is None
    assert detect_typo_noise("哈哈") is None
    assert detect_typo_noise("[动画表情]") is None
    assert detect_typo_noise("在吗") is None
    assert detect_typo_noise("q") is not None
    assert detect_typo_noise("asdfgh") is not None
    assert detect_typo_noise("zzzzzz") is not None
    assert detect_typo_noise("bcdfg") is not None


def test_typo_noise_is_filtered_consistently_across_formats() -> None:
    text_log = """2025-01-01 10:00:00 张三
今天去吃饭
2025-01-01 10:01:00 张三
asdfgh
2025-01-01 10:02:00 李四
好呀
2025-01-01 10:03:00 李四
[动画表情]
"""
    parsed_text = parse_chat_text(text_log, filename="chat.txt")
    assert len(parsed_text.messages) == 3
    assert parsed_text.ignored_noise_count == 1
    assert parsed_text.ignored_noise_examples[0]["content"] == "asdfgh"
    assert any("手误" in warning for warning in parsed_text.warnings)

    csv_text = (
        "时间,发送者,内容\n"
        "2025-01-01 10:00:00,张三,正常消息\n"
        "2025-01-01 10:01:00,李四,zxcvbn\n"
        "2025-01-01 10:02:00,李四,收到\n"
    )
    parsed_csv = parse_chat_text(csv_text, filename="chat.csv")
    assert len(parsed_csv.messages) == 2
    assert parsed_csv.ignored_noise_count == 1
    assert parsed_csv.messages[-1].content == "收到"

    jsonl_rows = [
        {"author": {"name": "Mika"}, "content": "hello", "timestamp": "2025-04-01T08:00:00Z"},
        {"author": {"name": "Mika"}, "content": "qwerty", "timestamp": "2025-04-01T08:01:00Z"},
        {"author": {"name": "Ren"}, "content": "yo", "timestamp": "2025-04-01T08:02:00Z"},
    ]
    parsed_jsonl = parse_chat_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in jsonl_rows),
        filename="chat.jsonl",
    )
    assert len(parsed_jsonl.messages) == 2
    assert parsed_jsonl.ignored_noise_count == 1


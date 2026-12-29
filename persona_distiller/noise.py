from __future__ import annotations

import re
from typing import Any, Optional


KEYBOARD_ROWS = (
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
)

SAFE_SHORT_TOKENS = {
    "ok",
    "okay",
    "hi",
    "hey",
    "hello",
    "bye",
    "yes",
    "no",
    "lol",
    "haha",
    "hahaha",
    "hehe",
    "hmm",
    "em",
    "emm",
    "emm",
    "gg",
    "nb",
    "awsl",
    "xswl",
    "yyds",
    "nmsl",
    "plmm",
    "nsdd",
    "zqsg",
    "gkd",
    "dddd",
    "gkd",
    "wtf",
    "omg",
    "lmao",
    "rofl",
    "brb",
    "btw",
    "imo",
    "tbh",
    "thx",
    "pls",
    "plz",
    "sry",
    "smh",
    "ffs",
    "idk",
    "rn",
    "asap",
    "fyi",
    "cya",
}

LAUGH_CHARS = set("哈呵嘿嘻啊哦嗯呜哇呀啦嘛吧呢")
SAFE_SINGLE_LATIN = set("aeiouknhvx")
ACCIDENTAL_SINGLE_SYMBOLS = set("`~|\\^_[]{}<>")
VOWELS = set("aeiouy")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_typo_noise(text: Any) -> Optional[dict[str, str]]:
    """识别高置信度的手误/乱码，避免误伤正常短消息与表情占位符。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("[") and raw.endswith("]") and len(raw) <= 40:
        return None

    compact = re.sub(r"\s+", "", raw)
    lowered = compact.lower()
    if lowered in SAFE_SHORT_TOKENS:
        return None

    for row in KEYBOARD_ROWS:
        for sequence in (row, row[::-1]):
            contains_run = any(
                sequence[start : start + 4] in lowered
                for start in range(max(0, len(sequence) - 3))
            )
            if contains_run:
                return {
                    "kind": "keyboard_sequence",
                    "reason": "疑似键盘连按或乱码",
                }

    if len(lowered) >= 4 and len(set(lowered)) == 1:
        char = lowered[0]
        if LATIN_RE.fullmatch(char):
            limit = 4 if char not in VOWELS else 8
            if len(lowered) >= limit:
                return {"kind": "repeated_key", "reason": "疑似重复按键"}
        elif char.isdigit() and len(lowered) >= 8:
            return {"kind": "repeated_key", "reason": "疑似重复按键"}
        elif CJK_RE.fullmatch(char):
            limit = 12 if char in LAUGH_CHARS else 6
            if len(lowered) >= limit:
                return {"kind": "repeated_char", "reason": "疑似重复输入"}

    if len(raw) == 1:
        char = raw.lower()
        if char in "qwertyuiopasdfghjklzxcvbnm" and char not in SAFE_SINGLE_LATIN:
            return {"kind": "accidental_key", "reason": "疑似单键误触"}
        if raw in ACCIDENTAL_SINGLE_SYMBOLS:
            return {"kind": "accidental_symbol", "reason": "疑似符号误触"}

    if "\ufffd" in raw and len(raw) <= 4:
        return {"kind": "encoding_noise", "reason": "疑似编码乱码"}

    latin_tokens = LATIN_RE.findall(raw)
    if latin_tokens and not CJK_RE.search(raw):
        latin_text = "".join(latin_tokens).lower()
        if (
            3 <= len(latin_text) <= 10
            and latin_text not in SAFE_SHORT_TOKENS
            and not any(char in VOWELS for char in latin_text)
            and len(set(latin_text)) >= 3
        ):
            return {"kind": "consonant_mash", "reason": "疑似无意义字母串"}
        for token in re.findall(r"[A-Za-z]+", raw):
            clean = token.lower()
            if (
                4 <= len(clean) <= 12
                and clean not in SAFE_SHORT_TOKENS
                and not any(char in VOWELS for char in clean)
                and len(set(clean)) >= 3
            ):
                return {"kind": "consonant_mash", "reason": "疑似无意义字母串"}

    return None


def is_typo_noise(text: Any) -> bool:
    return detect_typo_noise(text) is not None

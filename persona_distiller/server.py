from __future__ import annotations

import base64
import json
import mimetypes
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import __version__
from .analyzer import distill_chat
from .chat import (
    build_chat_system_prompt,
    chat_temperature,
    prepare_history,
    resolve_chat_channel,
    validate_user_message,
)
from .config import default_channel_id, public_channels
from .emotion import advance_emotion_state, blank_emotion_state, public_emotion_state
from .exporter import export_profile, safe_filename
from .features import (
    ATTRIBUTE_LABELS,
    PSYCHOLOGY_LABELS,
    build_persona_contour,
    build_psychology_contour,
    build_psychology_profile,
    build_system_prompt,
    build_time_context,
    finalize_jungian_functions,
    make_memory_point,
    refresh_memory_point,
    refresh_profile_derived,
)
from .llm import LLMError, call_chat
from .models import ParseError, ParseResult
from .noise import detect_typo_noise
from .parsers import parse_chat_bytes, parse_chat_text, parse_timestamp


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
SAMPLE_PATH = PROJECT_ROOT / "data" / "samples" / "chat_demo.txt"


class SessionStore:
    def __init__(self, max_items: int = 64, ttl_seconds: int = 7200) -> None:
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._max_items = max_items
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def put(self, value: Any) -> str:
        item_id = uuid.uuid4().hex
        with self._lock:
            self._prune_locked()
            self._items[item_id] = (time.time() + self._ttl, value)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)
        return item_id

    def get(self, item_id: str) -> Any:
        with self._lock:
            self._prune_locked()
            item = self._items.get(item_id)
            if not item:
                return None
            expires, value = item
            if expires < time.time():
                self._items.pop(item_id, None)
                return None
            return value

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [key for key, (expires, _) in self._items.items() if expires < now]
        for key in expired:
            self._items.pop(key, None)


def _sanitize_text_list(value: Any, limit: int, max_len: int) -> list[str]:
    if isinstance(value, str):
        raw_items: list[Any] = value.splitlines()
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []
    result: list[str] = []
    for raw_item in raw_items:
        text = re.sub(r"\s+", " ", str(raw_item or "")).strip()
        if not text or text in result:
            continue
        result.append(text[:max_len])
        if len(result) >= limit:
            break
    return result


def _coerce_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("置信度必须是数字") from exc
    if confidence > 1.0 and confidence <= 100.0:
        confidence /= 100.0
    return round(max(0.0, min(1.0, confidence)), 2)


def _latest_reference_time(messages: list[Any], timeline: list[dict[str, Any]]) -> Any:
    values = [
        parsed
        for parsed in (
            parse_timestamp(str(message.timestamp))
            for message in messages
            if getattr(message, "timestamp", None)
        )
        if parsed is not None
    ]
    values.extend(
        parsed
        for parsed in (
            parse_timestamp(str(point.get("timestamp") or point.get("date") or ""))
            for point in timeline
        )
        if parsed is not None
    )
    return max(values) if values else None


def _normalize_for_match(value: Any) -> str:
    text = re.sub(r"^[^：:]{1,16}[：:]", "", str(value or ""))
    return re.sub(r"[\s，。！？!?、；;：:\"'“”「」《》()（）]", "", text)


def _remove_matching_memory_strings(
    memories: dict[str, Any],
    deleted_points: list[dict[str, Any]],
) -> None:
    probes = [
        probe
        for probe in (
            _normalize_for_match(point.get("summary"))
            or _normalize_for_match(point.get("title"))
            for point in deleted_points
        )
        if len(probe) >= 3
    ]
    if not probes:
        return
    for key in (
        "facts_about_speaker",
        "facts_about_other",
        "preferences",
        "promises",
        "running_jokes",
    ):
        items = memories.get(key)
        if not isinstance(items, list):
            continue
        kept: list[Any] = []
        for item in items:
            normalized = _normalize_for_match(item)
            if any(
                probe in normalized or normalized in probe
                for probe in probes
                if len(normalized) >= 3
            ):
                continue
            kept.append(item)
        memories[key] = kept


def _sanitize_jungian_functions(raw: Any, existing: Any) -> list[dict[str, Any]]:
    keys = ["Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"]
    labels = {
        "Ni": "内倾直觉",
        "Ne": "外倾直觉",
        "Si": "内倾感觉",
        "Se": "外倾感觉",
        "Ti": "内倾思维",
        "Te": "外倾思维",
        "Fi": "内倾情感",
        "Fe": "外倾情感",
    }
    merged: dict[str, dict[str, Any]] = {}
    if isinstance(existing, list):
        for item in existing:
            if isinstance(item, dict) and str(item.get("key") or "") in keys:
                merged[str(item["key"])] = dict(item)
    incoming: list[dict[str, Any]] = []
    if isinstance(raw, list):
        incoming = [item for item in raw if isinstance(item, dict)]
    elif isinstance(raw, dict):
        for key, value in raw.items():
            if str(key) not in keys:
                continue
            if isinstance(value, dict):
                incoming.append({"key": str(key), **value})
            else:
                incoming.append({"key": str(key), "score": value})
    for item in incoming:
        key = str(item.get("key") or "")
        if key not in keys:
            continue
        base = merged.setdefault(
            key,
            {
                "key": key,
                "label": labels[key],
                "score": 48,
                "confidence": 0.3,
                "summary": "手动补充",
                "evidence": [],
                "editable": True,
            },
        )
        if "score" in item:
            try:
                score = float(item.get("score"))
            except (TypeError, ValueError):
                score = float(base.get("score") or 48)
            if 0 <= score <= 1:
                score *= 100
            base["score"] = int(max(0, min(100, round(score))))
        if "confidence" in item:
            base["confidence"] = _coerce_confidence(item.get("confidence"))
        if "summary" in item:
            base["summary"] = re.sub(r"\s+", " ", str(item.get("summary") or "")).strip()[:240]
        if "evidence" in item:
            base["evidence"] = _sanitize_text_list(item.get("evidence"), 4, 120)
    return [merged[key] for key in keys if key in merged]


class AppState:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.parses = SessionStore()
        self.analyses = SessionStore()
        self.chats = SessionStore(max_items=128, ttl_seconds=7200)


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"RecentHer/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            if str(args[0]).startswith(("GET /api/health", "GET /static")):
                return
            sys.stderr.write(f"[{self.log_date_time_string()}] {format % args}\n")

        def do_OPTIONS(self) -> None:
            self._send_empty(HTTPStatus.NO_CONTENT)

        def do_HEAD(self) -> None:
            self._head_request = True
            try:
                self.do_GET()
            finally:
                self._head_request = False

        def do_GET(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                if path == "/api/health":
                    self._json(
                        {
                            "status": "ok",
                            "name": "RecentHer",
                            "version": __version__,
                            "default_channel": default_channel_id(state.config),
                        }
                    )
                    return
                if path == "/api/channels":
                    self._json(
                        {
                            "channels": public_channels(state.config),
                            "default_channel": default_channel_id(state.config),
                            "config_path": "config/api.yaml",
                        }
                    )
                    return
                if path == "/api/sample":
                    if not SAMPLE_PATH.exists():
                        self._error(HTTPStatus.NOT_FOUND, "示例文件不存在")
                        return
                    self._json(
                        {
                            "filename": SAMPLE_PATH.name,
                            "content": SAMPLE_PATH.read_text(encoding="utf-8"),
                        }
                    )
                    return
                self._serve_static(path)
            except Exception as exc:
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"服务器内部错误: {exc}")

        def do_POST(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                if path == "/api/parse":
                    self._handle_parse(parsed.query)
                    return
                if path == "/api/analyze":
                    self._handle_analyze()
                    return
                if path == "/api/chat/session":
                    self._handle_chat_session()
                    return
                if path == "/api/chat":
                    self._handle_chat()
                    return
                if path == "/api/profile/update":
                    self._handle_profile_update()
                    return
                if path == "/api/export":
                    self._handle_export()
                    return
                self._error(HTTPStatus.NOT_FOUND, "接口不存在")
            except ParseError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
            except LLMError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"服务器内部错误: {exc}")

        def _handle_parse(self, query: str) -> None:
            max_bytes = int(state.config.get("app", {}).get("max_file_mb", 30)) * 1024 * 1024
            content_length = int(self.headers.get("Content-Length") or 0)
            if content_length <= 0:
                raise ParseError("请求内容为空")
            if content_length > max_bytes * 2:
                raise ParseError("请求超过大小限制")
            raw_body = self.rfile.read(content_length)
            content_type = (self.headers.get("Content-Type") or "").lower()

            if "application/json" in content_type:
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ParseError("JSON 请求体格式错误") from exc
                if not isinstance(payload, dict):
                    raise ParseError("请求体必须是 JSON 对象")
                filename = str(payload.get("filename") or "pasted.txt")
                if payload.get("content_base64"):
                    try:
                        data = base64.b64decode(str(payload["content_base64"]), validate=True)
                    except Exception as exc:
                        raise ParseError("content_base64 解码失败") from exc
                    result = parse_chat_bytes(data, filename=filename)
                elif isinstance(payload.get("content"), str):
                    if len(payload["content"].encode("utf-8")) > max_bytes:
                        raise ParseError(
                            f"粘贴内容超过 {max_bytes // 1024 // 1024}MB 限制"
                        )
                    result = parse_chat_text(payload["content"], filename=filename)
                    result.encoding = "utf-8 (pasted)"
                else:
                    raise ParseError("缺少 content 或 content_base64")
            else:
                params = parse_qs(query)
                filename = (params.get("filename") or ["upload.txt"])[0]
                result = parse_chat_bytes(raw_body, filename=filename)

            parse_id = state.parses.put(result)
            sample_threshold = max(
                1, int(state.config.get("app", {}).get("min_sample_messages", 1000))
            )
            summary = result.to_summary_dict(sample_threshold=sample_threshold)
            if summary.get("sample_low"):
                summary["warnings"] = [
                    *summary.get("warnings", []),
                    f"样本量偏低：当前 {summary['sample_size']} 条，低于建议的 {sample_threshold} 条；画像置信度会相应下调。",
                ]
            summary["parse_id"] = parse_id
            self._json(summary)

        def _handle_analyze(self) -> None:
            payload = self._read_json_body()
            parse_id = payload.get("parse_id")
            if parse_id:
                result = state.parses.get(str(parse_id))
                if not isinstance(result, ParseResult):
                    raise ValueError("解析会话已过期，请重新解析聊天记录")
            elif isinstance(payload.get("content"), str):
                result = parse_chat_text(
                    payload["content"], filename=str(payload.get("filename") or "pasted.txt")
                )
            else:
                raise ValueError("缺少 parse_id，请先解析聊天记录")

            speakers = payload.get("speakers")
            if not isinstance(speakers, list) or not speakers:
                raise ValueError("请至少选择一个蒸馏对象")
            channel = payload.get("channel") or default_channel_id(state.config)
            analysis = distill_chat(
                result,
                [str(speaker) for speaker in speakers],
                str(channel),
                state.config,
            )
            analysis_store = dict(analysis)
            analysis_store["_messages"] = result.messages
            analysis_id = state.analyses.put(analysis_store)
            self._json({"analysis_id": analysis_id, **analysis})

        def _handle_chat_session(self) -> None:
            payload = self._read_json_body()
            analysis_id = str(payload.get("analysis_id") or "").strip()
            analysis = self._require_analysis(analysis_id)
            speaker = str(payload.get("speaker") or "").strip()
            profile = self._find_profile(analysis, speaker)
            channel_id, channel = resolve_chat_channel(
                state.config,
                profile,
                analysis.get("meta", {}).get("channel_id"),
                payload.get("channel"),
            )
            emotion_mode = bool(payload.get("emotion_mode", True))
            session = self._new_chat_session(
                analysis_id, profile, channel_id, channel, emotion_mode=emotion_mode
            )
            session_id = state.chats.put(session)
            self._json(
                {
                    "session_id": session_id,
                    **self._chat_session_public(
                        profile,
                        channel_id,
                        channel,
                        session["history"],
                        [],
                        emotion_mode=emotion_mode,
                        emotion_state=session.get("emotion_state"),
                    ),
                }
            )

        def _handle_chat(self) -> None:
            payload = self._read_json_body()
            message = validate_user_message(payload.get("message"))
            session_id = str(payload.get("session_id") or "").strip()
            noise = detect_typo_noise(message)
            if noise and not session_id:
                self._json(
                    {
                        "session_id": "",
                        "speaker": str(payload.get("speaker") or ""),
                        "display_name": "",
                        "channel_id": str(payload.get("channel") or ""),
                        "channel_label": "",
                        "model": "",
                        "reply": "",
                        "history": [],
                        "memories_used": [],
                        "emotion_mode": bool(payload.get("emotion_mode", True)),
                        "emotion_state": public_emotion_state(blank_emotion_state()),
                        "emotion_intensity": 0.0,
                        "emotion_reason": "",
                        "did_reply": False,
                        "next_behavior": "忽略疑似手误输入",
                        "ignored_input": True,
                        "ignored_reason": f"{noise.get('reason', '疑似手误')}，已忽略本次输入",
                    }
                )
                return
            if session_id:
                session = state.chats.get(session_id)
                if not isinstance(session, dict):
                    raise ValueError("聊天会话已过期，请重新开始对话")
            else:
                analysis_id = str(payload.get("analysis_id") or "").strip()
                analysis = self._require_analysis(analysis_id)
                speaker = str(payload.get("speaker") or "").strip()
                profile = self._find_profile(analysis, speaker)
                channel_id, channel = resolve_chat_channel(
                    state.config,
                    profile,
                    analysis.get("meta", {}).get("channel_id"),
                    payload.get("channel"),
                )
                session = self._new_chat_session(
                    analysis_id,
                    profile,
                    channel_id,
                    channel,
                    emotion_mode=bool(payload.get("emotion_mode", True)),
                )
                session_id = state.chats.put(session)

            lock = session.get("lock")
            if lock is not None:
                lock.acquire()
            try:
                profile = session["profile"]
                channel_id = str(session["channel_id"])
                channel = state.config.get("channels", {}).get(channel_id)
                if not isinstance(channel, dict):
                    self._error(HTTPStatus.BAD_REQUEST, "聊天渠道配置已不存在")
                    return
                if noise:
                    self._json(
                        {
                            "session_id": session_id,
                            "reply": "",
                            "did_reply": False,
                            "ignored_input": True,
                            "ignored_reason": f"{noise.get('reason', '疑似手误')}，已忽略本次输入",
                            "next_behavior": "忽略疑似手误输入",
                            "emotion_mode": bool(session.get("emotion_mode", True)),
                            "emotion_intensity": float((session.get("emotion_state") or {}).get("intensity") or 0.0),
                            "emotion_reason": str((session.get("emotion_state") or {}).get("cause") or ""),
                            **self._chat_session_public(
                                profile,
                                channel_id,
                                channel,
                                session.get("history", []),
                                [],
                                emotion_mode=bool(session.get("emotion_mode", True)),
                                emotion_state=session.get("emotion_state"),
                            ),
                        }
                    )
                    return
                emotion_mode = bool(
                    payload.get("emotion_mode", session.get("emotion_mode", True))
                )
                session["emotion_mode"] = emotion_mode
                previous_emotion_state = session.get("emotion_state")
                emotion_state = advance_emotion_state(
                    previous_emotion_state,
                    message,
                    profile,
                    emotion_mode=emotion_mode,
                )
                if not emotion_state.get("did_reply", True):
                    updated = [
                        *session.get("history", []),
                        {
                            "role": "user",
                            "content": message,
                            "emotion": emotion_state.get("emotion"),
                            "emotion_intensity": emotion_state.get("intensity"),
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "silent": True,
                            "emotion": emotion_state.get("emotion"),
                            "emotion_intensity": emotion_state.get("intensity"),
                            "emotion_reason": emotion_state.get("cause"),
                        },
                    ]
                    session["history"] = updated[-80:]
                    session["emotion_state"] = emotion_state
                    response = {
                        "session_id": session_id,
                        "reply": "",
                        "did_reply": False,
                        "ignored_input": False,
                        "emotion_mode": emotion_mode,
                        "emotion_intensity": emotion_state.get("intensity", 0.0),
                        "emotion_reason": emotion_state.get("cause", ""),
                        "next_behavior": emotion_state.get("next_behavior", ""),
                        **self._chat_session_public(
                            profile,
                            channel_id,
                            channel,
                            session["history"],
                            [],
                            emotion_mode=emotion_mode,
                            emotion_state=emotion_state,
                        ),
                    }
                    self._json(response)
                    return
                system_prompt, recalled = build_chat_system_prompt(
                    profile,
                    message,
                    emotion_state,
                    emotion_mode=emotion_mode,
                )
                llm_config = state.config.get("llm", {})
                history = prepare_history(
                    session.get("history", []),
                    max_messages=int(llm_config.get("chat_history_messages", 24)),
                    max_chars=int(llm_config.get("chat_history_chars", 12000)),
                )
                try:
                    reply = call_chat(
                        channel_id,
                        state.config,
                        system_prompt,
                        message,
                        history=history,
                        temperature=chat_temperature(channel, state.config),
                    )
                except LLMError as exc:
                    self._error(HTTPStatus.BAD_GATEWAY, str(exc))
                    return

                updated = [
                    *session.get("history", []),
                    {"role": "user", "content": message},
                    {
                        "role": "assistant",
                        "content": reply,
                        "emotion": emotion_state.get("emotion"),
                        "emotion_intensity": emotion_state.get("intensity"),
                        "emotion_reason": emotion_state.get("cause"),
                    },
                ]
                session["history"] = updated[-80:]
                session["emotion_state"] = emotion_state
                response = {
                    "session_id": session_id,
                    "reply": reply,
                    "did_reply": True,
                    "ignored_input": False,
                    "emotion_mode": emotion_mode,
                    "emotion_intensity": emotion_state.get("intensity", 0.0),
                    "emotion_reason": emotion_state.get("cause", ""),
                    "next_behavior": emotion_state.get("next_behavior", ""),
                    **self._chat_session_public(
                        profile,
                        channel_id,
                        channel,
                        session["history"],
                        recalled,
                        emotion_mode=emotion_mode,
                        emotion_state=emotion_state,
                    ),
                }
            finally:
                if lock is not None:
                    lock.release()
            self._json(response)

        def _require_analysis(self, analysis_id: str) -> dict[str, Any]:
            if not analysis_id:
                raise ValueError("缺少 analysis_id")
            analysis = state.analyses.get(analysis_id)
            if not isinstance(analysis, dict):
                raise ValueError("分析结果已过期，请重新蒸馏")
            return analysis

        def _handle_profile_update(self) -> None:
            payload = self._read_json_body()
            analysis_id = str(payload.get("analysis_id") or "").strip()
            analysis = self._require_analysis(analysis_id)
            speaker = str(payload.get("speaker") or "").strip()
            profile = self._find_profile(analysis, speaker)
            messages = analysis.get("_messages") if isinstance(analysis.get("_messages"), list) else []

            raw_updates = payload.get("updates")
            updates = (
                [item for item in raw_updates if isinstance(item, dict)]
                if isinstance(raw_updates, list)
                else []
            )
            raw_psychology_updates = payload.get("psychology_updates")
            psychology_updates = (
                [item for item in raw_psychology_updates if isinstance(item, dict)]
                if isinstance(raw_psychology_updates, list)
                else []
            )
            raw_memory_updates = payload.get("memory_updates")
            memory_updates = (
                [item for item in raw_memory_updates if isinstance(item, dict)]
                if isinstance(raw_memory_updates, list)
                else []
            )
            raw_new_memories = payload.get("new_memories")
            new_memories = (
                [item for item in raw_new_memories if isinstance(item, dict)]
                if isinstance(raw_new_memories, list)
                else []
            )
            raw_delete_ids = payload.get("delete_memory_ids")
            delete_ids = (
                [str(item).strip() for item in raw_delete_ids if str(item).strip()]
                if isinstance(raw_delete_ids, list)
                else []
            )

            jungian_evaluation_update = (
                payload.get("jungian_evaluation")
                if isinstance(payload.get("jungian_evaluation"), dict)
                else None
            )

            if not (
                updates
                or psychology_updates
                or memory_updates
                or new_memories
                or delete_ids
                or jungian_evaluation_update
            ):
                if payload.get("attribute_key") or payload.get("section") == "attributes":
                    updates = [payload]
                elif payload.get("psychology_key") or payload.get("section") == "psychology":
                    psychology_updates = [payload]

            changed: list[str] = []
            changed_psychology: list[str] = []
            updated_memories: list[str] = []
            created_memories: list[str] = []
            deleted_memories: list[str] = []

            if updates:
                attributes = profile.setdefault("attributes", {})
                for update in updates:
                    key = str(update.get("attribute_key") or update.get("key") or "").strip()
                    if key not in ATTRIBUTE_LABELS:
                        raise ValueError(f"未知的人物轮廓维度：{key or '空'}")
                    item = attributes.setdefault(
                        key,
                        {"value": "未明确提及", "confidence": 0.0, "evidence": [], "details": []},
                    )
                    if "value" in update:
                        value = re.sub(r"\s+", " ", str(update.get("value") or "")).strip()
                        if not value:
                            value = "未明确提及"
                        if len(value) > 400:
                            value = value[:399].rstrip() + "…"
                        item["value"] = value
                        if key == "name" and value != "未明确提及":
                            profile["display_name"] = value
                    if "confidence" in update:
                        item["confidence"] = _coerce_confidence(update.get("confidence"))
                    if "details" in update:
                        item["details"] = _sanitize_text_list(update.get("details"), 8, 180)
                    if "evidence" in update:
                        item["evidence"] = _sanitize_text_list(update.get("evidence"), 6, 120)
                    if key == "emotion_pattern":
                        emotion_profile = profile.setdefault("emotion_profile", {})
                        if isinstance(emotion_profile, dict):
                            emotion_profile["summary"] = str(item.get("value") or "")
                    changed.append(key)

            if "overview" in payload:
                overview = re.sub(r"\s+", " ", str(payload.get("overview") or "")).strip()
                profile["overview"] = overview[:800]

            if (
                psychology_updates
                or "roleplay_rules" in payload
                or "psychology_summary" in payload
                or jungian_evaluation_update
            ):
                psychology = profile.get("psychology")
                if not isinstance(psychology, dict):
                    psychology = build_psychology_profile(
                        messages,
                        str(profile.get("speaker") or ""),
                        profile.get("attributes", {}),
                        profile.get("speech_style", {}),
                    )
                    profile["psychology"] = psychology
                dimensions = psychology.setdefault("dimensions", {})
                for update in psychology_updates:
                    key = str(
                        update.get("psychology_key") or update.get("key") or ""
                    ).strip()
                    if key not in PSYCHOLOGY_LABELS:
                        raise ValueError(f"未知的心理画像维度：{key or '空'}")
                    item = dimensions.setdefault(
                        key,
                        {"value": "线索不足", "confidence": 0.18, "evidence": [], "details": []},
                    )
                    if "value" in update:
                        value = re.sub(r"\s+", " ", str(update.get("value") or "")).strip()
                        if not value:
                            value = "线索不足"
                        item["value"] = value[:400]
                    if "confidence" in update:
                        item["confidence"] = _coerce_confidence(update.get("confidence"))
                    if "details" in update:
                        item["details"] = _sanitize_text_list(update.get("details"), 10, 220)
                    if "evidence" in update:
                        item["evidence"] = _sanitize_text_list(update.get("evidence"), 6, 120)
                    if key == "jungian_functions":
                        if "functions" in update:
                            functions = _sanitize_jungian_functions(
                                update.get("functions"), item.get("functions")
                            )
                            if functions:
                                functions, evaluation = finalize_jungian_functions(
                                    functions,
                                    source="manual_edited",
                                    preferred_evaluation=psychology.get("jungian_evaluation"),
                                )
                                item["functions"] = functions
                                item["evaluation"] = evaluation
                                item["value"] = evaluation["value"]
                                item["confidence"] = evaluation["confidence"]
                                psychology["jungian_functions"] = functions
                                psychology["jungian_evaluation"] = evaluation
                        elif isinstance(item.get("functions"), list):
                            functions, evaluation = finalize_jungian_functions(
                                item["functions"],
                                source="manual_edited",
                                preferred_evaluation=psychology.get("jungian_evaluation"),
                            )
                            item["functions"] = functions
                            item["evaluation"] = evaluation
                            item["value"] = evaluation["value"]
                            item["confidence"] = evaluation["confidence"]
                            psychology["jungian_functions"] = functions
                            psychology["jungian_evaluation"] = evaluation
                    changed_psychology.append(key)
                if jungian_evaluation_update:
                    evaluation = dict(psychology.get("jungian_evaluation") or {})
                    for field in ("value", "summary"):
                        if field in jungian_evaluation_update:
                            text = re.sub(
                                r"\s+", " ", str(jungian_evaluation_update.get(field) or "")
                            ).strip()
                            if text:
                                evaluation[field] = text[:600]
                    evaluation["manual_edited"] = True
                    evaluation["source"] = "manual_edited"
                    psychology["jungian_evaluation"] = evaluation
                    jungian_item = dimensions.setdefault("jungian_functions", {})
                    if isinstance(jungian_item, dict):
                        jungian_item["evaluation"] = evaluation
                        if evaluation.get("value"):
                            jungian_item["value"] = evaluation["value"]
                    changed_psychology.append("jungian_evaluation")
                if "roleplay_rules" in payload:
                    psychology["roleplay_rules"] = _sanitize_text_list(
                        payload.get("roleplay_rules"), 12, 260
                    )
                if "psychology_summary" in payload:
                    psychology["summary"] = re.sub(
                        r"\s+", " ", str(payload.get("psychology_summary") or "")
                    ).strip()[:600]
                if (
                    psychology_updates
                    or "roleplay_rules" in payload
                    or "psychology_summary" in payload
                    or jungian_evaluation_update
                ):
                    psychology["source"] = "manual_edited"

            if memory_updates or new_memories or delete_ids:
                memories = profile.setdefault("memories", {})
                timeline = memories.setdefault("timeline", [])
                shared_events = memories.setdefault("shared_events", [])
                peaks = memories.setdefault("emotional_peaks", [])
                recent_records = memories.setdefault("recent_records", [])
                reference_time = _latest_reference_time(messages, timeline)

                for update in memory_updates:
                    point_id = str(update.get("id") or "").strip()
                    if not point_id:
                        raise ValueError("编辑记忆时缺少 id")
                    index = next(
                        (
                            i
                            for i, point in enumerate(timeline)
                            if isinstance(point, dict) and str(point.get("id")) == point_id
                        ),
                        None,
                    )
                    if index is None:
                        raise ValueError(f"未找到要编辑的记忆点：{point_id}")
                    original_point = dict(timeline[index])
                    updated_point = dict(timeline[index])
                    if "title" in update:
                        updated_point["title"] = re.sub(
                            r"\s+", " ", str(update.get("title") or "")
                        ).strip()[:90]
                    if "summary" in update:
                        updated_point["summary"] = re.sub(
                            r"\s+", " ", str(update.get("summary") or "")
                        ).strip()[:600]
                    if "timestamp" in update:
                        updated_point["timestamp"] = str(update.get("timestamp") or "").strip()[:40]
                    if "emotion" in update:
                        updated_point["emotion"] = re.sub(
                            r"\s+", " ", str(update.get("emotion") or "")
                        ).strip()[:20]
                    if "emotion_score" in update:
                        updated_point["emotion_score"] = _coerce_confidence(
                            update.get("emotion_score")
                        )
                    if "importance" in update:
                        updated_point["importance"] = _coerce_confidence(
                            update.get("importance")
                        )
                    if "participants" in update:
                        updated_point["participants"] = _sanitize_text_list(
                            update.get("participants"), 8, 40
                        )
                    if "evidence" in update:
                        updated_point["evidence"] = _sanitize_text_list(
                            update.get("evidence"), 6, 140
                        )
                    if not updated_point.get("title") and updated_point.get("summary"):
                        updated_point["title"] = str(updated_point["summary"])[:42]
                    if not updated_point.get("summary") and updated_point.get("title"):
                        updated_point["summary"] = str(updated_point["title"])
                    refreshed = refresh_memory_point(updated_point, reference_time)
                    timeline[index] = refreshed
                    peaks[:] = [peak for peak in peaks if str(peak.get("id")) != point_id]
                    for event in shared_events:
                        if not isinstance(event, dict):
                            continue
                        same_event = str(event.get("id") or "") == point_id
                        if not same_event and not event.get("id"):
                            same_event = (
                                str(event.get("title") or "") == str(original_point.get("title") or "")
                                and str(event.get("date") or "")
                                == str(original_point.get("date") or "")
                            )
                        if same_event:
                            event["id"] = point_id
                            for field in (
                                "title",
                                "summary",
                                "date",
                                "timestamp",
                                "age_days",
                                "relative_time",
                                "emotion",
                                "emotion_score",
                                "importance",
                                "retention",
                                "memory_clarity",
                                "is_recent",
                                "is_emotional_peak",
                                "participants",
                                "evidence",
                            ):
                                if field in refreshed:
                                    event[field] = refreshed[field]
                    updated_memories.append(point_id)

                for raw_memory in new_memories:
                    title = re.sub(r"\s+", " ", str(raw_memory.get("title") or "")).strip()
                    summary = re.sub(r"\s+", " ", str(raw_memory.get("summary") or "")).strip()
                    if not title and not summary:
                        continue
                    if not summary:
                        summary = title
                    if not title:
                        title = summary[:42]
                    timestamp = str(raw_memory.get("timestamp") or "").strip()
                    if not timestamp:
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    emotion_label = re.sub(
                        r"\s+", " ", str(raw_memory.get("emotion") or "")
                    ).strip()[:20]
                    emotion_score_raw = raw_memory.get("emotion_score")
                    emotion: Optional[tuple[str, float]] = None
                    if emotion_label or emotion_score_raw is not None:
                        try:
                            score = float(emotion_score_raw if emotion_score_raw is not None else 0.5)
                        except (TypeError, ValueError):
                            score = 0.5
                        if score > 1.0 and score <= 100.0:
                            score /= 100.0
                        emotion = (emotion_label or "平稳", max(0.0, min(1.0, score)))
                    importance = (
                        _coerce_confidence(raw_memory.get("importance"))
                        if "importance" in raw_memory
                        else 0.62
                    )
                    point = make_memory_point(
                        kind="manual",
                        title=title[:90],
                        summary=summary[:600],
                        timestamp=timestamp[:40],
                        reference_time=reference_time,
                        participants=_sanitize_text_list(raw_memory.get("participants"), 8, 40),
                        evidence=_sanitize_text_list(raw_memory.get("evidence"), 6, 140),
                        importance=importance,
                        emotion=emotion,
                    )
                    point["manual"] = True
                    point["created_by"] = "user"
                    timeline.append(point)
                    created_memories.append(str(point.get("id") or ""))
                    if raw_memory.get("shared"):
                        shared_events.append(
                            {
                                "id": point.get("id"),
                                "title": point.get("title"),
                                "summary": point.get("summary"),
                                "date": point.get("date"),
                                "timestamp": point.get("timestamp"),
                                "emotion": point.get("emotion"),
                                "emotion_score": point.get("emotion_score"),
                                "importance": point.get("importance"),
                                "participants": point.get("participants", []),
                                "evidence": point.get("evidence", []),
                            }
                        )

                if delete_ids:
                    delete_set = set(delete_ids)
                    deleted_points = [
                        point
                        for point in timeline
                        if isinstance(point, dict) and str(point.get("id")) in delete_set
                    ]
                    deleted_keys = {
                        (str(point.get("title") or ""), str(point.get("date") or ""))
                        for point in deleted_points
                    }
                    timeline[:] = [
                        point
                        for point in timeline
                        if not (isinstance(point, dict) and str(point.get("id")) in delete_set)
                    ]
                    shared_events[:] = [
                        event
                        for event in shared_events
                        if not (
                            isinstance(event, dict)
                            and (
                                str(event.get("id") or "") in delete_set
                                or (
                                    not event.get("id")
                                    and (
                                        str(event.get("title") or ""),
                                        str(event.get("date") or ""),
                                    )
                                    in deleted_keys
                                )
                            )
                        )
                    ]
                    peaks[:] = [
                        peak
                        for peak in peaks
                        if not (isinstance(peak, dict) and str(peak.get("id")) in delete_set)
                    ]
                    recent_records[:] = [
                        record
                        for record in recent_records
                        if not (isinstance(record, dict) and str(record.get("id")) in delete_set)
                    ]
                    _remove_matching_memory_strings(memories, deleted_points)
                    deleted_memories = [
                        point_id for point_id in delete_ids if point_id not in deleted_memories
                    ]

            if not (
                updates
                or psychology_updates
                or memory_updates
                or new_memories
                or delete_ids
                or "overview" in payload
                or "roleplay_rules" in payload
                or "psychology_summary" in payload
                or jungian_evaluation_update
            ):
                raise ValueError("缺少要修改的信息")

            refresh_profile_derived(profile, messages)
            self._json(
                {
                    "profile": profile,
                    "contour": profile.get("contour", []),
                    "psychology": profile.get("psychology", {}),
                    "psychology_contour": profile.get("psychology_contour", []),
                    "system_prompt": profile["system_prompt"],
                    "updated_dimensions": changed,
                    "updated_psychology": changed_psychology,
                    "updated_memories": updated_memories + created_memories,
                    "deleted_memories": deleted_memories,
                }
            )

        def _find_profile(
            self, analysis: dict[str, Any], speaker: str
        ) -> dict[str, Any]:
            profiles = analysis.get("profiles", [])
            if not isinstance(profiles, list) or not profiles:
                raise ValueError("分析结果中没有可聊天的角色")
            if speaker:
                for profile in profiles:
                    if (
                        isinstance(profile, dict)
                        and str(profile.get("speaker") or "") == speaker
                    ):
                        return profile
                raise ValueError(f"分析结果中没有找到对象：{speaker}")
            if len(profiles) == 1 and isinstance(profiles[0], dict):
                return profiles[0]
            raise ValueError("请指定要聊天的对象（speaker）")

        def _new_chat_session(
            self,
            analysis_id: str,
            profile: dict[str, Any],
            channel_id: str,
            channel: dict[str, Any],
            *,
            emotion_mode: bool = True,
        ) -> dict[str, Any]:
            return {
                "analysis_id": analysis_id,
                "profile": profile,
                "speaker": str(profile.get("speaker") or ""),
                "display_name": str(
                    profile.get("display_name") or profile.get("speaker") or ""
                ),
                "channel_id": channel_id,
                "channel_label": str(channel.get("label") or channel_id),
                "model": str(channel.get("model") or ""),
                "history": [],
                "emotion_mode": bool(emotion_mode),
                "emotion_state": blank_emotion_state(mode=bool(emotion_mode)),
                "created_at": time.time(),
                "lock": threading.Lock(),
            }

        def _chat_session_public(
            self,
            profile: dict[str, Any],
            channel_id: str,
            channel: dict[str, Any],
            history: list[dict[str, str]],
            memories_used: list[str],
            *,
            emotion_mode: bool = True,
            emotion_state: Optional[dict[str, Any]] = None,
        ) -> dict[str, Any]:
            return {
                "speaker": str(profile.get("speaker") or ""),
                "display_name": str(
                    profile.get("display_name") or profile.get("speaker") or ""
                ),
                "channel_id": channel_id,
                "channel_label": str(channel.get("label") or channel_id),
                "model": str(channel.get("model") or ""),
                "history": history,
                "memories_used": memories_used,
                "emotion_mode": bool(emotion_mode),
                "emotion_state": public_emotion_state(emotion_state),
            }

        def _handle_export(self) -> None:
            payload = self._read_json_body()
            fmt = str(payload.get("format") or "md")
            profile = payload.get("profile")
            if not isinstance(profile, dict) and payload.get("analysis_id"):
                analysis = state.analyses.get(str(payload["analysis_id"]))
                if not isinstance(analysis, dict):
                    raise ValueError("分析结果已过期，请重新蒸馏")
                speaker = str(payload.get("speaker") or "")
                profiles = analysis.get("profiles", [])
                profile = next(
                    (item for item in profiles if item.get("speaker") == speaker),
                    profiles[0] if profiles else None,
                )
            if not isinstance(profile, dict):
                raise ValueError("缺少可导出的 profile")
            content, mime, extension = export_profile(profile, fmt)
            name = profile.get("display_name") or profile.get("speaker") or "profile"
            ascii_name = safe_filename(str(name), extension)
            encoded_name = quote(f"recenther-{name}.{extension}")
            headers = {
                "Content-Disposition": (
                    f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded_name}"
                )
            }
            self._send_bytes(content, mime, headers=headers)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("请求体为空")
            if length > 64 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("请求体不是有效 JSON") from exc
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return payload

        def _serve_static(self, path: str) -> None:
            if path in {"", "/"}:
                relative = Path("index.html")
            else:
                relative = Path(path.lstrip("/"))
                if relative.parts and relative.parts[0] == "dist":
                    pass
            candidate = (FRONTEND_ROOT / relative).resolve()
            try:
                candidate.relative_to(FRONTEND_ROOT.resolve())
            except ValueError:
                self._error(HTTPStatus.FORBIDDEN, "禁止访问")
                return
            if not candidate.is_file():
                if not path.startswith("/api/"):
                    self._serve_static("/")
                    return
                self._error(HTTPStatus.NOT_FOUND, "文件不存在")
                return
            content_type = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            if candidate.suffix == ".js":
                content_type = "text/javascript; charset=utf-8"
            elif candidate.suffix in {".html", ".css", ".json"}:
                content_type += "; charset=utf-8"
            self._send_bytes(candidate.read_bytes(), content_type, cache=False)

        def _json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", status=status)

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status=status)

        def _send_empty(self, status: int) -> None:
            self.send_response(status)
            self._cors_headers()
            self.end_headers()

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            headers: Optional[dict[str, str]] = None,
            cache: bool = False,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Cache-Control", "public, max-age=300" if cache else "no-store"
            )
            self._cors_headers()
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if not getattr(self, "_head_request", False):
                self.wfile.write(body)

        def _cors_headers(self) -> None:
            origin = self.headers.get("Origin")
            if origin and re.match(r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$", origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

    return Handler


def create_server(
    config: dict[str, Any], host: Optional[str] = None, port: Optional[int] = None
) -> ThreadingHTTPServer:
    app_config = config.get("app", {})
    bind_host = host or str(app_config.get("host", "127.0.0.1"))
    bind_port = int(port if port is not None else app_config.get("port", 8765))
    state = AppState(config)
    handler = make_handler(state)
    server = ThreadingHTTPServer((bind_host, bind_port), handler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    return server


def run_server(config: dict[str, Any], host: Optional[str] = None, port: Optional[int] = None) -> None:
    server = create_server(config, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    print(f"RecentHer v{__version__} 已启动：http://{actual_host}:{actual_port}")
    print(f"配置文件：{config.get('_config_path', 'config/api.yaml')}")
    print("按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止服务…")
    finally:
        server.server_close()


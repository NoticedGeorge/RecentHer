from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ChatMessage:
    index: int
    speaker: str
    content: str
    timestamp: Optional[str] = None
    message_type: str = "text"
    sticker: Optional[str] = None
    source_line: int = 0
    raw: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "speaker": self.speaker,
            "content": self.content,
            "timestamp": self.timestamp,
            "message_type": self.message_type,
            "sticker": self.sticker,
        }


@dataclass
class Participant:
    name: str
    message_count: int
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    media_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParseResult:
    messages: list[ChatMessage]
    format_detected: str
    encoding: str = "utf-8"
    warnings: list[str] = field(default_factory=list)
    dropped_lines: int = 0
    total_lines: int = 0
    ignored_noise_count: int = 0
    ignored_noise_examples: list[dict[str, str]] = field(default_factory=list)

    def participants(self) -> list[Participant]:
        grouped: dict[str, list[ChatMessage]] = {}
        for message in self.messages:
            grouped.setdefault(message.speaker, []).append(message)
        result: list[Participant] = []
        for name, items in grouped.items():
            timestamps = [m.timestamp for m in items if m.timestamp]
            media_count = sum(
                1
                for m in items
                if m.message_type in {"image", "sticker", "emoji", "mixed"}
            )
            result.append(
                Participant(
                    name=name,
                    message_count=len(items),
                    first_seen=min(timestamps) if timestamps else None,
                    last_seen=max(timestamps) if timestamps else None,
                    media_count=media_count,
                )
            )
        result.sort(key=lambda item: (-item.message_count, item.name))
        return result

    def to_summary_dict(
        self,
        preview_limit: int = 8,
        *,
        sample_threshold: int = 1000,
    ) -> dict[str, Any]:
        participants = self.participants()
        sample_size = len(self.messages)
        return {
            "format_detected": self.format_detected,
            "encoding": self.encoding,
            "total_messages": sample_size,
            "sample_size": sample_size,
            "sample_threshold": sample_threshold,
            "sample_low": sample_size < sample_threshold,
            "ignored_noise_count": self.ignored_noise_count,
            "ignored_noise_examples": self.ignored_noise_examples[:5],
            "total_lines": self.total_lines,
            "dropped_lines": self.dropped_lines,
            "participants": [participant.to_dict() for participant in participants],
            "warnings": self.warnings,
            "preview": [
                message.to_public_dict() for message in self.messages[:preview_limit]
            ],
        }


class ParseError(ValueError):
    """Raised when a chat export cannot be parsed."""

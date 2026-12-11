"""Typed data models for video assets, diarized turns, and transcripts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Turn:
    start: float
    end: float
    timestamp: str
    speaker: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpeakerStats:
    turns: int
    talk_seconds: float
    sample_quotes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiarizationResult:
    audio: str
    device: str
    engine_used: str
    asr_model: str
    language: str
    duration_sec: float
    elapsed_sec: float
    turns: list[Turn]
    speakers_summary: dict[str, SpeakerStats]
    fallback_reason: str | None = None
    json_path: str | None = None
    markdown_path: str | None = None

    def to_dict(self, include_turns: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "audio": self.audio,
            "device": self.device,
            "engine_used": self.engine_used,
            "fallback_reason": self.fallback_reason,
            "asr_model": self.asr_model,
            "language": self.language,
            "duration_sec": self.duration_sec,
            "elapsed_sec": self.elapsed_sec,
            "turns_count": len(self.turns),
            "speakers_summary": {k: v.to_dict() for k, v in self.speakers_summary.items()},
            "json_path": self.json_path,
            "markdown_path": self.markdown_path,
        }
        if include_turns:
            d["turns"] = [t.to_dict() for t in self.turns]
        return d

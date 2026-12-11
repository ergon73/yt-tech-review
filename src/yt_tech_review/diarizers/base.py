"""Base protocol and options for pluggable ASR + speaker diarization providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from yt_tech_review.models import Turn


@dataclass
class DiarizeOptions:
    language: str | None = None
    num_speakers: int | None = None
    asr_model: str = "large-v3"
    cluster_threshold: float = 0.55
    initial_prompt: str | None = None


class DiarizerProvider(Protocol):
    name: str
    device_label: str

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        """Return (turns, detected_language, duration_sec, model_used)."""
        ...

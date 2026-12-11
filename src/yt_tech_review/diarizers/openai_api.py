"""Cloud diarizer #2: OpenAI gpt-4o-transcribe-diarize (zero GPU required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yt_tech_review.config import get_openai_key
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import fmt_ts
from yt_tech_review.models import Turn


class OpenAIDiarizer:
    name = "openai"
    device_label = "cloud"

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-transcribe-diarize") -> None:
        self.api_key = api_key or get_openai_key()
        self.model = model

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install cloud extras (`pip install yt-tech-review[cloud]`) to use OpenAI diarizer.") from exc

        form_data: dict[str, str] = {
            "model": self.model,
            "response_format": "diarized_json",
            "chunking_strategy": "auto",
        }
        if opts.language:
            form_data["language"] = opts.language
        if opts.initial_prompt:
            form_data["prompt"] = opts.initial_prompt

        with audio_path.open("rb") as fh:
            files = {"file": (audio_path.name, fh, "audio/mp4")}
            with httpx.Client(timeout=300.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=form_data,
                    files=files,
                )
                resp.raise_for_status()
                payload: dict[str, Any] = resp.json()

        duration = float(payload.get("duration") or 0.0)
        detected_lang = str(payload.get("language") or opts.language or "unknown")
        turns: list[Turn] = []
        for seg in payload.get("segments") or []:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start = float(seg.get("start") or 0.0)
            end = float(seg.get("end") or start)
            speaker = str(seg.get("speaker") or "SPEAKER_00")
            turns.append(
                Turn(
                    start=round(start, 2),
                    end=round(end, 2),
                    timestamp=fmt_ts(start),
                    speaker=speaker,
                    text=text,
                )
            )
        return turns, detected_lang, duration, self.model

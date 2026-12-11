"""Cloud diarizer #1: Deepgram Nova-3 (zero GPU required, ideal for travel laptops)."""

from __future__ import annotations

import json
import mimetypes
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from yt_tech_review.config import get_deepgram_key
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import words_to_turns
from yt_tech_review.models import Turn


class DeepgramDiarizer:
    name = "deepgram"
    device_label = "cloud"

    def __init__(self, api_key: str | None = None, model: str = "nova-3") -> None:
        self.api_key = api_key or get_deepgram_key()
        self.model = model

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        if not self.api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set.")

        params: dict[str, str] = {
            "model": self.model,
            "smart_format": "true",
            "punctuate": "true",
            "diarize": "true",
        }
        if opts.language:
            params["language"] = opts.language
        else:
            params["detect_language"] = "true"

        url = f"https://api.deepgram.com/v1/listen?{urllib.parse.urlencode(params)}"
        content_type = mimetypes.guess_type(str(audio_path))[0] or "audio/mp4"
        audio_bytes = audio_path.read_bytes()

        data: dict[str, Any]
        try:
            import httpx  # type: ignore

            with httpx.Client(timeout=300.0) as client:
                resp = client.post(
                    url,
                    headers={
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": content_type,
                    },
                    content=audio_bytes,
                )
                resp.raise_for_status()
                data = resp.json()
        except ImportError:
            req = urllib.request.Request(
                url,
                data=audio_bytes,
                headers={
                    "Authorization": f"Token {self.api_key}",
                    "Content-Type": content_type,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        metadata = data.get("metadata") or {}
        duration = float(metadata.get("duration") or 0.0)
        channels = (data.get("results") or {}).get("channels") or []
        alt = (channels[0].get("alternatives") or [{}])[0] if channels else {}
        detected_lang = (
            channels[0].get("detected_language") if channels else None
        ) or opts.language or "unknown"

        raw_words = alt.get("words") or []
        words: list[dict[str, Any]] = []
        for w in raw_words:
            spk_idx = w.get("speaker")
            spk = f"SPEAKER_{int(spk_idx):02d}" if spk_idx is not None else "SPEAKER_00"
            words.append(
                {
                    "word": w.get("punctuated_word") or w.get("word") or "",
                    "start": float(w.get("start") or 0.0),
                    "end": float(w.get("end") or 0.0),
                    "speaker": spk,
                }
            )
        return words_to_turns(words), str(detected_lang), duration, self.model

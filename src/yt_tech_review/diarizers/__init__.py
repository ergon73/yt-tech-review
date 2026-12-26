"""Hybrid diarizer router: selects local GPU at home or cloud API on a travel laptop."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from yt_tech_review.config import EnvironmentReport, probe_environment
from yt_tech_review.diarizers.base import DiarizeOptions, DiarizerProvider
from yt_tech_review.diarizers.deepgram import DeepgramDiarizer
from yt_tech_review.diarizers.openai_api import OpenAIDiarizer
from yt_tech_review.diarizers.openrouter import OpenRouterDiarizer
from yt_tech_review.diarizers.sherpa_local import SherpaLocalDiarizer
from yt_tech_review.diarizers.whisperx_local import WhisperXDiarizer
from yt_tech_review.formatters import split_long_turns, summarize_speakers, write_diarization_outputs
from yt_tech_review.models import DiarizationResult


VALID_ENGINES = ("auto", "cloud", "openrouter", "whisperx", "sherpa", "deepgram", "openai")


def select_engine_order(requested: str, env: EnvironmentReport) -> list[str]:
    """Return ordered list of diarization engines to try based on hardware & credentials."""
    if requested == "cloud":
        cloud_order: list[str] = []
        if env.has_openrouter_key:
            cloud_order.append("openrouter")
        if env.has_deepgram_key:
            cloud_order.append("deepgram")
        if env.has_openai_key:
            cloud_order.append("openai")
        return cloud_order
    if requested != "auto":
        return [requested]

    order: list[str] = []
    if env.has_cuda:
        # Home GPU workstation: prefer free local GPU first, then Cloud-first OpenRouter/Deepgram/OpenAI
        if env.has_whisperx and env.has_hf_token:
            order.append("whisperx")
        if env.has_sherpa and env.offline_models_ready:
            order.append("sherpa")
        if env.has_openrouter_key:
            order.append("openrouter")
        if env.has_deepgram_key:
            order.append("deepgram")
        if env.has_openai_key:
            order.append("openai")
    else:
        # Travel laptop / no GPU: prefer OpenRouter (MAI-Transcribe-2.5) first, then Deepgram/OpenAI, then CPU
        if env.has_openrouter_key:
            order.append("openrouter")
        if env.has_deepgram_key:
            order.append("deepgram")
        if env.has_openai_key:
            order.append("openai")
        if env.has_sherpa and env.offline_models_ready:
            order.append("sherpa")
        if env.has_whisperx and env.has_hf_token:
            order.append("whisperx")
    return order


def _make_provider(engine_key: str) -> DiarizerProvider:
    if engine_key == "openrouter":
        return OpenRouterDiarizer()
    if engine_key == "whisperx":
        return WhisperXDiarizer()
    if engine_key == "sherpa":
        return SherpaLocalDiarizer()
    if engine_key == "deepgram":
        return DeepgramDiarizer()
    if engine_key == "openai":
        return OpenAIDiarizer()
    raise ValueError(f"Unknown diarization engine: {engine_key}")


def diarize_audio(
    audio_path: Path,
    out_dir: Path,
    *,
    engine: str = "auto",
    opts: DiarizeOptions | None = None,
    video_title: str | None = None,
    video_url: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
) -> DiarizationResult:
    opts = opts or DiarizeOptions()
    env = probe_environment()
    candidates = select_engine_order(engine, env)
    if not candidates:
        raise RuntimeError(
            "No diarization backend is configured for this machine. "
            "On a travel laptop (no GPU), set OPENROUTER_API_KEY, DEEPGRAM_API_KEY, or OPENAI_API_KEY. "
            "On a GPU workstation, install `yt-tech-review[local-gpu]`."
        )

    t0 = time.perf_counter()
    errors: list[str] = []

    for idx, eng_key in enumerate(candidates):
        provider = _make_provider(eng_key)
        try:
            turns, detected_lang, duration, model_used = provider.diarize(audio_path, opts)
            turns = split_long_turns(turns, chapters=chapters)
            elapsed = round(time.perf_counter() - t0, 1)
            fallback_reason = "; ".join(errors) if errors else None
            result = DiarizationResult(
                audio=str(audio_path),
                device=provider.device_label,
                engine_used=provider.name,
                fallback_reason=fallback_reason,
                asr_model=model_used,
                language=detected_lang,
                duration_sec=round(duration, 1),
                elapsed_sec=elapsed,
                turns=turns,
                speakers_summary=summarize_speakers(turns),
            )
            write_diarization_outputs(out_dir, result, video_title=video_title, video_url=video_url)
            return result
        except Exception as exc:
            msg = f"{eng_key} failed ({exc})"
            errors.append(msg)
            if engine != "auto" or idx == len(candidates) - 1:
                raise RuntimeError("Diarization failed: " + "; ".join(errors)) from exc
            print(f"[warn] {msg}; trying next engine...", file=sys.stderr)

    raise RuntimeError("No diarization engine succeeded.")

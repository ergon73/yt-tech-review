"""Local GPU diarizer #1: WhisperX (faster-whisper + wav2vec2 alignment + pyannote community-1)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from yt_tech_review.config import find_ffmpeg, get_hf_token
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import words_to_turns
from yt_tech_review.models import Turn


class WhisperXDiarizer:
    name = "whisperx+pyannote"

    def __init__(self, hf_token: str | None = None, device: str | None = None) -> None:
        self.hf_token = hf_token or get_hf_token()
        self._device = device
        self.device_label = device or "auto"

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        if not self.hf_token:
            raise RuntimeError("HF_TOKEN is required for WhisperX + pyannote diarization.")

        ff = find_ffmpeg()
        if ff:
            ff_dir = str(Path(ff).parent)
            if ff_dir.lower() not in os.environ.get("PATH", "").lower():
                os.environ["PATH"] = f"{os.environ.get('PATH', '')}{os.pathsep}{ff_dir}"

        import torch  # type: ignore
        import whisperx  # type: ignore

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device_label = device
        compute_type = "float16" if device == "cuda" else "int8"

        asr_options: dict[str, Any] = {}
        if opts.initial_prompt:
            asr_options["initial_prompt"] = opts.initial_prompt

        asr_model = whisperx.load_model(
            opts.asr_model,
            device,
            compute_type=compute_type,
            language=opts.language,
            asr_options=asr_options or None,
        )
        audio = whisperx.load_audio(str(audio_path))
        duration = float(len(audio)) / 16000.0
        result = asr_model.transcribe(audio, batch_size=16 if device == "cuda" else 4)
        detected_lang = str(result.get("language") or opts.language or "en")

        try:
            align_model, metadata = whisperx.load_align_model(language_code=detected_lang, device=device)
            result = whisperx.align(
                result["segments"],
                align_model,
                metadata,
                audio,
                device,
                return_char_alignments=False,
            )
        except Exception as exc:
            print(f"[warn] whisperx alignment skipped ({exc}); using segment timestamps.", file=sys.stderr)

        try:
            from whisperx.diarize import DiarizationPipeline  # type: ignore
        except ImportError:
            from whisperx import DiarizationPipeline  # type: ignore

        try:
            diarize_model = DiarizationPipeline(token=self.hf_token, device=device)
        except TypeError:
            diarize_model = DiarizationPipeline(use_auth_token=self.hf_token, device=device)

        diar_kwargs: dict[str, Any] = {}
        if opts.num_speakers:
            diar_kwargs["num_speakers"] = opts.num_speakers
        diarize_segments = diarize_model(audio, **diar_kwargs)
        result = whisperx.assign_word_speakers(diarize_segments, result, fill_nearest=True)

        words: list[dict[str, Any]] = []
        for seg in result.get("segments") or []:
            seg_spk = seg.get("speaker") or "SPEAKER_00"
            seg_words = seg.get("words") or []
            if seg_words:
                for w in seg_words:
                    words.append(
                        {
                            "word": w.get("word", ""),
                            "start": w.get("start", seg.get("start", 0.0)),
                            "end": w.get("end", seg.get("end", 0.0)),
                            "speaker": w.get("speaker") or seg_spk,
                        }
                    )
            else:
                words.append(
                    {
                        "word": seg.get("text", ""),
                        "start": seg.get("start", 0.0),
                        "end": seg.get("end", 0.0),
                        "speaker": seg_spk,
                    }
                )
        return words_to_turns(words), detected_lang, duration, opts.asr_model

"""Local offline diarizer #2: faster-whisper (CUDA/CPU) + sherpa-onnx (zero HF_TOKEN)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from yt_tech_review.config import find_ffmpeg, get_models_dir
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import words_to_turns
from yt_tech_review.models import Turn


def _ensure_wav_16k(audio_path: Path, wav_path: Path) -> Path:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH or FFMPEG_PATH.")
    cmd = [ffmpeg, "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"ffmpeg wav conversion failed: {res.stderr[-400:]}")
    return wav_path


def _assign_speaker(start: float, end: float, diar_segs: list[tuple[float, float, str]]) -> str:
    if not diar_segs:
        return "SPEAKER_00"
    best_spk = None
    best_overlap = 0.0
    for ds, de, spk in diar_segs:
        if de < start:
            continue
        if ds > end:
            break
        ov = min(end, de) - max(start, ds)
        if ov > best_overlap:
            best_overlap = ov
            best_spk = spk
    if best_spk is not None:
        return best_spk
    mid = 0.5 * (start + end)
    nearest_spk = diar_segs[0][2]
    nearest_dist = float("inf")
    for ds, de, spk in diar_segs:
        dist = 0.0 if ds <= mid <= de else min(abs(mid - ds), abs(mid - de))
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_spk = spk
    return nearest_spk


class SherpaLocalDiarizer:
    name = "faster-whisper+sherpa-onnx"

    def __init__(self, models_dir: Path | None = None, device: str | None = None) -> None:
        self.models_dir = models_dir or get_models_dir()
        self._device = device
        self.device_label = device or "auto"

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        import sherpa_onnx  # type: ignore
        import soundfile as sf  # type: ignore
        import torch  # type: ignore
        from faster_whisper import WhisperModel  # type: ignore

        seg_model = self.models_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        emb_model = self.models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        if not seg_model.exists() or not emb_model.exists():
            raise FileNotFoundError(
                f"Offline sherpa-onnx models missing in {self.models_dir}. "
                f"Run `ytreview download-models` or set YTREVIEW_MODELS_DIR."
            )

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device_label = device
        compute_type = "float16" if device == "cuda" else "int8"

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _ensure_wav_16k(audio_path, Path(tmp) / "audio_16k.wav")
            samples, sr = sf.read(str(wav_path), dtype="float32")
            if samples.ndim > 1:
                samples = samples[:, 0]
            duration = float(len(samples)) / float(sr)

            num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
            config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
                    num_threads=num_threads,
                    provider="cpu",
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(emb_model),
                    num_threads=num_threads,
                    provider="cpu",
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=opts.num_speakers if opts.num_speakers else -1,
                    threshold=opts.cluster_threshold,
                ),
                min_duration_on=0.25,
                min_duration_off=0.45,
            )
            if not config.validate():
                raise RuntimeError("Invalid sherpa-onnx OfflineSpeakerDiarizationConfig")

            sd = sherpa_onnx.OfflineSpeakerDiarization(config)
            diar_segs: list[tuple[float, float, str]] = [
                (float(seg.start), float(seg.end), f"SPEAKER_{int(seg.speaker):02d}")
                for seg in sd.process(samples).sort_by_start_time()
            ]

            whisper = WhisperModel(opts.asr_model, device=device, compute_type=compute_type)
            segments_iter, info = whisper.transcribe(
                samples,
                language=opts.language,
                vad_filter=True,
                word_timestamps=True,
                beam_size=5,
                initial_prompt=opts.initial_prompt,
            )
            detected_lang = str(info.language or opts.language or "unknown")

            words: list[dict[str, Any]] = []
            for seg in segments_iter:
                if seg.words:
                    for w in seg.words:
                        ws, we = float(w.start), float(w.end)
                        words.append(
                            {
                                "word": w.word,
                                "start": ws,
                                "end": we,
                                "speaker": _assign_speaker(ws, we, diar_segs),
                            }
                        )
                else:
                    ws, we = float(seg.start), float(seg.end)
                    words.append(
                        {
                            "word": seg.text,
                            "start": ws,
                            "end": we,
                            "speaker": _assign_speaker(ws, we, diar_segs),
                        }
                    )
            return words_to_turns(words), detected_lang, duration, opts.asr_model

"""Cloud diarizer #1 (recommended): OpenRouter STT (`microsoft/mai-transcribe-2.5`).

Works on any lightweight travel laptop with zero GPU:
- 30-56x realtime speed, ~$0.10/hr, top-1 on DAIS-2 multilingual conversational benchmark.
- Native speaker diarization (`diarize=true`) + word-level timestamps.
- Automatic ffmpeg MP3 chunking (25-minute chunks, ~12 MB each) so hour-long podcasts
  stay well below OpenRouter's ~25 MB multipart upload cap.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from yt_tech_review.config import find_ffmpeg, get_openrouter_key
from yt_tech_review.diarizers.base import DiarizeOptions
from yt_tech_review.formatters import fmt_ts, words_to_turns
from yt_tech_review.models import Turn


OPENROUTER_STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
DEFAULT_OPENROUTER_STT_MODEL = "microsoft/mai-transcribe-2.5"
MAX_DIRECT_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB safety margin below 25 MB cap
CHUNK_SECONDS = 25 * 60  # 25 min @ 64kbps mono MP3 ~= 12 MB


def _prepare_upload_chunks(audio_path: Path, tmp_dir: Path) -> list[tuple[Path, float]]:
    """Return list of (mp3_chunk_path, start_offset_sec) ready for OpenRouter multipart upload."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        if audio_path.stat().st_size > MAX_DIRECT_UPLOAD_BYTES:
            raise RuntimeError(
                f"Audio file is {audio_path.stat().st_size / (1024*1024):.1f} MB (>20 MB) and ffmpeg is not found to chunk it."
            )
        return [(audio_path, 0.0)]

    # Transcode to compact 16kHz mono 64kbps MP3 (cuts size ~2-3x and ensures wide MIME compatibility)
    compact_mp3 = tmp_dir / "compact.mp3"
    res = subprocess.run(
        [ffmpeg, "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-b:a", "64k", str(compact_mp3)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not compact_mp3.exists():
        return [(audio_path, 0.0)]

    if compact_mp3.stat().st_size <= MAX_DIRECT_UPLOAD_BYTES:
        return [(compact_mp3, 0.0)]

    # Split into 25-minute MP3 chunks (~12 MB each)
    pattern = tmp_dir / "chunk_%02d.mp3"
    sres = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(compact_mp3),
            "-f",
            "segment",
            "-segment_time",
            str(CHUNK_SECONDS),
            "-c",
            "copy",
            str(pattern),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    parts = sorted(tmp_dir.glob("chunk_*.mp3")) if sres.returncode == 0 else []
    if not parts:
        return [(compact_mp3, 0.0)]

    # Probe exact duration of each chunk so cumulative offsets stay second-accurate
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe" if ffmpeg.lower().endswith(".exe") else "ffprobe"))
    result: list[tuple[Path, float]] = []
    offset = 0.0
    for p in parts:
        if p.stat().st_size < 4_000:
            continue
        result.append((p, offset))
        pr = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)],
            capture_output=True,
            text=True,
        )
        try:
            offset += float((pr.stdout or "0").strip())
        except ValueError:
            offset += float(CHUNK_SECONDS)
    return result


def _fold_extra_speakers(turns: list[Turn], max_speakers: int) -> list[Turn]:
    """If num_speakers is known and tight overlaps spawned a minor extra ID, fold minor IDs into nearest neighbor."""
    totals: dict[str, float] = defaultdict(float)
    for t in turns:
        totals[t.speaker] += max(0.0, t.end - t.start)
    if len(totals) <= max_speakers:
        return turns

    ranked = sorted(totals.keys(), key=lambda s: totals[s], reverse=True)
    keep = set(ranked[:max_speakers])

    fixed: list[Turn] = []
    for idx, t in enumerate(turns):
        if t.speaker in keep:
            fixed.append(t)
            continue
        # Pick the primary speaker that is NOT the immediately surrounding speaker (overlaps usually belong to the OTHER host)
        prev_spk = fixed[-1].speaker if fixed else None
        next_spk = next((x.speaker for x in turns[idx + 1 :] if x.speaker in keep), None)
        if prev_spk and prev_spk == next_spk:
            alternatives = [s for s in ranked[:max_speakers] if s != prev_spk]
            new_spk = alternatives[0] if alternatives else prev_spk
        else:
            new_spk = prev_spk or next_spk or ranked[0]
        fixed.append(Turn(start=t.start, end=t.end, timestamp=t.timestamp, speaker=new_spk, text=t.text))

    # Merge newly adjacent same-speaker turns within 1.6s
    merged: list[Turn] = []
    for t in fixed:
        if merged and merged[-1].speaker == t.speaker and (t.start - merged[-1].end) <= 1.6 and len(merged[-1].text) < 520:
            merged[-1].text = (merged[-1].text + " " + t.text).strip()
            merged[-1].end = t.end
        else:
            merged.append(t)
    return merged


def _normalize_speaker(raw_spk: Any) -> str:
    if raw_spk is None:
        return "SPEAKER_00"
    if str(raw_spk).isdigit():
        return f"SPEAKER_{int(raw_spk):02d}"
    return str(raw_spk)


def _parse_openrouter_response(data: dict[str, Any], offset_sec: float) -> tuple[list[Turn], float, str | None]:
    duration = float(data.get("duration") or (data.get("usage") or {}).get("seconds") or 0.0)
    lang = data.get("language")
    segments = data.get("segments") or []
    raw_words = data.get("words") or []

    # If a single-speaker monologue (or long turn) came back as one giant segment AND word timestamps exist,
    # prefer word-level grouping with segment speaker labels for accurate per-paragraph timestamps.
    has_overlong_segment = any(
        (float(seg.get("end") or 0.0) - float(seg.get("start") or 0.0)) > 55.0
        or len(str(seg.get("text") or "")) > 650
        for seg in segments
    )

    turns: list[Turn] = []
    if raw_words and (not segments or has_overlong_segment):
        seg_ranges = [
            (
                float(seg.get("start") or 0.0),
                float(seg.get("end") or float(seg.get("start") or 0.0)),
                _normalize_speaker(seg.get("speaker")),
            )
            for seg in segments
        ]
        words = []
        seg_idx = 0
        for w in raw_words:
            ws = float(w.get("start") or 0.0)
            we = float(w.get("end") or ws)
            if w.get("speaker") is not None:
                spk = _normalize_speaker(w.get("speaker"))
            elif seg_ranges:
                while seg_idx + 1 < len(seg_ranges) and ws > seg_ranges[seg_idx][1]:
                    seg_idx += 1
                spk = seg_ranges[seg_idx][2]
            else:
                spk = "SPEAKER_00"
            words.append(
                {
                    "word": w.get("word") or "",
                    "start": ws + offset_sec,
                    "end": we + offset_sec,
                    "speaker": spk,
                }
            )
        turns = words_to_turns(words, max_pause_sec=1.6, max_turn_sec=45.0, max_turn_chars=600)
    elif segments:
        for seg in segments:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start = round(float(seg.get("start") or 0.0) + offset_sec, 2)
            end = round(float(seg.get("end") or float(seg.get("start") or 0.0)) + offset_sec, 2)
            spk = _normalize_speaker(seg.get("speaker"))
            turns.append(Turn(start=start, end=end, timestamp=fmt_ts(start), speaker=spk, text=text))
    elif data.get("text"):
        text = str(data["text"]).strip()
        turns = [Turn(start=round(offset_sec, 2), end=round(offset_sec + duration, 2), timestamp=fmt_ts(offset_sec), speaker="SPEAKER_00", text=text)]

    return turns, duration, str(lang) if lang else None


class OpenRouterDiarizer:
    name = "openrouter+mai-2.5"
    device_label = "cloud"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_OPENROUTER_STT_MODEL) -> None:
        self.api_key = api_key or get_openrouter_key()
        self.model = model
        self.name = f"openrouter+{model.split('/')[-1]}"

    def diarize(self, audio_path: Path, opts: DiarizeOptions) -> tuple[list[Turn], str, float, str]:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install cloud extras (`pip install yt-tech-review[cloud]`) to use OpenRouter.") from exc

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-OpenRouter-Title": "yt-tech-review",
        }
        all_turns: list[Turn] = []
        total_duration = 0.0
        detected_lang = opts.language or "unknown"

        with tempfile.TemporaryDirectory() as tmp:
            chunks = _prepare_upload_chunks(audio_path, Path(tmp))
            with httpx.Client(timeout=240.0) as client:
                for chunk_path, offset_sec in chunks:
                    form: dict[str, str] = {
                        "model": self.model,
                        "response_format": "verbose_json",
                        "diarize": "true",
                    }
                    if opts.language:
                        form["language"] = opts.language
                    if opts.initial_prompt:
                        form["prompt"] = opts.initial_prompt

                    mime = "audio/mpeg" if chunk_path.suffix.lower() == ".mp3" else "audio/mp4"
                    with chunk_path.open("rb") as fh:
                        resp = client.post(
                            OPENROUTER_STT_URL,
                            headers=headers,
                            data=form,
                            files={"file": (chunk_path.name, fh, mime)},
                        )
                    # Graceful retry without `diarize` if user picked a non-diarizing OpenRouter STT model
                    if resp.status_code == 400 and "diarize" in resp.text.lower():
                        form.pop("diarize", None)
                        with chunk_path.open("rb") as fh:
                            resp = client.post(
                                OPENROUTER_STT_URL,
                                headers=headers,
                                data=form,
                                files={"file": (chunk_path.name, fh, mime)},
                            )
                    resp.raise_for_status()
                    chunk_turns, chunk_dur, chunk_lang = _parse_openrouter_response(resp.json(), offset_sec)
                    all_turns.extend(chunk_turns)
                    total_duration = max(total_duration, offset_sec + chunk_dur)
                    if chunk_lang and detected_lang == "unknown":
                        detected_lang = chunk_lang

        if opts.num_speakers and opts.num_speakers > 0:
            all_turns = _fold_extra_speakers(all_turns, opts.num_speakers)

        return all_turns, detected_lang, total_duration, self.model

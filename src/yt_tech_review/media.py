"""YouTube asset download (yt-dlp) + two-pass ffmpeg visual triage + audio chunking."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from yt_tech_review.config import find_ffmpeg, find_font_for_ffmpeg
from yt_tech_review.formatters import fmt_ts


def build_env(ffmpeg_path: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if ffmpeg_path:
        ff_dir = str(Path(ffmpeg_path).parent)
        if ff_dir.lower() not in env.get("PATH", "").lower():
            env["PATH"] = f"{env.get('PATH', '')}{os.pathsep}{ff_dir}"
    return env


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def yt_dlp_base() -> list[str]:
    # Never pass --ignore-config so user's deno / js-runtime config remains active;
    # disable thumbnail/metadata postprocessing to avoid audio-only embed errors.
    return [
        "yt-dlp",
        "--impersonate",
        "chrome",
        "--no-embed-thumbnail",
        "--no-write-thumbnail",
        "--no-embed-metadata",
    ]


def clean_vtt(vtt_path: Path, out_txt: Path) -> dict[str, int]:
    text = vtt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n", text)
    out: list[str] = []
    last = ""
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        ts_idx = 0 if "-->" in lines[0] else (1 if len(lines) > 1 and "-->" in lines[1] else -1)
        if ts_idx < 0 or ts_idx + 1 >= len(lines):
            continue
        ts = lines[ts_idx].split("-->")[0].strip().split(".")[0]
        if len(ts) == 5:
            ts = f"00:{ts}"
        raw_txt = " ".join(re.sub(r"<[^>]+>", "", l) for l in lines[ts_idx + 1 :])
        raw_txt = re.sub(r"\s+", " ", raw_txt).strip()
        if raw_txt and raw_txt != last:
            out.append(f"[{ts}] {raw_txt}")
            last = raw_txt
    out_txt.write_text("\n".join(out), encoding="utf-8")
    return {"lines": len(out), "chars": sum(len(x) for x in out)}


def pick_audio_format(info: dict[str, Any]) -> str:
    orig_lang = (info.get("language") or "").split("-")[0].lower()
    formats = info.get("formats") or []
    candidates = [
        f
        for f in formats
        if f.get("vcodec") == "none"
        and f.get("acodec") not in (None, "none")
        and f.get("ext") == "m4a"
    ]
    if orig_lang:
        lang_matches = [f for f in candidates if (f.get("language") or "").lower().startswith(orig_lang)]
        if lang_matches:
            lang_matches.sort(key=lambda f: f.get("abr") or 999)
            return str(lang_matches[0]["format_id"])
    if candidates:
        candidates.sort(key=lambda f: f.get("abr") or 999)
        return str(candidates[0]["format_id"])
    return "worstaudio[ext=m4a]/worstaudio"


def pick_video_format(info: dict[str, Any]) -> str:
    formats = info.get("formats") or []
    h264_720 = [
        f
        for f in formats
        if f.get("acodec") == "none"
        and f.get("height") == 720
        and f.get("ext") == "mp4"
        and (f.get("vcodec") or "").startswith("avc1")
    ]
    if h264_720:
        h264_720.sort(key=lambda f: f.get("filesize") or f.get("filesize_approx") or 10**12)
        return str(h264_720[0]["format_id"])
    return "bv[height<=720][ext=mp4]/bv[height<=720]"


def detect_scene_timestamps(
    ffmpeg_path: str,
    video_path: Path,
    threshold: float,
    env: dict[str, str],
) -> list[float]:
    cmd = [
        ffmpeg_path,
        "-skip_frame",
        "nokey",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    res = run_cmd(cmd, env=env)
    matches = re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", res.stderr or "")
    return [float(m) for m in matches]


def select_pass1_timestamps(
    scene_pts: list[float],
    duration: float,
    max_frames: int,
    min_gap: float = 10.0,
    max_gap: float = 75.0,
) -> list[int]:
    if duration <= 0:
        return []

    filtered: list[float] = []
    for t in sorted(scene_pts):
        if t < 3.0 or t > max(3.0, duration - 3.0):
            continue
        if not filtered or (t - filtered[-1]) >= min_gap:
            filtered.append(t)

    anchors = [0.0, *filtered, duration]
    filled: list[float] = list(filtered)
    for a, b in zip(anchors, anchors[1:]):
        span = b - a
        if span > max_gap:
            inserts = int(span // max_gap)
            step = span / (inserts + 1)
            for k in range(1, inserts + 1):
                filled.append(a + step * k)

    filled_ints = sorted(set(int(round(t)) for t in filled if 2.0 <= t <= max(2.0, duration - 2.0)))
    if not filled_ints:
        return [int(duration / 2)]

    if len(filled_ints) > max_frames:
        step = (len(filled_ints) - 1) / (max_frames - 1)
        filled_ints = sorted(set(filled_ints[int(round(i * step))] for i in range(max_frames)))
    return filled_ints


def extract_frame(ffmpeg_path: str, video_path: Path, ts_str: str, out_jpg: Path, env: dict[str, str]) -> bool:
    cmd = [
        ffmpeg_path,
        "-y",
        "-ss",
        ts_str,
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_jpg),
    ]
    res = run_cmd(cmd, env=env)
    return res.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 0


def build_contact_sheets(
    ffmpeg_path: str,
    frame_records: list[dict[str, Any]],
    frames_dir: Path,
    env: dict[str, str],
    per_sheet: int = 16,
) -> list[str]:
    if not frame_records:
        return []
    font = find_font_for_ffmpeg()
    sheet_paths: list[str] = []

    for chunk_idx in range(0, len(frame_records), per_sheet):
        chunk = frame_records[chunk_idx : chunk_idx + per_sheet]
        cols = 4 if len(chunk) > 9 else 3
        inputs: list[str] = []
        filter_parts: list[str] = []
        layout_parts: list[str] = []

        for i, rec in enumerate(chunk):
            inputs.extend(["-i", rec["path"]])
            base_filter = (
                f"[{i}:v]scale=640:360:force_original_aspect_ratio=decrease,"
                f"pad=640:360:(ow-iw)/2:(oh-ih)/2"
            )
            if font:
                label = f"#{rec['index']:02d} {rec['timestamp']}".replace(":", r"\:")
                base_filter += (
                    f",drawtext=fontfile='{font}':text='{label}':"
                    f"x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=5"
                )
            filter_parts.append(f"{base_filter}[v{i}]")
            r, c = divmod(i, cols)
            layout_parts.append(f"{c * 640}_{r * 360}")

        stack_inputs = "".join(f"[v{i}]" for i in range(len(chunk)))
        if len(chunk) == 1:
            filter_complex = filter_parts[0].replace("[v0]", "[out]")
        else:
            filter_complex = (
                ";".join(filter_parts)
                + f";{stack_inputs}xstack=inputs={len(chunk)}:layout={'|'.join(layout_parts)}:fill=black[out]"
            )

        sheet_num = (chunk_idx // per_sheet) + 1
        sheet_path = frames_dir / f"contact_sheet_{sheet_num}.jpg"
        cmd = [
            ffmpeg_path,
            "-y",
            *inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(sheet_path),
        ]
        res = run_cmd(cmd, env=env)
        if res.returncode == 0 and sheet_path.exists():
            sheet_paths.append(str(sheet_path))

    return sheet_paths


def segment_audio(
    ffmpeg_path: str,
    audio_path: Path,
    chunks_dir: Path,
    chunk_minutes: int,
    duration: float,
    env: dict[str, str],
) -> list[dict[str, Any]]:
    chunk_sec = max(60, int(chunk_minutes * 60))
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pattern = chunks_dir / f"part_%02d{audio_path.suffix}"
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_sec),
        "-c",
        "copy",
        str(pattern),
    ]
    res = run_cmd(cmd, env=env)
    if res.returncode != 0:
        return []
    parts = sorted(chunks_dir.glob(f"part_*{audio_path.suffix}"))
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(parts):
        if len(parts) > 1 and p.stat().st_size < 80_000:
            continue
        start_s = idx * chunk_sec
        end_s = min(int(duration), (idx + 1) * chunk_sec) if duration > 0 else (idx + 1) * chunk_sec
        out.append(
            {
                "index": idx,
                "range": f"{fmt_ts(start_s)}-{fmt_ts(end_s)}",
                "path": str(p),
                "size_bytes": p.stat().st_size,
            }
        )
    return out


def extract_zoom_frames(out_dir: Path, timestamps_csv: str) -> list[dict[str, str]]:
    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg not found")
    video_path = out_dir / "video_720p.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"{video_path} not found. Run prepare without --no-video first.")
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(ffmpeg_path)

    extracted: list[dict[str, str]] = []
    for raw_ts in timestamps_csv.split(","):
        ts = raw_ts.strip()
        if not ts:
            continue
        jpg = frames_dir / f"zoom_{ts.replace(':', '_')}.jpg"
        if extract_frame(ffmpeg_path, video_path, ts, jpg, env):
            extracted.append({"timestamp": ts, "path": str(jpg)})
    return extracted


def run_pass1_visuals(
    ffmpeg_path: str,
    video_path: Path,
    frames_dir: Path,
    duration: float,
    max_frames: int,
    scene_threshold: float,
    env: dict[str, str],
) -> dict[str, Any]:
    scene_pts = detect_scene_timestamps(ffmpeg_path, video_path, scene_threshold, env)
    timestamps = select_pass1_timestamps(scene_pts, duration=duration, max_frames=max_frames)
    frame_records: list[dict[str, Any]] = []
    for idx, sec in enumerate(timestamps, start=1):
        ts_str = fmt_ts(sec)
        jpg = frames_dir / f"frame_{idx:02d}_{ts_str.replace(':', '_')}.jpg"
        if extract_frame(ffmpeg_path, video_path, ts_str, jpg, env):
            frame_records.append({"index": idx, "timestamp": ts_str, "path": str(jpg)})
    sheets = build_contact_sheets(ffmpeg_path, frame_records, frames_dir, env=env, per_sheet=16)
    return {
        "scene_changes_detected": len(scene_pts),
        "scene_threshold": scene_threshold,
        "frames_extracted": len(frame_records),
        "contact_sheets": sheets,
        "frames": frame_records,
    }


def prepare_media(
    url: str,
    out_dir: Path,
    *,
    no_video: bool = False,
    force_audio: bool = False,
    chunk_minutes: int = 18,
    max_frames: int = 24,
    scene_threshold: float = 0.22,
    force: bool = False,
) -> dict[str, Any]:
    """Download metadata, subtitles/audio, and Pass-1 visual contact sheets (idempotent/cached)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = find_ffmpeg()
    env = build_env(ffmpeg_path)

    manifest: dict[str, Any] = {
        "url": url,
        "ffmpeg": ffmpeg_path,
        "warnings": [],
    }

    # 1. Metadata (cached unless --force)
    info_path = out_dir / "video.info.json"
    if force or not info_path.exists():
        meta_cmd = [
            *yt_dlp_base(),
            "--skip-download",
            "--write-info-json",
            "-o",
            str(out_dir / "video.%(ext)s"),
            url,
        ]
        res = run_cmd(meta_cmd, env=env)
        if not info_path.exists():
            raise RuntimeError(f"Failed to fetch video metadata:\n{res.stderr[-500:]}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    orig_lang = (info.get("language") or "").split("-")[0].lower()
    manual_subs = list((info.get("subtitles") or {}).keys())
    auto_subs = list((info.get("automatic_captions") or {}).keys())
    duration = float(info.get("duration") or 0)

    manifest.update(
        {
            "title": info.get("title"),
            "channel": info.get("channel"),
            "upload_date": info.get("upload_date"),
            "duration": duration,
            "duration_string": info.get("duration_string"),
            "language": info.get("language"),
            "chapters": info.get("chapters") or [],
            "description": info.get("description") or "",
            "manual_sub_langs": manual_subs,
            "has_auto_subs": bool(auto_subs),
        }
    )

    # 2. Hybrid spoken content: manual subs -> transcript.txt; otherwise compact audio.m4a
    chosen_manual_lang = None
    for cand in [orig_lang, "ru", "en"]:
        if not cand:
            continue
        for k in manual_subs:
            if k.lower() == cand or k.lower().startswith(f"{cand}-"):
                chosen_manual_lang = k
                break
        if chosen_manual_lang:
            break

    transcript_path = out_dir / "transcript.txt"
    if chosen_manual_lang:
        if force or not transcript_path.exists():
            sub_cmd = [
                *yt_dlp_base(),
                "--skip-download",
                "--write-subs",
                "--sub-langs",
                chosen_manual_lang,
                "--sub-format",
                "vtt/srt",
                "-o",
                str(out_dir / "sub.%(ext)s"),
                url,
            ]
            run_cmd(sub_cmd, env=env)
            vtts = sorted(out_dir.glob("sub.*.vtt"))
            if vtts:
                stats = clean_vtt(vtts[0], transcript_path)
                manifest["transcript"] = {
                    "path": str(transcript_path),
                    "source": "manual_subtitles",
                    "lang": chosen_manual_lang,
                    **stats,
                }
        else:
            txt = transcript_path.read_text(encoding="utf-8", errors="ignore")
            manifest["transcript"] = {
                "path": str(transcript_path),
                "source": "manual_subtitles",
                "lang": chosen_manual_lang,
                "lines": len(txt.splitlines()),
                "chars": len(txt),
                "cached": True,
            }

    need_audio = force_audio or ("transcript" not in manifest)
    if need_audio:
        existing_audios = sorted(out_dir.glob("audio.*"))
        audio_fmt = pick_audio_format(info)
        if force or not existing_audios:
            audio_cmd = [*yt_dlp_base(), "-f", audio_fmt, "-o", str(out_dir / "audio.%(ext)s"), url]
            ares = run_cmd(audio_cmd, env=env)
            existing_audios = sorted(out_dir.glob("audio.*"))
            if not existing_audios:
                manifest["warnings"].append(f"Audio download failed: {ares.stderr[-300:]}")
        if existing_audios:
            audio_file = existing_audios[0]
            audio_info: dict[str, Any] = {
                "path": str(audio_file),
                "format_id": audio_fmt,
                "size_bytes": audio_file.stat().st_size,
            }
            if ffmpeg_path and duration > (chunk_minutes + 2) * 60:
                chunks = segment_audio(ffmpeg_path, audio_file, out_dir / "chunks", chunk_minutes, duration, env)
                if chunks:
                    audio_info["chunks"] = chunks
            manifest["audio"] = audio_info

    # 3. Pass-1 Visual triage (cached video download)
    if not no_video and ffmpeg_path:
        video_fmt = pick_video_format(info)
        video_path = out_dir / "video_720p.mp4"
        if force or not video_path.exists():
            vid_cmd = [*yt_dlp_base(), "-f", video_fmt, "-o", str(video_path), url]
            vres = run_cmd(vid_cmd, env=env)
            if not video_path.exists():
                manifest["warnings"].append(f"Video download failed: {vres.stderr[-300:]}")
        if video_path.exists():
            manifest["video"] = {
                "path": str(video_path),
                "format_id": video_fmt,
                "size_bytes": video_path.stat().st_size,
            }
            manifest["visuals"] = run_pass1_visuals(
                ffmpeg_path=ffmpeg_path,
                video_path=video_path,
                frames_dir=frames_dir,
                duration=duration,
                max_frames=max_frames,
                scene_threshold=scene_threshold,
                env=env,
            )
    elif not no_video and not ffmpeg_path:
        manifest["warnings"].append("ffmpeg not found; skipped visual frame extraction.")

    return manifest

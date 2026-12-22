"""Environment discovery and portable configuration (zero hardcoded machine paths)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Minimal .env loader (does not overwrite already-set OS environment variables)."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path.home() / ".config" / "yt-tech-review" / ".env"]
    for p in candidates:
        if not p or not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and not os.environ.get(key):
                os.environ[key] = val


def find_ffmpeg() -> str | None:
    override = os.environ.get("FFMPEG_PATH", "").strip()
    if override and Path(override).exists():
        return override
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in (
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if Path(cand).exists():
            return cand
    return None


def find_font_for_ffmpeg() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path.replace("\\", "/").replace(":", r"\:")
    return None


def get_hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.exists():
        val = cached.read_text(encoding="utf-8", errors="ignore").strip()
        if val:
            return val
    return None


def get_openrouter_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY", "").strip() or None


def get_deepgram_key() -> str | None:
    return os.environ.get("DEEPGRAM_API_KEY", "").strip() or None


def get_openai_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY", "").strip() or None


def get_models_dir() -> Path:
    override = os.environ.get("YTREVIEW_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    # Check existing Antigravity skill models cache if present, else standard user cache
    skill_cache = Path.home() / ".gemini" / "config" / "skills" / "youtube-tech-review" / "models"
    if skill_cache.exists():
        return skill_cache
    return Path.home() / ".cache" / "yt-tech-review" / "models"


def detect_cuda_gpu() -> tuple[bool, str | None]:
    """Detect NVIDIA CUDA GPU without requiring torch to be installed."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    # Lightweight fallback via nvidia-smi
    smi = shutil.which("nvidia-smi")
    if smi:
        import subprocess

        res = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return True, res.stdout.strip().splitlines()[0].strip()
    return False, None


@dataclass(frozen=True)
class EnvironmentReport:
    yt_dlp: str | None
    ffmpeg: str | None
    deno: str | None
    has_cuda: bool
    gpu_name: str | None
    has_hf_token: bool
    has_openrouter_key: bool
    has_deepgram_key: bool
    has_openai_key: bool
    has_whisperx: bool
    has_sherpa: bool
    models_dir: str
    offline_models_ready: bool


def probe_environment() -> EnvironmentReport:
    load_dotenv_file()
    has_cuda, gpu_name = detect_cuda_gpu()
    models_dir = get_models_dir()
    seg = models_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    emb = models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

    def can_import(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    return EnvironmentReport(
        yt_dlp=shutil.which("yt-dlp"),
        ffmpeg=find_ffmpeg(),
        deno=shutil.which("deno"),
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        has_hf_token=bool(get_hf_token()),
        has_openrouter_key=bool(get_openrouter_key()),
        has_deepgram_key=bool(get_deepgram_key()),
        has_openai_key=bool(get_openai_key()),
        has_whisperx=can_import("whisperx"),
        has_sherpa=can_import("sherpa_onnx") and can_import("faster_whisper"),
        models_dir=str(models_dir),
        offline_models_ready=seg.exists() and emb.exists(),
    )

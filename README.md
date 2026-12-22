# yt-tech-review

[![CI](https://github.com/ergon73/yt-tech-review/actions/workflows/ci.yml/badge.svg)](https://github.com/ergon73/yt-tech-review/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hybrid CLI & Agent Skill for deep technical breakdowns of YouTube videos in **Lite** and **Hard** modes.

Designed around a single portable core that works identically:
- **On a lightweight travel laptop (Cloud-first, no GPU):** fast `yt-dlp` + `ffmpeg` + cloud ASR/diarization (**Deepgram Nova-3** or **OpenAI `gpt-4o-transcribe-diarize`**).
- **At home on an NVIDIA GPU workstation:** zero-cost local **WhisperX `large-v3` + `pyannote/speaker-diarization-community-1`** (with automatic zero-token offline fallback to **`faster-whisper` + `sherpa-onnx`**).

## Modes

| Mode | Use case | Spoken pipeline | Visual pipeline |
|---|---|---|---|
| **Lite** | Fast understanding of core ideas, architecture, and numbers | Manual subtitles if available; otherwise compact `m4a` audio (auto-chunked every 18 min when >20 min) | Two-pass `ffmpeg` (`select='gt(scene,0.22)'` -> labeled 4x4 contact sheets -> 720p zoom); skip with `--podcast` |
| **Hard** | Every word, exact quote, and second-accurate speaker timestamp `[HH:MM:SS] Speaker:` matters | Pluggable ASR + diarization (`--diar-engine auto` or `--cloud`): Cloud API on travel laptops, local GPU at home + contextual `initial_prompt` from title/chapters | Same two-pass `ffmpeg` (optional `--podcast` skip) |

### Hybrid Auto-Routing (`--diar-engine auto`)

- **Travel laptop (no GPU) or `--cloud`:** `deepgram` (Nova-3, ~20s/hr) -> `openai` (`gpt-4o-transcribe-diarize`) -> local CPU fallback (if installed)
- **Home CUDA GPU workstation:** `whisperx` (`large-v3` + wav2vec2 + `pyannote community-1`, requires `HF_TOKEN`) -> `sherpa` (offline `faster-whisper` + `sherpa-onnx`, zero token) -> `deepgram` -> `openai`

## Quickstart

### 1. Travel Laptop — Cloud-First (no GPU, ~5 sec install)

```bash
git clone https://github.com/ergon73/yt-tech-review.git
cd yt-tech-review
uv venv
uv pip install -e ".[cloud]"
cp .env.example .env   # set DEEPGRAM_API_KEY or OPENAI_API_KEY
ytreview doctor
```

### 2. Home NVIDIA GPU Workstation (RTX 30/40/50)

```bash
git clone https://github.com/ergon73/yt-tech-review.git
cd yt-tech-review
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio torchvision
uv pip install -e ".[local-gpu,cloud]"
ytreview download-models   # optional zero-token sherpa-onnx offline fallback
ytreview doctor
```

*(For `WhisperX + pyannote`, accept terms on [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) and run `hf auth login` or set `HF_TOKEN`.)*

### 3. Install as an Antigravity Global Skill

Copy [`skill/SKILL.md`](skill/SKILL.md) to `~/.gemini/config/skills/youtube-tech-review/SKILL.md` so any new chat automatically runs `ytreview` with the canonical 5-section report template (`TL;DR` + breakdown + tables + standalone **Primary-Source Fact-Check** + timestamps).

## CLI Usage

```bash
# Check tools, GPU, API keys, and which Hard engine will be chosen automatically
ytreview doctor

# Lite breakdown assets (slides + subtitles/audio)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/vid1

# Hard mode podcast (auto: local GPU at home, cloud API on travel laptop)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/pod1 --mode hard --podcast

# Force Cloud-first Hard mode even on a GPU machine
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/pod1 --mode hard --podcast --cloud

# Apply real speaker names to transcript_diarized.{json,md}
ytreview rename --out-dir ./work/pod1 --map "SPEAKER_00=Alice,SPEAKER_01=Bob"

# Pass-2 crisp 720p zoom at exact timestamps
ytreview zoom --out-dir ./work/vid1 --times "00:04:56,00:11:18"
```

Re-running `ytreview prepare` on the same `--out` directory reuses cached downloads and diarization results automatically (pass `--force` to regenerate).

## Roadmap

- **v0.2 (current):** Modular hybrid Python package (`ytreview`), Cloud-first (`Deepgram Nova-3`, `OpenAI`) + local GPU (`WhisperX + pyannote community-1`, offline `sherpa-onnx`), contextual `initial_prompt`, idempotent stage caching, portable Antigravity Skill, GitHub Actions CI.
- **v0.3 (planned):** Additional cloud diarizers (ElevenLabs Scribe / Gemini audio), standalone `ytreview analyze` (LLM report + web fact-check without IDE), one-command laptop bootstrap (`install.ps1` / `install.sh`).

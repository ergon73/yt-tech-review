# yt-tech-review

Hybrid CLI & Agent Skill for deep technical breakdowns of YouTube videos in **Lite** and **Hard** modes.

Designed to work identically both **at home on an NVIDIA GPU workstation** (zero API cost) and **on a lightweight travel laptop without a GPU** (via fast cloud ASR/diarization APIs), with clean Python APIs ready for a Telegram bot or Web UI.

## Modes

| Mode | Use case | Spoken pipeline | Visual pipeline |
|---|---|---|---|
| **Lite** | Fast understanding of core ideas, architecture, and numbers | Manual subtitles if available; otherwise compact `m4a` audio (auto-chunked every 18 min when >20 min) | Two-pass `ffmpeg` (`select='gt(scene,0.22)'` -> labeled 4x4 contact sheets -> 720p zoom); skip with `--podcast` |
| **Hard** | Every word, exact quote, and second-accurate speaker timestamp `[HH:MM:SS] Speaker:` matters | Pluggable ASR + diarization (`--diar-engine auto`): local GPU at home, cloud API on the road + contextual `initial_prompt` from title/chapters | Same two-pass `ffmpeg` (optional `--podcast` skip) |

### Hybrid Auto-Routing (`--diar-engine auto`)

- **With CUDA GPU (home PC):** `whisperx` (`large-v3` + wav2vec2 + `pyannote community-1`, requires `HF_TOKEN`) -> `sherpa` (offline `faster-whisper` + `sherpa-onnx`, zero token) -> `deepgram` -> `openai`
- **Without GPU (travel laptop / VPS):** `deepgram` (Nova-3, ~20s/hr) -> `openai` (`gpt-4o-transcribe-diarize`) -> `sherpa` (CPU fallback) -> `whisperx` (CPU fallback)

## Quickstart

### 1. Lightweight Travel Laptop (no GPU, ~5 sec install)

```bash
uv venv
uv pip install -e ".[cloud]"
cp .env.example .env   # add DEEPGRAM_API_KEY or OPENAI_API_KEY
ytreview doctor
```

### 2. Home NVIDIA GPU Workstation (RTX 30/40/50)

```bash
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio torchvision
uv pip install -e ".[local-gpu,cloud]"
ytreview download-models   # optional zero-token sherpa-onnx offline fallback
ytreview doctor
```

*(For `WhisperX + pyannote`, accept terms on `pyannote/speaker-diarization-community-1` and run `hf auth login` or set `HF_TOKEN`.)*

## CLI Usage

```bash
# Check tools, GPU, API keys, and which Hard engine will be chosen automatically
ytreview doctor

# Lite breakdown assets (slides + subtitles/audio)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/vid1

# Hard mode podcast (verbatim diarized transcript, skips talking-head video)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/pod1 --mode hard --podcast

# Apply real speaker names to transcript_diarized.{json,md}
ytreview rename --out-dir ./work/pod1 --map "SPEAKER_00=Alice,SPEAKER_01=Bob"

# Pass-2 crisp 720p zoom at exact timestamps
ytreview zoom --out-dir ./work/vid1 --times "00:04:56,00:11:18"
```

Re-running `ytreview prepare` on the same `--out` directory reuses cached downloads and diarization results automatically (pass `--force` to regenerate).

## Roadmap

- **v0.2 (current):** Modular Python package, hybrid local-GPU + cloud diarization (`WhisperX`, `sherpa-onnx`, `Deepgram Nova-3`, `OpenAI`), contextual `initial_prompt`, idempotent caching, portable Antigravity Skill (`skill/SKILL.md`), unit tests.
- **v0.3 (next):** Standalone LLM report + web fact-check adapter (`ytreview analyze`) + Telegram bot interface (send link from phone -> receive `TL;DR`, breakdown, and diarized transcript in chat / Obsidian).

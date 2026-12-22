# yt-tech-review

[![CI](https://github.com/ergon73/yt-tech-review/actions/workflows/ci.yml/badge.svg)](https://github.com/ergon73/yt-tech-review/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hybrid CLI & Agent Skill for deep technical breakdowns of YouTube videos in **Lite** and **Hard** modes.

Designed around a single portable core that works identically:
- **On a lightweight travel laptop (Cloud-first, no GPU):** a single **`OPENROUTER_API_KEY`** powers **Microsoft `MAI-Transcribe-2.5`** (#1 on DAIS-2 multilingual conversational ASR, ~\$0.10/hr, 30–56x realtime, native diarization, automatic MP3 chunking for >20 MB podcasts) plus optional **`--polish`** post-ASR phonetic term correction! Also supports **Deepgram Nova-3** and **OpenAI `gpt-4o-transcribe-diarize`** as cloud fallbacks.
- **At home on an NVIDIA GPU workstation:** zero-cost local **WhisperX `large-v3` + `pyannote/speaker-diarization-community-1`** (with automatic zero-token offline fallback to **`faster-whisper` + `sherpa-onnx`**).

## Modes

| Mode | Use case | Spoken pipeline | Visual pipeline |
|---|---|---|---|
| **Lite** | Fast understanding of core ideas, architecture, and numbers | Manual subtitles if available; otherwise compact `m4a` audio (auto-chunked every 18 min when >20 min) | Two-pass `ffmpeg` (`select='gt(scene,0.22)'` -> labeled 4x4 contact sheets -> 720p zoom); skip with `--podcast` |
| **Hard** | Every word, exact quote, and second-accurate speaker timestamp `[HH:MM:SS] Speaker:` matters | Pluggable ASR + diarization (`--diar-engine auto` or `--cloud`) + built-in AI/Dev glossary + optional `--polish` LLM phonetic term correction | Same two-pass `ffmpeg` (optional `--podcast` skip) |

### Hybrid Auto-Routing (`--diar-engine auto`)

- **Travel laptop (no GPU) or `--cloud`:** `openrouter` (`microsoft/mai-transcribe-2.5`, ~\$0.10/hr) -> `deepgram` (Nova-3) -> `openai` (`gpt-4o-transcribe-diarize`) -> local CPU fallback (if installed)
- **Home CUDA GPU workstation:** `whisperx` (`large-v3` + wav2vec2 + `pyannote community-1`) -> `sherpa` (offline `faster-whisper` + `sherpa-onnx`, zero token) -> `openrouter` -> `deepgram` -> `openai`

## Quickstart

### 1. Travel Laptop — Cloud-First (no GPU, ~5 sec install)

```bash
git clone https://github.com/ergon73/yt-tech-review.git
cd yt-tech-review
uv venv
uv pip install -e ".[cloud]"
cp .env.example .env   # set OPENROUTER_API_KEY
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

Copy [`skill/SKILL.md`](skill/SKILL.md) to `~/.gemini/config/skills/youtube-tech-review/SKILL.md` so any new chat automatically runs `ytreview` with the canonical 5-section report template (`TL;DR` + breakdown + tables + standalone **Primary-Source Fact-Check** + timestamps) while keeping English technical terms untranslated inside Russian text.

## CLI Usage

```bash
# Check tools, GPU, API keys, and which Hard engine will be chosen automatically
ytreview doctor

# Lite breakdown assets (slides + subtitles/audio)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/vid1

# Hard mode podcast (auto: local GPU at home, OpenRouter MAI-2.5 on travel laptop)
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/pod1 --mode hard --podcast --polish

# Force Cloud-first Hard mode (OpenRouter MAI-2.5 + post-ASR polish) even on a GPU workstation
ytreview prepare "https://www.youtube.com/watch?v=VIDEO_ID" --out ./work/pod1 --mode hard --podcast --cloud --polish --num-speakers 2

# Run post-ASR phonetic term correction separately on an existing transcript
ytreview polish --out-dir ./work/pod1

# Apply real speaker names to transcript_diarized.{json,md}
ytreview rename --out-dir ./work/pod1 --map "SPEAKER_00=Alice,SPEAKER_01=Bob"

# Pass-2 crisp 720p zoom at exact timestamps
ytreview zoom --out-dir ./work/vid1 --times "00:04:56,00:11:18"
```

Re-running `ytreview prepare` on the same `--out` directory reuses cached downloads and diarization results automatically (pass `--force` to regenerate).

## Changelog

- **v0.3.0:** Added `OpenRouter` Cloud-first diarizer (`microsoft/mai-transcribe-2.5` with automatic 25-min MP3 chunking and speaker-overlap folding), built-in AI/Dev `glossary` + metadata term extractor, and `--polish` / `ytreview polish` post-ASR LLM phonetic term correction with strict verbatim guardrails.
- **v0.2.0:** Modular hybrid Python package (`ytreview`), local GPU (`WhisperX + pyannote community-1`, offline `sherpa-onnx`) + Cloud (`Deepgram Nova-3`, `OpenAI`), two-pass `ffmpeg` contact sheets, portable Antigravity Skill, GitHub Actions CI.

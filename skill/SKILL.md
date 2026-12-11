---
name: youtube-tech-review
description: >-
  Portable hybrid YouTube technical video review skill (Lite & Hard modes)
  backed by the `ytreview` CLI. Works both on a GPU workstation (WhisperX +
  pyannote / offline sherpa-onnx) and on a lightweight travel laptop without a
  GPU (Deepgram Nova-3 / OpenAI cloud diarization). Use when the user shares a
  YouTube link and asks for a breakdown, review, summary, or diarized transcript
  ("разбор видео", "разбор lite", "разбор hard", "дословная стенограмма").
---

# YouTube Technical Video Review (`ytreview` Hybrid Skill)

Portable, hardware-independent technical analysis of YouTube videos in **Lite** and **Hard** modes.

## Mode Selection

- **Lite** *(default)*: fast structured review using manual subtitles or chunked audio + two-pass `ffmpeg` visual contact sheets (`ytreview prepare <url> --out <dir>`).
- **Hard**: verbatim second-accurate diarized transcript + deep breakdown + mandatory primary-source fact-checking (`ytreview prepare <url> --out <dir> --mode hard`).
  - `--diar-engine auto` automatically routes to **local GPU (`whisperx` / `sherpa`)** when CUDA is present, or **cloud API (`deepgram` / `openai`)** when running on a travel laptop without a GPU.

## Workflow

1. **Check Environment (first run on a new machine):**
   ```bash
   ytreview doctor
   ```
2. **Prepare Assets:**
   - Standard tech video (Lite): `ytreview prepare "<URL>" --out "<SCRATCH_DIR>"`
   - Podcast / interview (Lite): `ytreview prepare "<URL>" --out "<SCRATCH_DIR>" --podcast`
   - Verbatim diarized (Hard): `ytreview prepare "<URL>" --out "<SCRATCH_DIR>" --mode hard [--podcast] [--num-speakers N]`
3. **Resolve Speaker Names (Hard mode):**
   - Inspect `manifest.json` -> `diarization.speakers_summary` and match `SPEAKER_00`, `SPEAKER_01`, ... to real names from title/description/quotes.
   - Apply real names:
     ```bash
     ytreview rename --out-dir "<SCRATCH_DIR>" --map "SPEAKER_00=Name 1,SPEAKER_01=Name 2"
     ```
4. **Two-Pass Visual Inspection (when `visuals.contact_sheets` exist):**
   - Read `frames/contact_sheet_*.jpg` (4x4 grids with `#NN HH:MM:SS` badges).
   - Zoom into dense slides/tables/UI via `frames/frame_NN_*.jpg` or `ytreview zoom --out-dir "<SCRATCH_DIR>" --times "00:04:56,00:11:18"`.
5. **Primary-Source Fact-Checking:**
   - Verify claims, benchmark numbers, architectures, and cited incidents via `search_web` against official docs/reports/papers.
   - Explicitly flag any discrepancies between spoken claims, on-screen evidence, and primary sources.
6. **Canonical 5-Section Output:**
   1. `## TL;DR` *(5–7 lines + one-line fact-check verdict)*
   2. `## Архитектура / Ключевые блоки` *(with speaker separation & `[HH:MM:SS]` quotes)*
   3. `## Бенчмарки / Сравнения`
   4. `## Фактчекинг по первоисточникам (видео vs реальность)` *(table: Заявлено | Статус | Первоисточник)*
   5. `## Инженерный вердикт и таймкоды`

In **Hard** mode, always export **two** `.md` artifacts: `<slug>_transcript_diarized.md` and `<slug>_breakdown.md`.

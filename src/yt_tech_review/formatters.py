"""Formatting, paragraph splitting, prompt building, and Markdown export helpers."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from yt_tech_review.models import DiarizationResult, SpeakerStats, Turn


def fmt_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_initial_prompt(
    title: str | None = None,
    channel: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
    max_chars: int = 220,
) -> str | None:
    """Build a concise domain/proper-noun hint prompt for Whisper ASR to reduce name typos."""
    parts: list[str] = []
    if title:
        parts.append(title.strip())
    if channel:
        parts.append(channel.strip())
    if chapters:
        chap_titles = [str(c.get("title", "")).strip() for c in chapters[:6] if c.get("title")]
        if chap_titles:
            parts.append("; ".join(chap_titles))
    if not parts:
        return None
    prompt = ". ".join(parts)
    if len(prompt) > max_chars:
        prompt = prompt[: max_chars - 1].rsplit(" ", 1)[0]
    return prompt.strip() or None


def words_to_turns(
    words: list[dict[str, Any]],
    max_pause_sec: float = 1.6,
    max_turn_sec: float = 35.0,
    max_turn_chars: int = 520,
) -> list[Turn]:
    """Group word-level speaker-tagged tokens into clean, readable dialogue turns and paragraphs."""
    turns: list[Turn] = []
    cur: Turn | None = None

    for w in words:
        text = (w.get("word") or "").strip()
        if not text:
            continue
        spk = w.get("speaker") or "SPEAKER_00"
        ws = float(w.get("start") or 0.0)
        we = float(w.get("end") or ws)

        at_sentence_end = cur is not None and cur.text.rstrip().endswith((".", "!", "?", "…"))
        start_new = False
        if cur is None:
            start_new = True
        elif cur.speaker != spk:
            start_new = True
        elif (ws - cur.end) > max_pause_sec:
            start_new = True
        elif at_sentence_end and ((we - cur.start) > max_turn_sec or len(cur.text) >= max_turn_chars):
            start_new = True

        if start_new:
            if cur is not None:
                turns.append(cur)
            cur = Turn(
                start=round(ws, 2),
                end=round(we, 2),
                timestamp=fmt_ts(ws),
                speaker=spk,
                text=text,
            )
        else:
            assert cur is not None
            cur.end = round(max(cur.end, we), 2)
            # Attach punctuation and Russian hyphens ("-то", "-либо", "low-level") cleanly
            if text[0] in ".,!?;:)]»-":
                cur.text += text
            else:
                cur.text += " " + text

    if cur is not None:
        turns.append(cur)

    # Smooth single/two-word spurious speaker flips (<0.45s) sandwiched by the same speaker
    if len(turns) >= 3:
        smoothed: list[Turn] = [turns[0]]
        for i in range(1, len(turns) - 1):
            prev_t = smoothed[-1]
            t = turns[i]
            next_t = turns[i + 1]
            if (
                prev_t.speaker == next_t.speaker
                and t.speaker != prev_t.speaker
                and (t.end - t.start) < 0.45
                and len(t.text.split()) <= 2
            ):
                prev_t.text = (prev_t.text + " " + t.text).strip()
                prev_t.end = t.end
            else:
                smoothed.append(t)
        smoothed.append(turns[-1])

        merged: list[Turn] = []
        for t in smoothed:
            if (
                merged
                and merged[-1].speaker == t.speaker
                and (t.start - merged[-1].end) <= max_pause_sec
                and (len(merged[-1].text) + len(t.text)) < max_turn_chars
                and (t.end - merged[-1].start) <= max_turn_sec
            ):
                merged[-1].text = (merged[-1].text + " " + t.text).strip()
                merged[-1].end = t.end
            else:
                merged.append(t)
        turns = merged

    return turns


def split_paragraphs(text: str, max_chars: int = 520) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    paras: list[str] = []
    buf = ""
    for s in sentences:
        if not buf:
            buf = s
        elif len(buf) + 1 + len(s) <= max_chars:
            buf += " " + s
        else:
            paras.append(buf)
            buf = s
    if buf:
        paras.append(buf)
    return paras


def split_long_turns(
    turns: list[Turn],
    *,
    chapters: list[dict[str, Any]] | None = None,
    max_turn_sec: float = 65.0,
    max_turn_chars: int = 680,
) -> list[Turn]:
    """Split overly long monologue turns into timestamped sentence-aligned chunks.

    Preserves exact verbatim text and aligns split boundaries with YouTube chapter
    start times whenever chapters fall inside a long turn.
    """
    chapter_starts = sorted(
        float(c["start_time"])
        for c in (chapters or [])
        if isinstance(c, dict) and c.get("start_time") is not None
    )

    result: list[Turn] = []
    for turn in turns:
        text = re.sub(r"\s+", " ", turn.text).strip()
        dur = max(0.0, float(turn.end) - float(turn.start))
        if not text:
            continue
        if dur <= max_turn_sec and len(text) <= max_turn_chars:
            result.append(turn)
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
        if len(sentences) <= 1:
            result.append(turn)
            continue

        total_chars = sum(len(s) for s in sentences)
        if total_chars <= 0:
            result.append(turn)
            continue

        # Estimate proportional [start, end] per sentence within [turn.start, turn.end]
        sent_spans: list[tuple[float, float, str]] = []
        cursor_chars = 0
        for s in sentences:
            frac_start = cursor_chars / total_chars
            cursor_chars += len(s)
            frac_end = cursor_chars / total_chars
            s_start = round(turn.start + dur * frac_start, 2)
            s_end = round(turn.start + dur * frac_end, 2)
            sent_spans.append((s_start, s_end, s))

        # Pending chapter boundaries strictly inside this turn
        pending_chaps = [c for c in chapter_starts if (turn.start + 5.0) < c < (turn.end - 5.0)]
        chap_idx = 0

        buf_sents: list[str] = []
        buf_start = sent_spans[0][0]
        buf_end = sent_spans[0][1]

        for s_start, s_end, s in sent_spans:
            crossed_chapter = False
            while chap_idx < len(pending_chaps) and s_start >= pending_chaps[chap_idx]:
                crossed_chapter = True
                chap_idx += 1

            buf_text = " ".join(buf_sents)
            would_exceed = bool(buf_sents) and (
                (len(buf_text) + 1 + len(s)) > max_turn_chars
                or (s_end - buf_start) > max_turn_sec
            )
            if buf_sents and (crossed_chapter or would_exceed):
                result.append(
                    Turn(
                        start=buf_start,
                        end=buf_end,
                        timestamp=fmt_ts(buf_start),
                        speaker=turn.speaker,
                        text=buf_text,
                    )
                )
                buf_sents = [s]
                buf_start = s_start
                buf_end = s_end
            else:
                if not buf_sents:
                    buf_start = s_start
                buf_sents.append(s)
                buf_end = s_end

        if buf_sents:
            result.append(
                Turn(
                    start=buf_start,
                    end=max(buf_end, turn.end),
                    timestamp=fmt_ts(buf_start),
                    speaker=turn.speaker,
                    text=" ".join(buf_sents),
                )
            )

    return result


def summarize_speakers(turns: list[Turn]) -> dict[str, SpeakerStats]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    samples: dict[str, list[str]] = defaultdict(list)

    for t in turns:
        totals[t.speaker] += max(0.0, float(t.end) - float(t.start))
        counts[t.speaker] += 1
        if len(samples[t.speaker]) < 3 and len(t.text) >= 20:
            samples[t.speaker].append(f"[{t.timestamp}] {t.text[:140]}")

    return {
        spk: SpeakerStats(
            turns=counts[spk],
            talk_seconds=round(totals[spk], 1),
            sample_quotes=samples[spk],
        )
        for spk in sorted(totals.keys())
    }


def write_diarization_outputs(
    out_dir: Path,
    result: DiarizationResult,
    video_title: str | None = None,
    video_url: str | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "transcript_diarized.json"
    md_path = out_dir / "transcript_diarized.md"

    result.json_path = str(json_path)
    result.markdown_path = str(md_path)
    json_path.write_text(json.dumps(result.to_dict(include_turns=True), ensure_ascii=False, indent=2), encoding="utf-8")

    heading = f"# Дословная стенограмма: {video_title}" if video_title else "# Дословная стенограмма с диаризацией"
    lines = [heading, ""]
    if video_url and video_title:
        lines.append(f"- **Видео:** [{video_title}]({video_url})")
    elif video_url:
        lines.append(f"- **Видео:** {video_url}")
    lines.append(
        f"- **Движок:** `{result.engine_used}` (ASR: `{result.asr_model}`, язык: `{result.language}`, устройство: `{result.device}`)"
    )
    lines.append(
        f"- **Длительность:** `{fmt_ts(result.duration_sec)}` | **Время обработки:** `{result.elapsed_sec} с`"
    )
    lines.extend(["", "## Спикеры", ""])
    for spk, st in result.speakers_summary.items():
        lines.append(f"- **{spk}:** {st.turns} реплик, ~{fmt_ts(st.talk_seconds)} речи")
    lines.extend(["", "---", "", "## Стенограмма", ""])

    for t in result.turns:
        paras = split_paragraphs(t.text, max_chars=520)
        lines.append(f"### [{t.timestamp}] {t.speaker}")
        lines.append("")
        for p in paras:
            lines.append(p)
            lines.append("")

    md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return json_path, md_path


def rename_speakers_in_dir(out_dir: Path, rename_spec: str) -> dict[str, Any]:
    json_path = out_dir / "transcript_diarized.json"
    if not json_path.exists():
        raise FileNotFoundError(f"{json_path} not found")
    mapping: dict[str, str] = {}
    for pair in rename_spec.split(","):
        if "=" in pair:
            old, new = pair.split("=", 1)
            mapping[old.strip()] = new.strip()

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    turns = [
        Turn(
            start=float(t["start"]),
            end=float(t["end"]),
            timestamp=str(t["timestamp"]),
            speaker=mapping.get(str(t["speaker"]), str(t["speaker"])),
            text=str(t["text"]),
        )
        for t in raw.get("turns", [])
    ]
    res = DiarizationResult(
        audio=str(raw["audio"]),
        device=str(raw["device"]),
        engine_used=str(raw["engine_used"]),
        fallback_reason=raw.get("fallback_reason"),
        asr_model=str(raw["asr_model"]),
        language=str(raw["language"]),
        duration_sec=float(raw["duration_sec"]),
        elapsed_sec=float(raw["elapsed_sec"]),
        turns=turns,
        speakers_summary=summarize_speakers(turns),
    )
    j_out, m_out = write_diarization_outputs(out_dir, res)
    return {"renamed": mapping, "json_path": str(j_out), "markdown_path": str(m_out)}

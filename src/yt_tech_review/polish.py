"""Post-ASR LLM phonetic term & proper-noun correction (via OpenRouter).

Design principles:
- NEVER paraphrases, summarizes, or drops speaker sentences.
- Sends turns in indexed JSON batches; expects strictly `{index: corrected_text}` back.
- Rejects any turn edit whose length deviates >35% from original (prevents hallucinated truncation/expansion).
- Preserves all timestamps, speaker labels, and turn count verbatim.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from yt_tech_review.config import get_openrouter_key
from yt_tech_review.formatters import summarize_speakers, write_diarization_outputs
from yt_tech_review.glossary import build_combined_glossary
from yt_tech_review.models import DiarizationResult, Turn


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_POLISH_MODEL = "google/gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are a strict verbatim ASR transcript proofreader for technical videos (AI, software engineering, startups, hardware).
Your ONLY job is to fix clear phonetic speech-to-text errors in technical terms, proper nouns, model/company/library names, and misheard numbers based on surrounding context and the provided glossary.

STRICT RULES:
1. Do NOT summarize, paraphrase, shorten, translate, or remove filler words or sentences.
2. Keep the speaker's exact wording, grammar, and language verbatim.
3. Preserve English technical terms in Latin script when standard in Russian tech speech (e.g., Opus, Verilog, assembly, Java, NVFP4, KV cache, prefill, evals / эвалы, PyPI, IDOR, BOLA, OpenAI, Anthropic, Claude, Qwen, GitHub).
4. Fix obvious phonetic ASR errors only when context makes the intended term unmistakable (e.g. "делаешь валы/авалы" -> "делаешь эвалы", "линопус" -> "блин, Opus", "в 1998 модель выполняла" after "в 2% отказ" -> "в 98% модель выполняла", "Дарио Амадея" -> "Дарио Амодей", "Irregula" -> "Irregular").
5. If a turn has NO ASR errors, omit its key or return it unchanged.
6. Return ONLY a valid JSON object mapping string turn index to corrected text: {"0": "...", "3": "..."}."""


def _is_safe_correction(original: str, corrected: str) -> bool:
    orig = original.strip()
    corr = corrected.strip()
    if not corr:
        return False
    if orig == corr:
        return True
    # Guard against accidental summarization or hallucinated expansion
    if len(orig) >= 40:
        ratio = len(corr) / max(1, len(orig))
        if ratio < 0.70 or ratio > 1.35:
            return False
    return True


def _extract_json_object(raw_content: str) -> dict[str, Any]:
    text = raw_content.strip()
    # Strip optional markdown code fences
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from polish model")
    return parsed


def polish_turns_with_llm(
    turns: list[Turn],
    *,
    api_key: str | None = None,
    model: str | None = None,
    glossary: list[str] | None = None,
    video_title: str | None = None,
    chapters: list[dict[str, Any]] | None = None,
    batch_size: int = 18,
) -> tuple[list[Turn], dict[str, Any]]:
    key = api_key or get_openrouter_key()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is required for post-ASR LLM polish.")
    try:
        import httpx  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install cloud extras (`pip install yt-tech-review[cloud]`) to use polish.") from exc

    chosen_model = model or os.environ.get("YTREVIEW_POLISH_MODEL", "").strip() or DEFAULT_POLISH_MODEL
    context_lines: list[str] = []
    if video_title:
        context_lines.append(f"Video title: {video_title}")
    if chapters:
        chap_str = "; ".join(str(c.get("title", "")) for c in chapters[:15] if c.get("title"))
        if chap_str:
            context_lines.append(f"Chapters: {chap_str}")
    if glossary:
        context_lines.append("Reference glossary: " + ", ".join(glossary[:200]))
    context_header = "\n".join(context_lines)

    polished: list[Turn] = []
    turns_changed = 0
    rejected_edits = 0
    total_cost = 0.0

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-OpenRouter-Title": "yt-tech-review",
    }

    with httpx.Client(timeout=120.0) as client:
        for start_idx in range(0, len(turns), batch_size):
            batch = turns[start_idx : start_idx + batch_size]
            batch_payload = {str(i): t.text for i, t in enumerate(batch)}
            user_msg = (
                f"{context_header}\n\n"
                f"Turns JSON (fix ONLY phonetic ASR errors, preserve exact wording):\n"
                f"{json.dumps(batch_payload, ensure_ascii=False)}"
            )
            resp = client.post(
                OPENROUTER_CHAT_URL,
                headers=headers,
                json={
                    "model": chosen_model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            if isinstance(usage.get("cost"), (int, float)):
                total_cost += float(usage["cost"])

            raw_text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "{}"
            try:
                edits = _extract_json_object(raw_text)
            except Exception:
                edits = {}

            for i, t in enumerate(batch):
                cand = edits.get(str(i))
                new_text = t.text
                if isinstance(cand, str) and cand.strip() and cand.strip() != t.text.strip():
                    if _is_safe_correction(t.text, cand):
                        new_text = cand.strip()
                        turns_changed += 1
                    else:
                        rejected_edits += 1
                polished.append(
                    Turn(
                        start=t.start,
                        end=t.end,
                        timestamp=t.timestamp,
                        speaker=t.speaker,
                        text=new_text,
                    )
                )

    stats = {
        "model": chosen_model,
        "turns_total": len(turns),
        "turns_changed": turns_changed,
        "rejected_edits": rejected_edits,
        "cost_usd": round(total_cost, 6) if total_cost else None,
    }
    return polished, stats


def polish_transcript_in_dir(
    out_dir: Path,
    *,
    model: str | None = None,
    custom_glossary_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    json_path = out_dir / "transcript_diarized.json"
    if not json_path.exists():
        raise FileNotFoundError(f"{json_path} not found")

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    turns = [
        Turn(
            start=float(t["start"]),
            end=float(t["end"]),
            timestamp=str(t["timestamp"]),
            speaker=str(t["speaker"]),
            text=str(t["text"]),
        )
        for t in raw.get("turns", [])
    ]

    # Load optional video metadata from passed manifest, manifest.json, or video.info.json
    meta: dict[str, Any] = dict(metadata) if metadata else {}
    manifest_path = out_dir / "manifest.json"
    if not meta and manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    info_path = out_dir / "video.info.json"
    if info_path.exists() and (not meta.get("description") or not meta.get("title")):
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            meta.setdefault("title", info.get("title"))
            meta.setdefault("channel", info.get("channel") or info.get("uploader"))
            meta.setdefault("chapters", info.get("chapters"))
            meta.setdefault("description", info.get("description"))
            meta.setdefault("url", info.get("webpage_url"))
        except Exception:
            pass

    title = meta.get("title")
    channel = meta.get("channel")
    chapters = meta.get("chapters")
    description = meta.get("description")
    video_url = meta.get("url")

    glossary = build_combined_glossary(
        title=title,
        channel=channel,
        chapters=chapters,
        description=description,
        custom_glossary_path=custom_glossary_path,
    )
    polished_turns, stats = polish_turns_with_llm(
        turns,
        model=model,
        glossary=glossary,
        video_title=title,
        chapters=chapters,
    )

    res = DiarizationResult(
        audio=str(raw["audio"]),
        device=str(raw["device"]),
        engine_used=str(raw["engine_used"]),
        fallback_reason=raw.get("fallback_reason"),
        asr_model=str(raw["asr_model"]),
        language=str(raw["language"]),
        duration_sec=float(raw["duration_sec"]),
        elapsed_sec=float(raw["elapsed_sec"]),
        turns=polished_turns,
        speakers_summary=summarize_speakers(polished_turns),
    )
    j_out, m_out = write_diarization_outputs(out_dir, res, video_title=title, video_url=video_url)
    return {
        **stats,
        "glossary_terms": len(glossary),
        "json_path": str(j_out),
        "markdown_path": str(m_out),
    }

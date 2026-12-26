import json
from pathlib import Path

from yt_tech_review import polish
from yt_tech_review.polish import _extract_json_object, _is_safe_correction, polish_transcript_in_dir


def test_is_safe_correction_allows_term_fixes_and_rejects_truncation() -> None:
    orig = "Этот переход заключается в том, что ты выстраиваешь систему. То есть первое, что ты делаешь, ты делаешь валы."
    good = "Этот переход заключается в том, что ты выстраиваешь систему. То есть первое, что ты делаешь, ты делаешь эвалы."
    bad_summary = "Сначала нужно выстроить эвалы."
    assert _is_safe_correction(orig, good) is True
    assert _is_safe_correction(orig, bad_summary) is False
    assert _is_safe_correction(orig, "") is False


def test_extract_json_object_strips_markdown_fences() -> None:
    raw = '```json\n{"0": "Исправленный текст", "2": "Opus"}\n```'
    parsed = _extract_json_object(raw)
    assert parsed == {"0": "Исправленный текст", "2": "Opus"}


def test_polish_transcript_in_dir_uses_metadata_and_info_json(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "transcript_diarized.json").write_text(
        json.dumps(
            {
                "audio": "audio.m4a",
                "device": "cloud",
                "engine_used": "openrouter+mai-transcribe-2.5",
                "asr_model": "microsoft/mai-transcribe-2.5",
                "language": "ru",
                "duration_sec": 10.0,
                "elapsed_sec": 1.0,
                "turns": [
                    {
                        "start": 0.0,
                        "end": 10.0,
                        "timestamp": "00:00:00",
                        "speaker": "SPEAKER_00",
                        "text": "Тест Patriotas и langleak.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "video.info.json").write_text(
        json.dumps(
            {
                "title": "Cascade-3 Review",
                "description": "Sources: PatriotOSS GGUF and langleak-bench",
            }
        ),
        encoding="utf-8",
    )
    captured: dict = {}

    def fake_polish(turns, **kwargs):
        captured.update(kwargs)
        return turns, {"model": "mock", "turns_total": len(turns), "turns_changed": 0, "rejected_edits": 0, "cost_usd": 0.0}

    monkeypatch.setattr(polish, "polish_turns_with_llm", fake_polish)
    stats = polish_transcript_in_dir(tmp_path)
    assert "PatriotOSS" in captured["glossary"]
    assert "langleak-bench" in captured["glossary"]
    assert stats["glossary_terms"] >= 120

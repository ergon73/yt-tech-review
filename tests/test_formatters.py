from pathlib import Path

from yt_tech_review.formatters import (
    build_initial_prompt,
    fmt_ts,
    rename_speakers_in_dir,
    split_paragraphs,
    summarize_speakers,
    words_to_turns,
    write_diarization_outputs,
)
from yt_tech_review.models import DiarizationResult


def test_fmt_ts() -> None:
    assert fmt_ts(0) == "00:00:00"
    assert fmt_ts(75.4) == "00:01:15"
    assert fmt_ts(3661) == "01:01:01"


def test_words_to_turns_hyphens_and_speaker_splits() -> None:
    words = [
        {"word": "Какая", "start": 1.0, "end": 1.3, "speaker": "SPEAKER_00"},
        {"word": "-то", "start": 1.3, "end": 1.5, "speaker": "SPEAKER_00"},
        {"word": "история", "start": 1.6, "end": 2.0, "speaker": "SPEAKER_00"},
        {"word": ".", "start": 2.0, "end": 2.05, "speaker": "SPEAKER_00"},
        {"word": "Да", "start": 2.3, "end": 2.6, "speaker": "SPEAKER_01"},
        {"word": "точно", "start": 2.7, "end": 3.0, "speaker": "SPEAKER_01"},
        {"word": "!", "start": 3.0, "end": 3.05, "speaker": "SPEAKER_01"},
    ]
    turns = words_to_turns(words)
    assert len(turns) == 2
    assert turns[0].speaker == "SPEAKER_00"
    assert turns[0].text == "Какая-то история."
    assert turns[1].speaker == "SPEAKER_01"
    assert turns[1].text == "Да точно!"


def test_split_paragraphs_breaks_long_monologue_on_sentences() -> None:
    sentence = "Это достаточно длинное тестовое предложение для проверки аккуратной разбивки монолога."
    long_text = " ".join([sentence] * 10)
    paras = split_paragraphs(long_text, max_chars=220)
    assert len(paras) >= 4
    assert all(p.endswith(".") for p in paras)


def test_build_initial_prompt() -> None:
    prompt = build_initial_prompt(
        title="Qwen 4 NVFP4 vs llama.cpp",
        channel="TechReview",
        chapters=[{"title": "DFlash 2"}, {"title": "RTX 5090"}],
    )
    assert prompt is not None
    assert "Qwen 4 NVFP4" in prompt
    assert "DFlash 2" in prompt


def test_write_and_rename_speakers(tmp_path: Path) -> None:
    turns = words_to_turns(
        [
            {"word": "Привет", "start": 0.5, "end": 1.0, "speaker": "SPEAKER_00"},
            {"word": "мир", "start": 1.1, "end": 1.5, "speaker": "SPEAKER_00"},
            {"word": "Здравствуй", "start": 2.0, "end": 2.6, "speaker": "SPEAKER_01"},
        ]
    )
    res = DiarizationResult(
        audio="audio.m4a",
        device="cloud",
        engine_used="deepgram",
        asr_model="nova-3",
        language="ru",
        duration_sec=3.0,
        elapsed_sec=0.4,
        turns=turns,
        speakers_summary=summarize_speakers(turns),
    )
    write_diarization_outputs(tmp_path, res, video_title="Test Video", video_url="https://youtu.be/test")
    rename_speakers_in_dir(tmp_path, "SPEAKER_00=Максим,SPEAKER_01=Алексей")

    md = (tmp_path / "transcript_diarized.md").read_text(encoding="utf-8")
    assert "### [00:00:00] Максим" in md or "### [00:00:01] Максим" in md
    assert "Алексей" in md
    assert "SPEAKER_00" not in md

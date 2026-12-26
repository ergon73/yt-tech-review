from yt_tech_review.diarizers.openrouter import _fold_extra_speakers, _parse_openrouter_response
from yt_tech_review.models import Turn


def test_parse_openrouter_response_applies_chunk_offset_and_speaker_ids() -> None:
    payload = {
        "duration": 12.5,
        "language": "ru",
        "segments": [
            {"id": 0, "start": 1.0, "end": 4.2, "text": "Привет мир", "speaker": 0},
            {"id": 1, "start": 5.0, "end": 9.0, "text": "Как дела?", "speaker": 1},
        ],
    }
    turns, dur, lang = _parse_openrouter_response(payload, offset_sec=1500.0)
    assert dur == 12.5
    assert lang == "ru"
    assert len(turns) == 2
    assert turns[0].speaker == "SPEAKER_00"
    assert turns[0].start == 1501.0
    assert turns[0].timestamp == "00:25:01"
    assert turns[1].speaker == "SPEAKER_01"
    assert turns[1].timestamp == "00:25:05"


def test_fold_extra_speakers_assigns_sandwiched_overlap_to_other_host() -> None:
    turns = [
        Turn(start=0.0, end=20.0, timestamp="00:00:00", speaker="SPEAKER_00", text="Вопрос ведущего"),
        Turn(start=21.0, end=95.0, timestamp="00:00:21", speaker="SPEAKER_01", text="Длинный ответ гостя"),
        Turn(start=96.0, end=99.0, timestamp="00:01:36", speaker="SPEAKER_02", text="А, я понял"),
        Turn(start=100.0, end=180.0, timestamp="00:01:40", speaker="SPEAKER_01", text="Продолжение ответа"),
    ]
    folded = _fold_extra_speakers(turns, max_speakers=2)
    speakers = {t.speaker for t in folded}
    assert speakers == {"SPEAKER_00", "SPEAKER_01"}
    # The sandwiched overlap inside SPEAKER_01's turns should fold into SPEAKER_00
    assert any(t.text == "А, я понял" and t.speaker == "SPEAKER_00" for t in folded)


def test_parse_openrouter_response_uses_word_timestamps_for_overlong_monologue_segment() -> None:
    words = []
    t = 0.0
    for i in range(60):
        word = f"слово{i}." if (i + 1) % 10 == 0 else f"слово{i}"
        words.append({"word": word, "start": t, "end": t + 2.0})
        t += 2.1
    payload = {
        "duration": t,
        "language": "ru",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": t,
                "text": " ".join(w["word"] for w in words),
                "speaker": 0,
            }
        ],
        "words": words,
    }
    turns, dur, lang = _parse_openrouter_response(payload, offset_sec=0.0)
    assert lang == "ru"
    assert dur == t
    assert len(turns) >= 2
    assert all(turn.speaker == "SPEAKER_00" for turn in turns)
    assert turns[0].timestamp == "00:00:00"
    assert turns[1].start > 0.0

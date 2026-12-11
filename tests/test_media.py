from pathlib import Path

from yt_tech_review.media import clean_vtt, select_pass1_timestamps


def test_clean_vtt_deduplicates_and_strips_tags(tmp_path: Path) -> None:
    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\n"
        "<c>Hello</c> world\n\n"
        "00:00:03.000 --> 00:00:05.000\n"
        "Hello world\n\n"
        "1\n"
        "01:12.500 --> 01:15.000\n"
        "Second line\n",
        encoding="utf-8",
    )
    out = tmp_path / "transcript.txt"
    stats = clean_vtt(vtt, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert stats["lines"] == 2
    assert lines == ["[00:00:01] Hello world", "[00:01:12] Second line"]


def test_select_pass1_timestamps_dedups_and_fills_gaps() -> None:
    # Rapid cuts at 10, 12, 15 should collapse; long gap 15..250 should get gap fillers
    pts = select_pass1_timestamps([10.0, 12.0, 15.0, 250.0], duration=300.0, max_frames=24, min_gap=10.0, max_gap=75.0)
    assert 10 in pts
    assert 12 not in pts
    assert 250 in pts
    assert any(50 < t < 200 for t in pts)
    assert len(pts) <= 24

from yt_tech_review.polish import _extract_json_object, _is_safe_correction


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

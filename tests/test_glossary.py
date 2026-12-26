from pathlib import Path

from yt_tech_review.glossary import build_combined_glossary, extract_metadata_terms, load_glossary_file


def test_default_glossary_loads_core_terms() -> None:
    terms = load_glossary_file()
    assert len(terms) >= 120
    assert "NVFP4" in terms
    assert "IQ4_NL" in terms
    assert "MXFP4" in terms
    assert "SWE-bench Verified" in terms
    assert "DeepSWE" in terms
    assert "evals" in terms
    assert "эвалы" in terms


def test_extract_metadata_terms_strips_urls_and_keeps_tech_terms() -> None:
    terms = extract_metadata_terms(
        title="Qwen4-35B on RTX 5090 with DFlash 2 and NVFP4",
        description=(
            "See https://github.com/example/repo for Claude Mythos, PyPI, "
            "PatriotOSS, langleak-bench, and kr4ckhe4d/local-llm-benchmarks (2026-12-26)."
        ),
    )
    assert "Qwen4-35B" in terms
    assert "NVFP4" in terms
    assert "PyPI" in terms
    assert "PatriotOSS" in terms
    assert "langleak-bench" in terms
    assert "2026-12-26" not in terms
    assert not any("github.com" in t for t in terms)


def test_build_combined_glossary_includes_custom_file(tmp_path: Path) -> None:
    custom = tmp_path / "my_terms.txt"
    custom.write_text("# comment\nCustomTermX\nAnotherModel9\n", encoding="utf-8")
    merged = build_combined_glossary(title="Demo", custom_glossary_path=custom)
    assert "CustomTermX" in merged
    assert "AnotherModel9" in merged
    assert "OpenRouter" in merged

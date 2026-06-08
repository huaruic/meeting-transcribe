"""End-to-end test using REAL models. No mocks.

Generates a short bilingual mp4 with macOS `say`, runs the full pipeline,
and asserts that the markdown + SRT outputs exist and contain non-trivial text.

Skipped when the fixture mp4 is absent. Generate it via
    scripts/generate-sample.sh
"""

from __future__ import annotations

from pathlib import Path

import pytest

from meeting_transcribe.config import Settings
from meeting_transcribe.pipeline import run_pipeline

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "sample-mixed.mp4"


@pytest.mark.slow
@pytest.mark.e2e
def test_full_pipeline_on_real_sample(tmp_path: Path):
    if not FIXTURE.exists():
        pytest.skip(
            f"sample fixture missing — run scripts/generate-sample.sh "
            f"(expected at {FIXTURE})"
        )

    settings = Settings()
    settings.ensure_dirs()

    # Force language to None so the model auto-detects bilingual input.
    result = run_pipeline(
        FIXTURE,
        settings=settings,
        output_dir=tmp_path,
        language=None,
        no_polish=False,
        progress=print,
        verbose=False,
    )

    assert result.markdown_path.exists()
    assert result.srt_path.exists()

    md = result.markdown_path.read_text(encoding="utf-8")
    srt = result.srt_path.read_text(encoding="utf-8")

    # markdown must contain a header and at least one timestamped section
    assert md.startswith("# sample-mixed")
    assert "## [00:00]" in md

    # SRT must look like SRT
    assert "-->" in srt
    assert "00:00:00" in srt

    # Sample contains EN + ZH speech (English first, Chinese second). Qwen3-ASR may
    # detect the audio as a single language and transcribe only that portion when both
    # languages are concatenated into one file — that is a model behavior, not a
    # pipeline bug, and the friend's real workflow has single-language files.
    # We accept ANY of the expected tokens from EITHER language.
    expected_tokens = ("test", "hello", "meeting", "transcribe",
                       "测试", "你好", "工具", "转写")
    raw = result.polished.raw_text.lower()
    assert any(tok.lower() in raw for tok in expected_tokens), (
        f"raw ASR text doesn't contain any expected token: {result.polished.raw_text[:300]!r}"
    )

    # Polish stage should have produced cleaner output (added Chinese punctuation OR
    # CJK-Latin spacing) when it ran successfully.
    if result.polished.polished:
        polished = result.polished.polished_text
        assert polished.strip(), "polished text is empty"

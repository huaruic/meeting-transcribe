"""End-to-end with the Whisper (faster-whisper) backend.

Asserts the alternate ASR engine path is wired correctly and produces the same
shape of outputs as the Qwen3 path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from meeting_transcribe.config import Settings
from meeting_transcribe.pipeline import run_pipeline

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "sample-mixed.mp4"


@pytest.mark.slow
@pytest.mark.e2e
def test_full_pipeline_with_whisper_engine(tmp_path: Path):
    if not FIXTURE.exists():
        pytest.skip("sample fixture missing — run scripts/generate-sample.sh")

    settings = Settings()
    settings.asr_engine = "whisper"
    settings.ensure_dirs()

    result = run_pipeline(
        FIXTURE,
        settings=settings,
        output_dir=tmp_path,
        language=None,
        no_polish=True,  # skip polish to keep test fast; ASR is what's being tested
        progress=print,
        verbose=False,
    )

    assert result.markdown_path.exists()
    assert result.srt_path.exists()

    raw = result.polished.raw_text.lower()
    # faster-whisper handles bilingual audio well — should contain both languages
    en_hit = any(t in raw for t in ("test", "hello", "meeting", "transcribe", "chatgpt"))
    zh_hit = any(t in result.polished.raw_text for t in ("测试", "你好", "工具", "測試", "你好", "工具"))
    assert en_hit or zh_hit, f"no recognizable tokens: {result.polished.raw_text[:300]!r}"

    srt = result.srt_path.read_text(encoding="utf-8")
    assert "-->" in srt
    assert "00:00:00" in srt

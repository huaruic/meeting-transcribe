"""Smoke test: pipeline on a tiny silent wav, with --no-polish.

Verifies the wiring (extract → asr → exporter) works end-to-end with REAL models,
but on a short silent sample so it returns fast. ASR may return empty for silence —
we assert that the pipeline either succeeds or fails loudly (no silent corruption).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from meeting_transcribe.config import Settings
from meeting_transcribe.pipeline import run_pipeline
from meeting_transcribe.providers.asr import ASRError


@pytest.mark.slow
def test_pipeline_no_polish_on_short_silent_clip(tmp_path: Path):
    # Generate a 2-second silent mp4 as the input.
    src = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=size=160x120:duration=2:rate=15:color=black",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-t", "2",
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(src),
        ],
        check=True, capture_output=True,
    )

    settings = Settings()
    settings.ensure_dirs()
    try:
        result = run_pipeline(
            src,
            settings=settings,
            output_dir=tmp_path,
            no_polish=True,
            progress=print,
        )
    except ASRError:
        # Acceptable: model declined to transcribe pure silence. The point of this test
        # is to prove ffmpeg + model-load + exception path work end-to-end.
        return
    # If ASR did return, assert outputs exist.
    assert result.markdown_path.exists()
    assert result.srt_path.exists()

from pathlib import Path

import pytest

from meeting_transcribe.providers.extract import (
    AudioExtractionError,
    extract_audio,
    ffmpeg_available,
)


def test_ffmpeg_available_on_host():
    # We require ffmpeg on the dev machine — if this fails, fix the env not the code.
    assert ffmpeg_available()


def test_extract_audio_raises_on_missing_source(tmp_path: Path):
    with pytest.raises(AudioExtractionError):
        extract_audio(tmp_path / "does-not-exist.mp4", tmp_path / "out.wav")


def test_extract_audio_real_on_generated_aiff(tmp_path: Path):
    # Generate a 1-second silent AIFF via ffmpeg as a real "video" stand-in.
    import subprocess
    in_file = tmp_path / "silent.aiff"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-t", "1",
            str(in_file),
        ],
        check=True, capture_output=True,
    )
    out = tmp_path / "out.wav"
    extract_audio(in_file, out)
    assert out.exists()
    assert out.stat().st_size > 0

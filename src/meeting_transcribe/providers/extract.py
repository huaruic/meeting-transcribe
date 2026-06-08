"""Video → 16 kHz mono WAV via ffmpeg subprocess."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class FFmpegNotFoundError(RuntimeError):
    pass


class AudioExtractionError(RuntimeError):
    pass


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def extract_audio(source: Path, dest_wav: Path) -> Path:
    """Extract mono 16 kHz PCM WAV from any video/audio file ffmpeg can read.

    Returns the dest path on success. Raises AudioExtractionError on failure.
    """
    if not ffmpeg_available():
        raise FFmpegNotFoundError(
            "ffmpeg not found on PATH. Install via `brew install ffmpeg`."
        )
    if not source.exists():
        raise AudioExtractionError(f"source not found: {source}")

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    # -y: overwrite. -vn: no video. -ac 1: mono. -ar 16000: 16 kHz. -acodec pcm_s16le.
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(dest_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # last 500 chars of stderr usually contain the cause
        stderr_tail = proc.stderr[-500:] if proc.stderr else ""
        raise AudioExtractionError(
            f"ffmpeg failed (rc={proc.returncode}): ...{stderr_tail}"
        )
    if not dest_wav.exists() or dest_wav.stat().st_size == 0:
        raise AudioExtractionError(f"ffmpeg produced no output at {dest_wav}")
    return dest_wav

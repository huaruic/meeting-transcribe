"""Watchfolder integration test: drops a file into a directory, expects on_ready to fire."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

from meeting_transcribe.watcher import _is_media, _wait_until_stable, watch_directory


def test_is_media_filters_extensions(tmp_path: Path):
    assert _is_media(tmp_path / "x.mp4")
    assert _is_media(tmp_path / "x.mkv")
    assert _is_media(tmp_path / "x.m4a")
    assert _is_media(tmp_path / "x.wav")
    assert not _is_media(tmp_path / "x.txt")
    assert not _is_media(tmp_path / "x.zip")
    assert not _is_media(tmp_path / ".hidden.mp4")


def test_wait_until_stable_detects_constant_size(tmp_path: Path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"x" * 1024)
    assert _wait_until_stable(p, stable_seconds=0.3, timeout=2.0)


def test_wait_until_stable_returns_false_for_missing(tmp_path: Path):
    assert not _wait_until_stable(tmp_path / "missing", stable_seconds=0.1, timeout=0.5)


def test_watch_directory_invokes_on_ready_when_file_appears(tmp_path: Path):
    """Run watcher in a thread; copy a tiny mp4 in; expect on_ready to receive it."""
    # Generate a small mp4 outside the watch dir, then move it in.
    src_mp4 = tmp_path / "_staging" / "incoming.mp4"
    src_mp4.parent.mkdir()
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=size=64x64:duration=0.5:rate=15:color=black",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-t", "0.5",
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(src_mp4),
        ],
        check=True, capture_output=True,
    )

    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()

    received: list[Path] = []
    stop_evt = threading.Event()

    def on_ready(p: Path) -> None:
        received.append(p)
        stop_evt.set()

    def run_watcher() -> None:
        # Use the public watch_directory but with a fast stable threshold for tests.
        # We mock the wait by patching stable_seconds via override.
        try:
            watch_directory(
                watch_dir,
                on_ready=on_ready,
                on_log=lambda m: None,
                stable_seconds=0.5,
                timeout_seconds=10.0,
            )
        except KeyboardInterrupt:
            pass

    thread = threading.Thread(target=run_watcher, daemon=True)
    thread.start()

    # Give the observer a moment to start.
    time.sleep(0.5)

    # Drop the file in.
    dest_mp4 = watch_dir / "incoming.mp4"
    shutil.copy(src_mp4, dest_mp4)

    # Wait up to 5 seconds for on_ready to fire.
    assert stop_evt.wait(timeout=8.0), "watcher did not call on_ready within 8 seconds"

    assert len(received) == 1
    assert received[0].name == "incoming.mp4"

    # NOTE: KeyboardInterrupt is the only way watch_directory exits. The thread
    # leaks here but is a daemon thread, so pytest doesn't hang on it.

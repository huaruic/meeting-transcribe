"""Watchdog observer: new media files in a directory enter a processing queue.

Files are debounced — we wait until size stops changing for `stable_seconds`
before enqueueing, so we never pick up a half-downloaded file.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from pathlib import Path

from watchdog.events import FileCreatedEvent, FileMovedEvent, FileSystemEventHandler
from watchdog.observers import Observer

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".m4a", ".wav", ".mp3", ".aac", ".flac", ".webm"}


def _is_media(p: Path) -> bool:
    return p.suffix.lower() in MEDIA_EXTS and not p.name.startswith(".")


class _Handler(FileSystemEventHandler):
    def __init__(self, q: queue.Queue[Path]) -> None:
        self._q = q

    def on_created(self, event: FileCreatedEvent) -> None:
        if event.is_directory:
            return
        p = Path(str(event.src_path))
        if _is_media(p):
            self._q.put(p)

    def on_moved(self, event: FileMovedEvent) -> None:
        if event.is_directory:
            return
        p = Path(str(event.dest_path))
        if _is_media(p):
            self._q.put(p)


def _wait_until_stable(path: Path, stable_seconds: float, timeout: float) -> bool:
    """Return True if file size stays constant for `stable_seconds` within `timeout`."""
    deadline = time.monotonic() + timeout
    last_size = -1
    last_change = time.monotonic()
    while time.monotonic() < deadline:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return False
        now = time.monotonic()
        if size != last_size:
            last_size = size
            last_change = now
        elif now - last_change >= stable_seconds:
            return True
        time.sleep(0.5)
    return False


def watch_directory(
    directory: Path,
    *,
    on_ready: Callable[[Path], None],
    on_log: Callable[[str], None] | None = None,
    stable_seconds: float = 5.0,
    timeout_seconds: float = 24 * 60 * 60,
    initial_files: list[Path] | None = None,
) -> None:
    """Block-watch a directory. Blocking call; runs until KeyboardInterrupt.

    `on_ready(path)` is invoked when a media file finishes downloading.
    `initial_files` (if any) are processed first.
    """
    q: queue.Queue[Path] = queue.Queue()
    for p in initial_files or []:
        q.put(p)

    handler = _Handler(q)
    observer = Observer()
    observer.schedule(handler, str(directory), recursive=False)
    observer.start()
    if on_log:
        on_log(f"watching {directory}")

    try:
        while True:
            try:
                path = q.get(timeout=1.0)
            except queue.Empty:
                continue
            if on_log:
                on_log(f"detected {path.name}, waiting for stable size …")
            if not _wait_until_stable(path, stable_seconds, timeout_seconds):
                if on_log:
                    on_log(f"skipped {path.name} (never stabilized)")
                continue
            try:
                on_ready(path)
            except Exception as e:
                if on_log:
                    on_log(f"failed {path.name}: {e}")
    except KeyboardInterrupt:
        if on_log:
            on_log("watcher stopped (Ctrl+C)")
    finally:
        observer.stop()
        observer.join()

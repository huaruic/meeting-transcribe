"""Atomic JSON-backed job persistence."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from .models import Job, Stage


class JobStore:
    """Persists Job records to a single JSON file. Atomic writes via temp+rename."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._jobs: dict[str, Job] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # corrupted file — start fresh, don't lose user state silently
            backup = self.path.with_suffix(".json.corrupt")
            try:
                self.path.rename(backup)
            except OSError:
                pass
            return
        for job_dict in raw.get("jobs", []):
            try:
                job = Job.from_dict(job_dict)
                self._jobs[job.job_id] = job
            except (KeyError, ValueError):
                continue

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"jobs": [j.to_dict() for j in self._jobs.values()]}
        # atomic write: tmp file + rename
        fd, tmp_path = tempfile.mkstemp(
            prefix=".jobs-", suffix=".json.tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def upsert(self, job: Job) -> None:
        job.updated_at = datetime.now()
        self._jobs[job.job_id] = job
        self._flush()

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        return list(self._jobs.values())

    def pending_and_in_progress(self) -> list[Job]:
        active = {Stage.PENDING, Stage.EXTRACTING, Stage.TRANSCRIBING, Stage.POLISHING, Stage.EXPORTING}
        return [j for j in self._jobs.values() if j.stage in active]

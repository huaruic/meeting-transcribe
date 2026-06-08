"""Domain dataclasses. Pure data, no I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path


class Stage(StrEnum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    TRANSCRIBING = "transcribing"
    POLISHING = "polishing"
    EXPORTING = "exporting"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Transcript:
    """Raw output of the ASR stage."""

    text: str
    segments: list[Segment]
    language: str | None = None
    audio_duration: float | None = None

    @property
    def chunk_count(self) -> int:
        return len(self.segments)


@dataclass(frozen=True)
class PolishedTranscript:
    """Output of the polish stage. Text is polished; segments keep original timing."""

    raw_text: str
    polished_text: str
    segments: list[Segment]
    language: str | None
    audio_duration: float | None
    polished: bool  # False if --no-polish or LLM failure → rule cleaner only


@dataclass
class Job:
    job_id: str
    source_path: Path
    stage: Stage = Stage.PENDING
    output_dir: Path | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "source_path": str(self.source_path),
            "stage": self.stage.value,
            "output_dir": str(self.output_dir) if self.output_dir else None,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Job:
        return cls(
            job_id=d["job_id"],
            source_path=Path(d["source_path"]),
            stage=Stage(d["stage"]),
            output_dir=Path(d["output_dir"]) if d.get("output_dir") else None,
            error=d.get("error"),
            created_at=datetime.fromisoformat(d["created_at"]),
            updated_at=datetime.fromisoformat(d["updated_at"]),
        )

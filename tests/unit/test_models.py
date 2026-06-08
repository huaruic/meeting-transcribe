from datetime import datetime
from pathlib import Path

from meeting_transcribe.models import Job, Segment, Stage


def test_segment_duration():
    s = Segment(start=1.0, end=4.25, text="hello")
    assert abs(s.duration - 3.25) < 1e-9


def test_job_roundtrip_via_dict():
    j = Job(
        job_id="abc",
        source_path=Path("/tmp/x.mp4"),
        stage=Stage.TRANSCRIBING,
        output_dir=Path("/tmp"),
        error=None,
        created_at=datetime(2026, 6, 8, 12, 0, 0),
        updated_at=datetime(2026, 6, 8, 12, 0, 5),
    )
    j2 = Job.from_dict(j.to_dict())
    assert j2.job_id == "abc"
    assert j2.source_path == Path("/tmp/x.mp4")
    assert j2.stage is Stage.TRANSCRIBING
    assert j2.output_dir == Path("/tmp")
    assert j2.created_at == j.created_at


def test_stage_enum_values():
    assert Stage.PENDING.value == "pending"
    assert Stage.DONE.value == "done"
    assert Stage.FAILED.value == "failed"

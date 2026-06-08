from pathlib import Path

from meeting_transcribe.jobstore import JobStore
from meeting_transcribe.models import Job, Stage


def test_jobstore_upsert_persists_and_reloads(tmp_path: Path):
    store_path = tmp_path / "jobs.json"
    store = JobStore(store_path)
    j = Job(job_id="abc", source_path=Path("/tmp/x.mp4"))
    store.upsert(j)
    assert store_path.exists()

    store2 = JobStore(store_path)
    loaded = store2.get("abc")
    assert loaded is not None
    assert loaded.source_path == Path("/tmp/x.mp4")
    assert loaded.stage is Stage.PENDING


def test_jobstore_status_filter(tmp_path: Path):
    store = JobStore(tmp_path / "jobs.json")
    store.upsert(Job(job_id="a", source_path=Path("/tmp/a.mp4"), stage=Stage.PENDING))
    store.upsert(Job(job_id="b", source_path=Path("/tmp/b.mp4"), stage=Stage.DONE))
    store.upsert(Job(job_id="c", source_path=Path("/tmp/c.mp4"), stage=Stage.TRANSCRIBING))
    in_progress = store.pending_and_in_progress()
    ids = sorted(j.job_id for j in in_progress)
    assert ids == ["a", "c"]


def test_jobstore_corrupt_file_does_not_raise(tmp_path: Path):
    p = tmp_path / "jobs.json"
    p.write_text("{this is not json", encoding="utf-8")
    store = JobStore(p)  # should not raise
    assert store.all() == []
    # original is moved aside
    assert (tmp_path / "jobs.json.corrupt").exists()

from pathlib import Path

from meeting_transcribe.models import PolishedTranscript, Segment
from meeting_transcribe.providers.export import (
    _fmt_md_ts,
    _fmt_srt_ts,
    write_markdown,
    write_srt,
)


def test_srt_timestamp_format():
    assert _fmt_srt_ts(0.0) == "00:00:00,000"
    assert _fmt_srt_ts(1.5) == "00:00:01,500"
    assert _fmt_srt_ts(61.25) == "00:01:01,250"
    assert _fmt_srt_ts(3661.001) == "01:01:01,001"


def test_md_timestamp_format():
    assert _fmt_md_ts(0.0) == "00:00"
    assert _fmt_md_ts(75.4) == "01:15"
    assert _fmt_md_ts(3725) == "01:02:05"


def test_write_srt_renders_cues(tmp_path: Path):
    segs = [
        Segment(start=0.0, end=2.5, text="Hello world."),
        Segment(start=2.5, end=5.0, text="第二句话。"),
    ]
    dest = tmp_path / "out.srt"
    write_srt(segs, dest)
    content = dest.read_text(encoding="utf-8")
    assert "1\n00:00:00,000 --> 00:00:02,500\nHello world." in content
    assert "2\n00:00:02,500 --> 00:00:05,000\n第二句话。" in content


def test_write_markdown_with_polish_text(tmp_path: Path):
    polished = PolishedTranscript(
        raw_text="hello 你 好",
        polished_text="Hello. 你好。",
        segments=[Segment(0.0, 3.0, "Hello. 你好.")],
        language="zh",
        audio_duration=3.0,
        polished=True,
    )
    dest = tmp_path / "out.md"
    write_markdown(
        polished, dest,
        title="sample",
        source_path=Path("/x/sample.mp4"),
        asr_engine="Qwen3-ASR",
        polish_engine="Qwen3-4B",
    )
    text = dest.read_text(encoding="utf-8")
    assert text.startswith("# sample")
    assert "Source: `sample.mp4`" in text
    assert "Qwen3-ASR → Qwen3-4B" in text
    assert "## [00:00]" in text


def test_write_markdown_without_polish_uses_raw(tmp_path: Path):
    polished = PolishedTranscript(
        raw_text="raw text",
        polished_text="raw text",
        segments=[Segment(0.0, 1.0, "raw text")],
        language=None,
        audio_duration=1.0,
        polished=False,
    )
    dest = tmp_path / "out.md"
    write_markdown(
        polished, dest,
        title="raw",
        source_path=Path("/x/raw.mp4"),
        asr_engine="Qwen3-ASR",
        polish_engine="rule cleaner",
    )
    assert "rule cleaner" in dest.read_text(encoding="utf-8")

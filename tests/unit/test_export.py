from pathlib import Path

from meeting_transcribe.models import PolishedTranscript, Segment
from meeting_transcribe.providers.export import (
    _fmt_md_ts,
    _fmt_srt_ts,
    split_into_sentences,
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


def test_split_into_sentences_chinese():
    out = split_into_sentences("今天天气很好。我们去公园散步。回来吃了顿火锅。")
    assert out == ["今天天气很好。", "我们去公园散步。", "回来吃了顿火锅。"]


def test_split_into_sentences_mixed_punctuation():
    out = split_into_sentences("Hello! 你好。How are you? 还好吗？")
    assert len(out) == 4


def test_split_into_sentences_treats_newlines_as_boundaries():
    out = split_into_sentences("第一行\n第二行\n第三行")
    assert out == ["第一行", "第二行", "第三行"]


def test_write_srt_renders_cues_from_raw_segments(tmp_path: Path):
    segs = [
        Segment(start=0.0, end=2.5, text="Hello world."),
        Segment(start=2.5, end=5.0, text="第二句话。"),
    ]
    dest = tmp_path / "out.srt"
    write_srt(segs, dest)
    content = dest.read_text(encoding="utf-8")
    assert "1\n00:00:00,000 --> 00:00:02,500\nHello world." in content
    assert "2\n00:00:02,500 --> 00:00:05,000\n第二句话。" in content


def test_write_srt_uses_polished_when_sentence_count_matches(tmp_path: Path):
    segs = [
        Segment(start=0.0, end=3.0, text="原始句一。"),
        Segment(start=3.0, end=6.0, text="原始句二。"),
    ]
    polished = "润色版本一。润色版本二。"
    dest = tmp_path / "out.srt"
    write_srt(segs, dest, polished_text=polished)
    content = dest.read_text(encoding="utf-8")
    assert "润色版本一。" in content
    assert "润色版本二。" in content
    assert "原始句一" not in content


def test_write_srt_falls_back_to_raw_when_polish_mismatches(tmp_path: Path):
    segs = [
        Segment(start=0.0, end=3.0, text="原始句一。"),
        Segment(start=3.0, end=6.0, text="原始句二。"),
    ]
    polished = "润色后只有一句话啦。"  # one sentence, two segments → mismatch
    dest = tmp_path / "out.srt"
    write_srt(segs, dest, polished_text=polished)
    content = dest.read_text(encoding="utf-8")
    # Falls back to raw text in SRT — timing must remain correct.
    assert "原始句一。" in content
    assert "原始句二。" in content


def test_write_markdown_no_timestamps_with_sentence_paragraphs(tmp_path: Path):
    polished = PolishedTranscript(
        raw_text="hello 你 好",
        polished_text="Hello。 你好。 今天天气真不错。",
        segments=[Segment(0.0, 9.0, "Hello。 你好。 今天天气真不错。")],
        language="zh",
        audio_duration=9.0,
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
    # New format: NO ## [mm:ss] sections in body.
    assert "## [" not in text
    # Each sentence becomes its own paragraph, separated by blank lines.
    assert "Hello。\n\n你好。\n\n今天天气真不错。" in text


def test_write_markdown_without_polish_uses_raw_segments(tmp_path: Path):
    polished = PolishedTranscript(
        raw_text="raw text",
        polished_text="",
        segments=[Segment(0.0, 1.0, "原稿一句。"), Segment(1.0, 2.0, "原稿两句。")],
        language=None,
        audio_duration=2.0,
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
    text = dest.read_text(encoding="utf-8")
    assert "rule cleaner" in text
    # Even without polish, body uses sentence paragraphs.
    assert "原稿一句。\n\n原稿两句。" in text
    assert "## [" not in text

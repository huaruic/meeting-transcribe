"""split_long_segments: punctuation-aware splitter for long ASR segments."""

from __future__ import annotations

import pytest

from meeting_transcribe.models import Segment
from meeting_transcribe.providers.asr import split_long_segments


def test_short_segment_unchanged():
    s = Segment(start=0.0, end=2.0, text="你好。")
    out = split_long_segments([s], max_chars=40)
    assert out == [s]


def test_long_chinese_split_at_sentence_boundary():
    s = Segment(
        start=0.0,
        end=10.0,
        text="今天天气很好。我们去公园散步。回来吃了顿火锅。然后早早睡了。",
    )
    out = split_long_segments([s], max_chars=10)
    # Each Chinese sentence should produce its own cue.
    assert len(out) >= 3
    # Pieces concatenated should preserve all content.
    joined = "".join(p.text for p in out)
    for tok in ("天气", "公园", "火锅"):
        assert tok in joined


def test_split_preserves_total_duration():
    s = Segment(start=0.0, end=12.0, text="第一句话。第二句话。第三句话。")
    out = split_long_segments([s], max_chars=5)
    assert len(out) == 3
    assert abs(out[0].start - 0.0) < 1e-6
    assert abs(out[-1].end - 12.0) < 1e-6
    # No gaps between cues.
    for a, b in zip(out, out[1:], strict=False):
        assert abs(a.end - b.start) < 1e-6


def test_proportional_timing_by_char_count():
    s = Segment(start=0.0, end=10.0, text="短句。一个比较长的句子内容。")
    out = split_long_segments([s], max_chars=5)
    assert len(out) == 2
    short_dur = out[0].end - out[0].start
    long_dur = out[1].end - out[1].start
    # The longer text piece should get more duration.
    assert long_dur > short_dur


def test_no_punctuation_keeps_as_single_segment():
    s = Segment(start=0.0, end=8.0, text="这是一段没有任何标点的文本无法切分")
    out = split_long_segments([s], max_chars=5)
    # If there are no delimiters at all, keep the original rather than cut blindly.
    assert len(out) == 1
    assert out[0] == s


def test_falls_back_to_clause_when_sentence_still_long():
    s = Segment(
        start=0.0,
        end=10.0,
        text="他说了一段非常长的话，里面提到了很多事情，最后总结了一下要点。",
    )
    out = split_long_segments([s], max_chars=12)
    # Should split at commas since the single sentence (single 。) is still long.
    assert len(out) >= 2


def test_english_segment_handled_too():
    s = Segment(
        start=0.0,
        end=10.0,
        text="Hello there. How are you doing today? Pretty good thanks.",
    )
    out = split_long_segments([s], max_chars=20)
    assert len(out) >= 2


def test_empty_segments_list():
    assert split_long_segments([]) == []

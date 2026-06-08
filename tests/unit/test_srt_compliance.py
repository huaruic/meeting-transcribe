"""SRT byte-level compliance.

Pins down the wire format of the SRT files we write so a future refactor
can't silently break compatibility with video editors / players.

References:
- SubRip format: https://en.wikipedia.org/wiki/SubRip
- Tested compatible: DaVinci Resolve, Final Cut Pro, Premiere Pro 2020+,
  CapCut, 剪映, VLC, YouTube / B站 upload, ffmpeg subtitles filter.
"""

from __future__ import annotations

import re
from pathlib import Path

from meeting_transcribe.models import Segment
from meeting_transcribe.providers.export import write_srt


def _sample_srt(tmp_path: Path) -> bytes:
    segs = [
        Segment(start=0.0, end=2.5, text="第一句话。"),
        Segment(start=2.5, end=5.0, text="Second sentence."),
        Segment(start=5.0, end=8.123, text="第三句话 with English term."),
    ]
    dest = tmp_path / "compliance.srt"
    write_srt(segs, dest)
    return dest.read_bytes()


def test_srt_is_utf8_no_bom(tmp_path: Path):
    data = _sample_srt(tmp_path)
    # UTF-8 BOM is EF BB BF. We should NOT have it (most modern tools prefer no BOM).
    assert not data.startswith(b"\xef\xbb\xbf"), "SRT should be UTF-8 WITHOUT BOM"
    # File must decode as UTF-8.
    data.decode("utf-8")  # raises if invalid


def test_srt_uses_lf_not_crlf(tmp_path: Path):
    data = _sample_srt(tmp_path)
    assert b"\r\n" not in data, "SRT should use LF line endings, not CRLF"
    assert b"\n" in data


def test_srt_time_format_uses_comma_decimal(tmp_path: Path):
    data = _sample_srt(tmp_path).decode("utf-8")
    # Every timestamp must match HH:MM:SS,mmm (comma, not period).
    pattern = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")
    matches = pattern.findall(data)
    assert len(matches) >= 6  # 3 cues × (start + end)
    # No period-based timestamps allowed.
    assert not re.search(r"\d{2}:\d{2}:\d{2}\.\d{3}", data), \
        "SRT timestamps must use comma as decimal separator"


def test_srt_arrow_is_ascii(tmp_path: Path):
    data = _sample_srt(tmp_path).decode("utf-8")
    assert " --> " in data, "SRT must use the ASCII arrow ' --> '"
    # Should NOT contain unicode arrows (→ or ⟶).
    assert "→" not in data
    assert "⟶" not in data


def test_srt_cue_indices_start_at_one_and_increment(tmp_path: Path):
    data = _sample_srt(tmp_path).decode("utf-8")
    blocks = [b.strip() for b in re.split(r"\n\n+", data) if b.strip()]
    assert len(blocks) == 3
    for i, block in enumerate(blocks, 1):
        first_line = block.split("\n", 1)[0]
        assert first_line == str(i), \
            f"cue {i} should start with index {i}, got {first_line!r}"


def test_srt_cue_structure_is_index_time_text_blank(tmp_path: Path):
    data = _sample_srt(tmp_path).decode("utf-8")
    # Every cue: line 1 = digits, line 2 = time --> time, lines 3+ = text.
    blocks = [b for b in re.split(r"\n\n+", data) if b.strip()]
    for block in blocks:
        lines = block.split("\n")
        assert lines[0].isdigit(), f"first line not index: {lines[0]!r}"
        assert " --> " in lines[1], f"second line not time range: {lines[1]!r}"
        assert all(lines[2:]), f"text lines must be non-empty: {lines[2:]!r}"


def test_srt_blank_line_between_cues(tmp_path: Path):
    data = _sample_srt(tmp_path)
    # Each cue is terminated by a blank line (two consecutive newlines).
    cue_terminators = data.count(b"\n\n")
    assert cue_terminators >= 3, \
        "each cue must be terminated by a blank line"


def test_srt_chinese_text_preserved_verbatim(tmp_path: Path):
    data = _sample_srt(tmp_path).decode("utf-8")
    assert "第一句话。" in data
    assert "第三句话 with English term." in data


def test_srt_polished_path_remains_compliant(tmp_path: Path):
    """When polished_text drives the cues, byte format must stay identical."""
    segs = [
        Segment(start=0.0, end=3.0, text="原始一。"),
        Segment(start=3.0, end=6.0, text="原始二。"),
    ]
    polished = "润色后一。润色后二。"
    dest = tmp_path / "polished.srt"
    write_srt(segs, dest, polished_text=polished)
    data = dest.read_bytes()

    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in data
    decoded = data.decode("utf-8")
    assert "润色后一。" in decoded
    assert "润色后二。" in decoded
    assert " --> " in decoded

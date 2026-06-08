"""Write markdown + SRT outputs from a PolishedTranscript.

Markdown:
  - Plain prose; one sentence per paragraph (blank-line separated).
  - No `## [mm:ss]` timestamps in the body — read it like an article.

SRT:
  - Uses the polished text per cue when the polished-sentence count matches the
    ASR-segment count (the common case after split_long_segments).
  - Falls back to raw ASR text when counts mismatch, preserving timing accuracy.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from ..models import PolishedTranscript, Segment

# Split on sentence-ending punctuation (CJK + ASCII) AND on hard line breaks
# the LLM may emit when polishing. Keeps natural prose flow.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？；\.\!\?])\s*|\n+")


def _fmt_srt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")


def _fmt_md_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def split_into_sentences(text: str) -> list[str]:
    """Split a polished body into one-sentence chunks for markdown / SRT mapping."""
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def write_srt(
    segments: list[Segment],
    dest: Path,
    *,
    polished_text: str | None = None,
) -> Path:
    """Write SRT. If `polished_text` is provided and its sentence count matches
    the segment count, use polished sentences as cue text; otherwise use raw
    segment text (safe fallback that keeps timing correct)."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if polished_text:
        sentences = split_into_sentences(polished_text)
        if len(sentences) == len(segments):
            texts = sentences
        else:
            texts = [s.text for s in segments]
    else:
        texts = [s.text for s in segments]

    lines: list[str] = []
    for i, (seg, text) in enumerate(zip(segments, texts, strict=False), 1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_ts(seg.start)} --> {_fmt_srt_ts(seg.end)}")
        lines.append(text)
        lines.append("")
    # Trailing newline so the last cue is terminated by a full blank line (\n\n),
    # which several strict players (DaVinci, some older Subtitle Edit versions) require.
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_markdown(
    polished: PolishedTranscript,
    dest: Path,
    *,
    title: str,
    source_path: Path,
    asr_engine: str,
    polish_engine: str,
) -> Path:
    """Plain-prose markdown: header + one-sentence-per-paragraph body. No timestamps."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    duration = polished.audio_duration or (
        polished.segments[-1].end if polished.segments else 0.0
    )
    duration_str = _fmt_md_ts(duration) if duration else "?"
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    header = [
        f"# {title}",
        "",
        f"> Source: `{source_path.name}` · {duration_str} · {asr_engine} → {polish_engine}",
        f"> Transcribed: {timestamp}",
        "",
    ]

    # Choose the best available text: polished if the LLM ran, else concatenated raw segments.
    if polished.polished and polished.polished_text.strip():
        body_text = polished.polished_text.strip()
    elif polished.segments:
        body_text = " ".join(s.text for s in polished.segments)
    else:
        body_text = ""

    sentences = split_into_sentences(body_text)

    body: list[str] = []
    for sentence in sentences:
        body.append(sentence)
        body.append("")  # blank line → markdown paragraph break

    dest.write_text("\n".join(header + body), encoding="utf-8")
    return dest

"""Write markdown + SRT outputs from a PolishedTranscript."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ..models import PolishedTranscript, Segment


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


def write_srt(segments: list[Segment], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_ts(seg.start)} --> {_fmt_srt_ts(seg.end)}")
        lines.append(seg.text)
        lines.append("")
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def _section_segments(segments: list[Segment], target_gap: float = 8.0) -> list[list[Segment]]:
    """Group segments into markdown sections at silences ≥ target_gap seconds."""
    if not segments:
        return []
    sections: list[list[Segment]] = [[segments[0]]]
    for prev, cur in zip(segments, segments[1:], strict=False):
        gap = cur.start - prev.end
        if gap >= target_gap:
            sections.append([cur])
        else:
            sections[-1].append(cur)
    return sections


def write_markdown(
    polished: PolishedTranscript,
    dest: Path,
    *,
    title: str,
    source_path: Path,
    asr_engine: str,
    polish_engine: str,
) -> Path:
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

    body: list[str] = []
    if polished.polished and polished.polished_text.strip():
        # Section the polished text using segment timing as anchors.
        # Strategy: split polished text into roughly the same number of paragraphs as raw sections,
        # but preserve the LLM's paragraph breaks if present.
        sections = _section_segments(polished.segments)
        polished_paragraphs = [p.strip() for p in polished.polished_text.split("\n\n") if p.strip()]
        if len(polished_paragraphs) == len(sections):
            # Perfect alignment — pair each polished paragraph with the section's start time.
            for section, paragraph in zip(sections, polished_paragraphs, strict=False):
                start = section[0].start if section else 0.0
                body.append(f"## [{_fmt_md_ts(start)}]")
                body.append("")
                body.append(paragraph)
                body.append("")
        else:
            # Misaligned — emit one timestamped block per VAD section using raw segment text,
            # plus a single "## Polished" block with the full polished text.
            for section in sections:
                start = section[0].start
                joined = " ".join(s.text for s in section)
                body.append(f"## [{_fmt_md_ts(start)}]")
                body.append("")
                body.append(joined)
                body.append("")
            body.append("---")
            body.append("")
            body.append("## Polished")
            body.append("")
            body.append(polished.polished_text.strip())
            body.append("")
    else:
        # No LLM polish — emit raw sections only.
        sections = _section_segments(polished.segments)
        for section in sections:
            start = section[0].start
            joined = " ".join(s.text for s in section)
            body.append(f"## [{_fmt_md_ts(start)}]")
            body.append("")
            body.append(joined)
            body.append("")

    dest.write_text("\n".join(header + body), encoding="utf-8")
    return dest

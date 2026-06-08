"""ASR providers. Real models only — no mocks.

Two backends:
- Qwen3-ASR-0.6B via mlx-audio (MLX, Apple Silicon optimized, primary)
- Whisper via faster-whisper (CTranslate2, cross-platform, fallback)

Hotwords are passed through:
- mlx-audio: `context` kwarg
- faster-whisper: `initial_prompt`
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Segment, Transcript

LANG_CN_PATTERN = re.compile(r"[一-鿿]")
LANG_EN_PATTERN = re.compile(r"\b(ENG|EN|english)\b", re.IGNORECASE)


class ASRError(RuntimeError):
    pass


def filename_language_hint(name: str) -> str | None:
    """Return 'en', 'zh', or None based on filename heuristic."""
    if LANG_EN_PATTERN.search(name):
        return "en"
    if LANG_CN_PATTERN.search(name):
        return "zh"
    return None


_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；\.\!\?])\s*")
_CLAUSE_SPLIT = re.compile(r"(?<=[，、,])\s*")


def split_long_segments(
    segments: list[Segment],
    *,
    max_chars: int = 40,
) -> list[Segment]:
    """Break SRT-unfriendly long segments into shorter cues by punctuation.

    Qwen3-ASR (and any ASR with a large chunk_duration) often returns one big
    segment spanning the whole chunk. That's fine for the markdown body but
    unusable as SRT — you'd see one cue covering 4 minutes.

    Strategy per oversized segment:
      1. Split at sentence delimiters (。！？．!?；).
      2. If a piece is still > max_chars, split that piece at clause delimiters
         (，、,).
      3. Distribute the original duration proportionally to character count.

    Whisper segments are usually already short; the function is a no-op for them.
    """
    out: list[Segment] = []
    for seg in segments:
        if len(seg.text) <= max_chars:
            out.append(seg)
            continue
        pieces = _split_text(seg.text, max_chars)
        if len(pieces) <= 1:
            out.append(seg)
            continue
        duration = max(0.0, seg.end - seg.start)
        total_chars = sum(len(p) for p in pieces) or 1
        accum = seg.start
        for i, piece in enumerate(pieces):
            ratio = len(piece) / total_chars
            piece_dur = duration * ratio
            start = accum
            # Last piece absorbs rounding so we end exactly on seg.end.
            end = seg.end if i == len(pieces) - 1 else accum + piece_dur
            out.append(Segment(start=start, end=end, text=piece))
            accum = end
    return out


def _split_text(text: str, max_chars: int) -> list[str]:
    pieces = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p.strip()]
    # Sentence-level split may leave long ones — try clause split on those.
    refined: list[str] = []
    for p in pieces:
        if len(p) <= max_chars:
            refined.append(p)
            continue
        sub = [s.strip() for s in _CLAUSE_SPLIT.split(p) if s.strip()]
        if sub:
            refined.extend(sub)
        else:
            refined.append(p)
    return refined


def _segments_from_result(result: object) -> list[Segment]:
    """Extract Segments from whatever mlx-audio returned (Whisper or Qwen3-ASR shape)."""
    # Parakeet/Qwen3-ASR style: result.sentences = list of objects with .start/.end/.text
    sentences = getattr(result, "sentences", None)
    if sentences:
        out: list[Segment] = []
        for s in sentences:
            text = getattr(s, "text", "").strip()
            if not text:
                continue
            out.append(
                Segment(
                    start=float(getattr(s, "start", 0.0)),
                    end=float(getattr(s, "end", 0.0)),
                    text=text,
                )
            )
        return out

    # Whisper style: result.segments = list of dicts
    segs = getattr(result, "segments", None)
    if segs:
        out2: list[Segment] = []
        for s in segs:
            text = (s.get("text") if isinstance(s, dict) else getattr(s, "text", "")) or ""
            text = text.strip()
            if not text:
                continue
            start = float(s["start"] if isinstance(s, dict) else getattr(s, "start", 0.0))
            end = float(s["end"] if isinstance(s, dict) else getattr(s, "end", 0.0))
            out2.append(Segment(start=start, end=end, text=text))
        return out2

    # Last resort: one big segment from .text
    text = getattr(result, "text", "")
    if isinstance(text, str) and text.strip():
        return [Segment(start=0.0, end=0.0, text=text.strip())]
    return []


def transcribe(
    audio_path: Path,
    model_repo: str,
    *,
    engine: str = "qwen3",
    language: str | None,
    hotwords: list[str],
    chunk_duration: float = 240.0,
    verbose: bool = False,
) -> Transcript:
    """Run ASR on a 16 kHz mono wav and return a Transcript.

    `engine` selects backend:
    - "qwen3" → mlx-audio Qwen3-ASR-0.6B (or any mlx-audio-supported model)
    - "whisper" → faster-whisper (CTranslate2)
    """
    if not audio_path.exists():
        raise ASRError(f"audio file not found: {audio_path}")

    if engine == "whisper":
        return _transcribe_faster_whisper(
            audio_path,
            model_repo,
            language=language,
            hotwords=hotwords,
            verbose=verbose,
        )
    return _transcribe_mlx(
        audio_path,
        model_repo,
        language=language,
        hotwords=hotwords,
        chunk_duration=chunk_duration,
        verbose=verbose,
    )


def _transcribe_mlx(
    audio_path: Path,
    model_repo: str,
    *,
    language: str | None,
    hotwords: list[str],
    chunk_duration: float,
    verbose: bool,
) -> Transcript:
    try:
        from mlx_audio.stt.generate import generate_transcription
        from mlx_audio.stt.utils import load_model
    except ImportError as e:
        raise ASRError(f"mlx-audio not installed or import failed: {e}") from e

    try:
        model = load_model(model_repo)
    except Exception as e:
        raise ASRError(f"failed to load ASR model {model_repo!r}: {e}") from e

    context = ""
    if hotwords:
        # mlx-audio's `context` param is "Context string with hotwords or metadata".
        # Format: comma-separated, prefix in both languages so Qwen3-ASR steers.
        context = "Key terms to preserve verbatim: " + ", ".join(hotwords)

    kwargs: dict = {"verbose": verbose}
    if language:
        kwargs["language"] = language
    if context:
        kwargs["context"] = context
    if chunk_duration:
        kwargs["chunk_duration"] = chunk_duration

    # Write to a sink path inside the cache; we read the structured result back, not the file.
    sink = audio_path.with_suffix(".asr-sink")
    try:
        result = generate_transcription(
            model=model,
            audio=str(audio_path),
            output_path=str(sink),
            format="json",
            **kwargs,
        )
    except TypeError:
        # Library may not accept all kwargs — retry with minimum viable set.
        result = generate_transcription(
            model=model,
            audio=str(audio_path),
            output_path=str(sink),
            format="json",
            verbose=verbose,
        )
    except Exception as e:
        raise ASRError(f"transcription failed: {e}") from e
    finally:
        for ext in (".json", ".srt", ".txt", ".vtt", ""):
            try:
                p = Path(str(sink) + ext)
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    text = getattr(result, "text", "") or ""
    segments = _segments_from_result(result)
    if not text.strip() and not segments:
        raise ASRError("ASR returned empty transcript")
    if not text.strip():
        text = " ".join(s.text for s in segments)

    # Qwen3-ASR returns one segment per chunk_duration window (default 240s),
    # which is unusable as SRT. Split at sentence/clause boundaries.
    segments = split_long_segments(segments)

    detected_language = getattr(result, "language", None) or language
    audio_duration = segments[-1].end if segments else None

    return Transcript(
        text=text.strip(),
        segments=segments,
        language=detected_language,
        audio_duration=audio_duration,
    )


def _transcribe_faster_whisper(
    audio_path: Path,
    model_repo: str,
    *,
    language: str | None,
    hotwords: list[str],
    verbose: bool,
) -> Transcript:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ASRError(f"faster-whisper not installed: {e}") from e

    try:
        # CTranslate2 model. Use int8 quantization on Mac (no CUDA), CPU device.
        model = WhisperModel(
            model_repo,
            device="cpu",
            compute_type="int8",
        )
    except Exception as e:
        raise ASRError(f"failed to load Whisper model {model_repo!r}: {e}") from e

    initial_prompt = None
    if hotwords:
        initial_prompt = "Glossary: " + ", ".join(hotwords)

    try:
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=language,
            beam_size=1,
            vad_filter=True,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
        )
        segments_list = list(segments_iter)
    except Exception as e:
        raise ASRError(f"transcription failed: {e}") from e

    out_segments: list[Segment] = []
    for s in segments_list:
        text = (s.text or "").strip()
        if not text:
            continue
        out_segments.append(Segment(start=float(s.start), end=float(s.end), text=text))

    full_text = " ".join(s.text for s in out_segments)
    if not full_text.strip() and not out_segments:
        raise ASRError("ASR returned empty transcript")

    # Defensive: Whisper segments are usually short, but apply the same splitter
    # for consistency in case a chunk merged two long sentences.
    out_segments = split_long_segments(out_segments)

    detected_lang = getattr(info, "language", None) or language
    duration = float(getattr(info, "duration", out_segments[-1].end if out_segments else 0.0))

    return Transcript(
        text=full_text.strip(),
        segments=out_segments,
        language=detected_lang,
        audio_duration=duration,
    )

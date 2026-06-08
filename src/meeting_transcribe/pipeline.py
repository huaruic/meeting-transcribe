"""Synchronous stage-by-stage pipeline. One Job per source file.

Stages run serially. Each stage writes its intermediate artifact to disk so a crash
between stages can be resumed (re-run a stage if its output is missing).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, load_hotwords
from .jobstore import JobStore
from .models import Job, PolishedTranscript, Stage, Transcript
from .providers.asr import ASRError, filename_language_hint, transcribe
from .providers.export import write_markdown, write_srt
from .providers.extract import AudioExtractionError, extract_audio
from .providers.polish import PolishError, llm_polish, rule_clean

ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class PipelineOutputs:
    markdown_path: Path
    srt_path: Path
    polished: PolishedTranscript


def _new_job(source: Path, output_dir: Path | None) -> Job:
    return Job(
        job_id=str(uuid.uuid4())[:8],
        source_path=source.resolve(),
        output_dir=output_dir.resolve() if output_dir else None,
    )


def _select_asr_repo(settings: Settings) -> tuple[str, str, str]:
    """Return (repo_id, display_name, engine_name) for the chosen ASR engine."""
    if settings.asr_engine == "whisper":
        return settings.asr_whisper_repo, "Whisper (faster-whisper)", "whisper"
    return settings.asr_qwen3_repo, "Qwen3-ASR-0.6B (mlx-audio)", "qwen3"


def run_pipeline(
    source: Path,
    *,
    settings: Settings,
    jobstore: JobStore | None = None,
    output_dir: Path | None = None,
    language: str | None = None,
    no_polish: bool = False,
    progress: ProgressFn | None = None,
    verbose: bool = False,
) -> PipelineOutputs:
    """Run extract → asr → polish → export on `source`. Synchronous, blocking.

    `language`: explicit override; if None we use the filename heuristic.
    `no_polish`: skip LLM and run rule_clean instead.
    Returns paths to the written markdown and SRT plus the in-memory result.
    """
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"source not found: {source}")

    out_dir = (output_dir or source.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / source.stem

    job = _new_job(source, out_dir)
    if jobstore is not None:
        jobstore.upsert(job)

    def step(stage: Stage, msg: str) -> None:
        job.stage = stage
        if jobstore is not None:
            jobstore.upsert(job)
        if progress is not None:
            progress(msg)

    # ---- 1. extract -------------------------------------------------------
    settings.ensure_dirs()
    wav_path = settings.cache_dir / "audio" / f"{job.job_id}.wav"
    step(Stage.EXTRACTING, "[1/4] extracting audio")
    try:
        extract_audio(source, wav_path)
    except (AudioExtractionError, FileNotFoundError) as e:
        job.error = str(e)
        job.stage = Stage.FAILED
        if jobstore is not None:
            jobstore.upsert(job)
        raise

    # ---- 2. transcribe ----------------------------------------------------
    hotwords = load_hotwords(settings.hotwords_path())
    lang = language or filename_language_hint(source.name)
    asr_repo, asr_name, asr_engine = _select_asr_repo(settings)
    step(Stage.TRANSCRIBING, f"[2/4] transcribing with {asr_name}")
    try:
        transcript: Transcript = transcribe(
            wav_path,
            asr_repo,
            engine=asr_engine,
            language=lang,
            hotwords=hotwords,
            chunk_duration=settings.chunk_duration_sec,
            verbose=verbose,
        )
    except ASRError as e:
        job.error = str(e)
        job.stage = Stage.FAILED
        if jobstore is not None:
            jobstore.upsert(job)
        raise

    # ---- 3. polish --------------------------------------------------------
    step(Stage.POLISHING, "[3/4] polishing transcript")
    if no_polish:
        polished_text = rule_clean(transcript.text)
        polished_flag = False
    else:
        try:
            polished_text = llm_polish(
                transcript.text,
                model_repo=settings.polish_repo,
                hotwords=hotwords,
                max_tokens=settings.polish_max_tokens,
                temperature=settings.polish_temperature,
                top_p=settings.polish_top_p,
                verbose=verbose,
            )
            polished_flag = True
        except PolishError as e:
            if progress is not None:
                progress(f"      polish fallback (rule cleaner) — {e}")
            polished_text = rule_clean(transcript.text)
            polished_flag = False

    polished = PolishedTranscript(
        raw_text=transcript.text,
        polished_text=polished_text,
        segments=transcript.segments,
        language=transcript.language,
        audio_duration=transcript.audio_duration,
        polished=polished_flag,
    )

    # ---- 4. export --------------------------------------------------------
    step(Stage.EXPORTING, "[4/4] exporting markdown + SRT")
    md_path = base.with_suffix(".md")
    srt_path = base.with_suffix(".srt")
    write_markdown(
        polished,
        md_path,
        title=source.stem,
        source_path=source,
        asr_engine=asr_name,
        polish_engine="Qwen3-4B-Instruct (mlx-lm)" if polished_flag else "rule cleaner",
    )
    write_srt(
        polished.segments,
        srt_path,
        polished_text=polished.polished_text if polished_flag else None,
    )

    if not settings.keep_audio:
        try:
            wav_path.unlink()
        except OSError:
            pass

    job.stage = Stage.DONE
    if jobstore is not None:
        jobstore.upsert(job)

    return PipelineOutputs(markdown_path=md_path, srt_path=srt_path, polished=polished)

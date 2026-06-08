"""Typer CLI entry. Single-file mode is the default; --watch enters watchfolder mode.

Subcommands:
    doctor    — environment + dependency + model check
    models    — list / download model artifacts
    hotwords  — open hotword list in $EDITOR
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import Settings, default_hotwords, load_hotwords
from .jobstore import JobStore
from .model_utils import (
    ModelSpec,
    download_model,
    is_cached,
    missing_models,
    required_models,
)
from .pipeline import run_pipeline
from .providers.extract import ffmpeg_available
from .watcher import MEDIA_EXTS, watch_directory

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    rich_markup_mode=None,
    help="Local-first meeting transcriber. Apple Silicon only.",
)
console = Console()


def _settings_from_flags(asr: str | None, keep_audio: bool) -> Settings:
    s = Settings()
    if asr:
        s.asr_engine = asr
    if keep_audio:
        s.keep_audio = True
    s.ensure_dirs()
    return s


def _ensure_models_interactive(
    settings: Settings, *, yes: bool = False, no_polish: bool = False
) -> bool:
    """Verify required models are downloaded. Prompt if missing. Returns True on success."""
    missing = [m for m in missing_models(settings) if not (no_polish and m.role == "polish")]
    if not missing:
        return True

    console.print("[yellow]some required models are not in the local cache:[/yellow]")
    total = 0
    for m in missing:
        console.print(f"  - {m.repo_id} (~{m.approx_size_mb} MB, role={m.role})")
        total += m.approx_size_mb
    console.print(f"  estimated total download: ~{total} MB")

    if not yes:
        if not typer.confirm("download now?", default=True):
            console.print("[red]aborting — required models are missing.[/red]")
            return False

    for m in missing:
        console.print(f"[cyan]downloading {m.repo_id} …[/cyan]")
        try:
            download_model(m.repo_id)
            console.print(f"[green]✓ {m.repo_id}[/green]")
        except Exception as e:
            console.print(f"[red]✗ {m.repo_id} — {e}[/red]")
            return False
    return True


def _make_progress(verbose: bool):
    def _log(msg: str) -> None:
        console.print(msg)
    return _log if verbose else _log  # always echo progress; verbose toggles inner libs


# ---------- root command (single file) -------------------------------------


@app.command(name="transcribe", help="Transcribe a single video/audio file.")
def transcribe_cmd(
    source: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False,
                                  readable=True, resolve_path=True,
                                  help="Path to video or audio file."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o",
                                           help="Where to write .md and .srt. Default: source dir."),
    asr: str = typer.Option("qwen3", "--asr", help="qwen3 | whisper"),
    language: str | None = typer.Option(None, "--language",
                                        help="auto | zh | en (default auto)"),
    no_polish: bool = typer.Option(False, "--no-polish",
                                   help="Skip LLM polish; use rule-based cleaner only."),
    keep_audio: bool = typer.Option(False, "--keep-audio",
                                    help="Keep extracted WAV instead of deleting after pipeline."),
    yes: bool = typer.Option(False, "--yes", "-y",
                             help="Auto-confirm model downloads on first run."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    if not ffmpeg_available():
        console.print("[red]ffmpeg not on PATH. Install via `brew install ffmpeg`.[/red]")
        raise typer.Exit(code=2)

    settings = _settings_from_flags(asr, keep_audio)
    if not _ensure_models_interactive(settings, yes=yes, no_polish=no_polish):
        raise typer.Exit(code=3)

    jobstore = JobStore(settings.jobs_path())
    progress = _make_progress(verbose)
    lang = None if (language is None or language == "auto") else language

    try:
        result = run_pipeline(
            source,
            settings=settings,
            jobstore=jobstore,
            output_dir=output_dir,
            language=lang,
            no_polish=no_polish,
            progress=progress,
            verbose=verbose,
        )
    except Exception as e:
        console.print(f"[red]✗ pipeline failed: {e}[/red]")
        raise typer.Exit(code=1) from None

    console.print(f"[green]✓[/green] {result.markdown_path}")
    console.print(f"[green]✓[/green] {result.srt_path}")


# ---------- watchfolder mode ------------------------------------------------


@app.command(name="watch", help="Watch a directory for new media files and process each.")
def watch_cmd(
    directory: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True,
                                     readable=True, resolve_path=True),
    asr: str = typer.Option("qwen3", "--asr"),
    language: str | None = typer.Option(None, "--language"),
    no_polish: bool = typer.Option(False, "--no-polish"),
    keep_audio: bool = typer.Option(False, "--keep-audio"),
    yes: bool = typer.Option(False, "--yes", "-y"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    if not ffmpeg_available():
        console.print("[red]ffmpeg not on PATH.[/red]")
        raise typer.Exit(code=2)

    settings = _settings_from_flags(asr, keep_audio)
    if not _ensure_models_interactive(settings, yes=yes, no_polish=no_polish):
        raise typer.Exit(code=3)

    jobstore = JobStore(settings.jobs_path())
    lang = None if (language is None or language == "auto") else language

    def on_ready(p: Path) -> None:
        console.print(f"[cyan]→ processing {p.name}[/cyan]")
        try:
            result = run_pipeline(
                p,
                settings=settings,
                jobstore=jobstore,
                output_dir=None,
                language=lang,
                no_polish=no_polish,
                progress=_make_progress(verbose),
                verbose=verbose,
            )
            console.print(f"[green]✓ {result.markdown_path.name}[/green]")
        except Exception as e:
            console.print(f"[red]✗ {p.name}: {e}[/red]")

    def on_log(msg: str) -> None:
        console.print(f"[dim]{msg}[/dim]")

    # On startup, also enqueue any not-yet-processed files already in the directory.
    initial = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS]
    if initial:
        console.print(f"[dim]initial sweep: {len(initial)} file(s) already present[/dim]")

    watch_directory(
        directory,
        on_ready=on_ready,
        on_log=on_log,
        initial_files=initial,
    )


# ---------- doctor ----------------------------------------------------------


@app.command(name="doctor", help="Diagnose environment readiness.")
def doctor_cmd() -> None:
    settings = Settings()
    settings.ensure_dirs()

    table = Table(show_header=True, header_style="bold")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")

    # ffmpeg
    if ffmpeg_available():
        try:
            ver = subprocess.run(
                ["ffmpeg", "-version"], capture_output=True, text=True, check=False
            ).stdout.splitlines()[0]
        except Exception:
            ver = "?"
        table.add_row("ffmpeg", "[green]ok[/green]", ver)
    else:
        table.add_row("ffmpeg", "[red]missing[/red]", "brew install ffmpeg")

    # mlx-audio
    if importlib.util.find_spec("mlx_audio") is not None:
        table.add_row("mlx-audio (python)", "[green]ok[/green]", "")
    else:
        table.add_row("mlx-audio (python)", "[red]missing[/red]", "uv pip install mlx-audio")

    # mlx-lm
    if importlib.util.find_spec("mlx_lm") is not None:
        table.add_row("mlx-lm (python)", "[green]ok[/green]", "")
    else:
        table.add_row("mlx-lm (python)", "[red]missing[/red]", "uv pip install mlx-lm")

    # arch
    import platform
    arch = platform.machine()
    if arch == "arm64":
        table.add_row("apple silicon", "[green]ok[/green]", arch)
    else:
        table.add_row("apple silicon", "[yellow]warn[/yellow]", arch)

    # models
    for m in required_models(settings):
        if is_cached(m.repo_id):
            table.add_row(f"model: {m.role}", "[green]cached[/green]", m.repo_id)
        else:
            table.add_row(f"model: {m.role}", "[yellow]missing[/yellow]", m.repo_id)

    # config dirs
    table.add_row("config dir", "[green]ok[/green]", str(settings.config_dir))
    table.add_row("cache dir", "[green]ok[/green]", str(settings.cache_dir))

    # hotwords
    hw = load_hotwords(settings.hotwords_path())
    table.add_row("hotwords", "[green]ok[/green]" if hw else "[dim]empty[/dim]",
                  f"{len(hw)} term(s)")

    console.print(table)


# ---------- models ----------------------------------------------------------


models_app = typer.Typer(no_args_is_help=True, help="Manage local model cache.")
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list_cmd() -> None:
    settings = Settings()
    table = Table(show_header=True, header_style="bold")
    table.add_column("role")
    table.add_column("repo")
    table.add_column("cached")
    for m in required_models(settings):
        table.add_row(m.role, m.repo_id,
                      "[green]yes[/green]" if is_cached(m.repo_id) else "[red]no[/red]")
    console.print(table)


@models_app.command("download")
def models_download_cmd(
    role: str | None = typer.Option(None, "--role",
                                    help="Only download a specific role (asr|polish). Default: all."),
) -> None:
    settings = Settings()
    targets: list[ModelSpec] = [
        m for m in required_models(settings) if role is None or m.role == role
    ]
    if not targets:
        console.print("[yellow]nothing to download.[/yellow]")
        return
    for m in targets:
        if is_cached(m.repo_id):
            console.print(f"[dim]already cached: {m.repo_id}[/dim]")
            continue
        console.print(f"[cyan]downloading {m.repo_id} (~{m.approx_size_mb} MB) …[/cyan]")
        try:
            download_model(m.repo_id)
            console.print(f"[green]✓ {m.repo_id}[/green]")
        except Exception as e:
            console.print(f"[red]✗ {m.repo_id} — {e}[/red]")


# ---------- hotwords --------------------------------------------------------


hotwords_app = typer.Typer(no_args_is_help=True, help="Manage the hotword list.")
app.add_typer(hotwords_app, name="hotwords")


@hotwords_app.command("path")
def hotwords_path_cmd() -> None:
    s = Settings()
    s.ensure_dirs()
    print(s.hotwords_path())


@hotwords_app.command("init")
def hotwords_init_cmd() -> None:
    """Seed the hotword file with sensible defaults if it doesn't exist."""
    s = Settings()
    s.ensure_dirs()
    p = s.hotwords_path()
    if p.exists():
        console.print(f"[yellow]already exists:[/yellow] {p}")
        return
    body = (
        "# meeting-transcribe hotwords — one per line. Lines starting with # are ignored.\n"
        "# These are preserved verbatim in the ASR + polish stages.\n"
        + "\n".join(default_hotwords())
        + "\n"
    )
    p.write_text(body, encoding="utf-8")
    console.print(f"[green]✓ seeded {p}[/green]")


@hotwords_app.command("edit")
def hotwords_edit_cmd() -> None:
    s = Settings()
    s.ensure_dirs()
    p = s.hotwords_path()
    if not p.exists():
        hotwords_init_cmd()
    editor = os.environ.get("EDITOR", "open")
    subprocess.run([editor, str(p)], check=False)


@hotwords_app.command("show")
def hotwords_show_cmd() -> None:
    s = Settings()
    p = s.hotwords_path()
    if not p.exists():
        console.print("[dim](no hotword file — run `meeting-transcribe hotwords init`)[/dim]")
        return
    print(p.read_text(encoding="utf-8"))


# ---------- entry -----------------------------------------------------------


def main() -> None:
    # Smart default: bare `meeting-transcribe FILE` (no subcommand) should run `transcribe FILE`.
    argv = sys.argv[1:]
    known = {"transcribe", "watch", "doctor", "models", "hotwords", "--help", "-h"}
    if argv and argv[0] not in known and not argv[0].startswith("-"):
        sys.argv = [sys.argv[0], "transcribe", *argv]
    app()


if __name__ == "__main__":
    main()

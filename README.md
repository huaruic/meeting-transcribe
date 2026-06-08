# meeting-transcribe

> Local, open-source CLI that turns long meeting / podcast / keynote videos into Chinese-majority transcripts (markdown + SRT) on Apple Silicon. Two ASR engines (**Qwen3-ASR-0.6B** via MLX, or **Whisper** via faster-whisper) → **Qwen3-4B-Instruct** polish. Nothing leaves your Mac.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-arm64-black.svg)](https://support.apple.com/en-us/HT211814)

## Why this exists

You receive `.mp4` files (interviews, roundtables, keynotes — often Chinese with English technical terms). Existing tools either:

- **lose your English terms** (transliterate "ChatGPT" → "查 GPT"),
- only do **real-time dictation** (not 1-hour batch jobs), or
- **upload your audio to a cloud service** (compliance / IP problem).

This tool does none of those. Two local ASR backends, a local LLM polisher, a hotword list that survives both stages, and a watchfolder for "drop the file, get the transcript."

## What it does

```
your video → ffmpeg extract → ASR (Qwen3-ASR or Whisper) → Qwen3-4B polish → .md + .srt
```

- Single file or **watchfolder** mode
- **Chinese-majority polish** that preserves English technical terms via a hotword list
- Long audio handled by `mlx-audio`'s built-in chunking (`chunk_duration`)
- **Resumable jobs** — a JSON-backed state machine; kill+restart picks up at the last completed stage
- All transcripts, audio, and model weights stay on your Mac

## Choosing an ASR engine

| Engine | Backend | Best for | Tradeoffs |
|---|---|---|---|
| `qwen3` (default) | `mlx-audio` + MLX | Single-language Chinese **or** English files — fastest, lowest memory, ANE-friendly | Auto-detects one language per file, so on a single mp4 that **mixes** EN + ZH speech it may transcribe one half and skip the other |
| `whisper` | `faster-whisper` + CTranslate2 | Known-mixed bilingual files (EN + ZH in the same recording) — robust language switching | CPU-based (no MLX), ~2× slower than Qwen3-ASR on the same hardware |

Rule of thumb: keep the default `qwen3`. Pass `--asr whisper` when you know the file mixes languages inside the same audio stream.

```bash
meeting-transcribe ~/Downloads/中文圆桌.mp4              # qwen3 default, fastest
meeting-transcribe ~/Downloads/keynote-EN.mp4            # qwen3, English keynote
meeting-transcribe ~/Downloads/bilingual.mp4 --asr whisper   # mixed EN+ZH speech in one file
```

## Requirements

- macOS on **Apple Silicon** (arm64). Tested on Python 3.12.
- [ffmpeg](https://ffmpeg.org/) on `$PATH` (`brew install ffmpeg`)
- ~4 GB free disk for first-run model download (cached in `~/.cache/huggingface/`)

## Install

```bash
git clone https://github.com/huaruic/meeting-transcribe.git
cd meeting-transcribe
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Verify the environment:

```bash
meeting-transcribe doctor
```

Pre-download models (optional — happens lazily on first run otherwise):

```bash
meeting-transcribe models download
```

## Usage

```bash
# Single file (default)
meeting-transcribe ~/Downloads/英文圆桌.mp4

# Watchfolder — drop files into a directory, get .md + .srt next to each
meeting-transcribe watch ~/Downloads/百度网盘/

# Skip LLM polish (keep raw ASR output)
meeting-transcribe ~/Downloads/demo.mp4 --no-polish

# Force a specific language (default: auto)
meeting-transcribe ~/Downloads/keynote.mp4 --language en

# Switch ASR engine
meeting-transcribe ~/Downloads/audio.mp4 --asr whisper
```

## Hotwords (preserve English terms in Chinese transcripts)

```bash
meeting-transcribe hotwords init   # seeds a sensible default list
meeting-transcribe hotwords edit   # opens in $EDITOR
meeting-transcribe hotwords show   # prints current list
```

The hotword list at `~/.config/meeting-transcribe/hotwords.txt` is injected both into the ASR `context` and the polish system prompt — so terms like `ChatGPT`, `MVP`, `SaaS`, `Kubernetes` stay verbatim instead of getting transliterated to "查 GPT" / "凯特".

## Output format

For `英文圆桌.mp4`:

- `英文圆桌.md` — markdown with `## [mm:ss]` timestamped sections and a polished body
- `英文圆桌.srt` — standard SRT for video players

Example:

```markdown
# sample-mixed

> Source: `sample-mixed.mp4` · 00:15 · Whisper (faster-whisper) → Qwen3-4B-Instruct (mlx-lm)
> Transcribed: 2026-06-08T04:34:55+08:00

## [00:00]

Hello, this is a test. We are evaluating the meeting transcribe pipeline.
Key terms to watch are ChatGPT, MVP, and SaaS.
你好，这是一个测试样本。我们要验证 meeting transcribe 这个工具的转写效果。
```

CJK ↔ Latin spacing is applied in the polish stage (note the spaces around `meeting transcribe`).

## Privacy

This is the entire network surface area:

- **Once**, on first run: model weights download from Hugging Face into `~/.cache/huggingface/` (`mlx-community/Qwen3-ASR-0.6B-4bit`, `mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ`, and optionally a Whisper model).
- **Never after that.** No OpenAI / Anthropic / cloud transcription clients are imported anywhere in the codebase. ASR and polish run via `mlx`, `mlx-lm`, `mlx-audio`, and `faster-whisper` — all local-only frameworks.

Run with the network off after the first download and it still works.

## Architecture

```
src/meeting_transcribe/
├── cli.py              Typer entry + subcommands (doctor / models / hotwords)
├── pipeline.py         extract → asr → polish → export
├── jobstore.py         JSON-backed state machine persistence (kill-safe resume)
├── watcher.py          watchdog file system observer
├── model_utils.py      HuggingFace cache check + pre-download
├── config.py           pydantic settings
├── models.py           Segment / Transcript / PolishedTranscript / Job
└── providers/
    ├── extract.py      ffmpeg subprocess (mp4 → 16 kHz mono wav)
    ├── asr.py          Qwen3-ASR-0.6B via mlx-audio  OR  Whisper via faster-whisper
    ├── polish.py       Qwen3-4B-Instruct-2507 via mlx-lm + deterministic rule fallback
    └── export.py       markdown + SRT writers
```

## Tests

```bash
pytest tests/unit                      # 21 unit tests, no model loading (~0.2s)
pytest tests/integration -m slow       # real-model integration tests (~minutes)
```

Integration tests use **real models** loaded from `~/.cache/huggingface/` — there are no mocks. Acceptance evidence (latency, memory, output samples for both ASR engines) lives in [`docs/Acceptance.md`](docs/Acceptance.md).

## Project status

v0.1 — alpha. End-to-end pipeline works on real mp4s with real models; 25 tests passing including real-model integration runs. Not yet on PyPI (install via `git clone` for now).

**Not yet implemented (planned for v0.2):**

- Speaker diarization
- Subtitle burn-in to the source video
- PyPI release / `pipx install meeting-transcribe`

## Contributing

Issues and PRs welcome. For non-trivial changes, please open an issue first to discuss scope.

When submitting:

1. `ruff check src tests` should pass
2. `pytest tests/unit` should pass (integration tests need ~4 GB of model weights, so they're opt-in via `-m slow`)
3. Keep changes surgical — this is an indie tool, not a framework

## License

[Apache-2.0](LICENSE)

## Acknowledgments

Built on the shoulders of:

- [**Qwen3-ASR-0.6B**](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-4bit) and [**Qwen3-4B-Instruct-2507**](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-053124) — Alibaba's Qwen team
- [**MLX**](https://github.com/ml-explore/mlx), [**mlx-lm**](https://github.com/ml-explore/mlx-lm), [**mlx-audio**](https://github.com/Blaizzy/mlx-audio) — Apple ML Research and community
- [**faster-whisper**](https://github.com/SYSTRAN/faster-whisper) and [**CTranslate2**](https://github.com/OpenNMT/CTranslate2) — SYSTRAN
- [**OpenAI Whisper**](https://github.com/openai/whisper) — the original model

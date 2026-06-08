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
- [ffmpeg](https://ffmpeg.org/) on `$PATH` — `brew install ffmpeg`
- [uv](https://github.com/astral-sh/uv) — `brew install uv` (or `curl -LsSf https://astral.sh/uv/install.sh | sh`). Plain `pip` also works; substitute `python -m venv` and `pip install` below.
- ~4 GB free disk for the model cache (`~/.cache/huggingface/`). Models are downloaded **on first run**, not at install time.

## Install

```bash
git clone https://github.com/huaruic/meeting-transcribe.git
cd meeting-transcribe
uv venv --python 3.12          # create an isolated Python 3.12 environment in .venv/
source .venv/bin/activate      # activate it (your prompt should show (.venv))
uv pip install -e .             # install meeting-transcribe + runtime deps (editable)
```

What each line does:

| Command | What it does |
|---|---|
| `uv venv --python 3.12` | Creates a virtual environment in `.venv/` pinned to Python 3.12 so this project's deps don't pollute system Python. |
| `source .venv/bin/activate` | Activates the venv so `meeting-transcribe`, `python`, `pip` all resolve inside `.venv/`. Run this in every new shell. |
| `uv pip install -e .` | Installs the project from `pyproject.toml` in editable mode (`-e`) — runtime dependencies only (~150 MB: typer, mlx, mlx-lm, mlx-audio, faster-whisper, pydantic, …). |

> Contributors only: `uv pip install -e ".[dev]"` instead — the `[dev]` extra adds pytest / ruff / mypy. End users don't need this.

Verify the environment (checks ffmpeg, MLX, Apple Silicon, model cache):

```bash
meeting-transcribe doctor
```

## First run — models download on demand

The first time you transcribe anything, the tool checks the local Hugging Face cache. If the models are missing, it lists them and asks for confirmation before downloading:

```
$ meeting-transcribe ~/Downloads/sample.mp4
some required models are not in the local cache:
  - mlx-community/Qwen3-ASR-0.6B-4bit (~650 MB, role=asr)
  - mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ (~2500 MB, role=polish)
  estimated total download: ~3150 MB
download now? [Y/n]:
```

Three ways to handle this:

```bash
# A) Just answer "Y" when prompted (recommended for first try)
meeting-transcribe ~/Downloads/sample.mp4

# B) Auto-confirm — useful in scripts or background runs
meeting-transcribe ~/Downloads/sample.mp4 --yes

# C) Pre-download everything upfront (no surprises mid-pipeline)
meeting-transcribe models download
```

After this one-time download (~3 GB), everything is local. **No network calls during transcription or polish.**

## Usage — two ASR engines

Pick the engine that matches your audio. The polish stage (Qwen3-4B) is the same either way.

### Option A — Qwen3-ASR (default, fastest)

Best for single-language files — pure Chinese, or pure English. Runs on MLX → uses the Apple Neural Engine, low memory, ~2.4s for a 15s clip.

```bash
meeting-transcribe ~/Downloads/中文圆桌.mp4
meeting-transcribe ~/Downloads/keynote-EN.mp4
```

Caveat: on a single mp4 that **mixes** EN + ZH speech, Qwen3-ASR may auto-detect one language and skip the other half. Use Option B in that case.

### Option B — Whisper (mixed-language files)

Best for recordings where speakers switch between English and Chinese mid-conversation. Uses `faster-whisper` (CTranslate2, CPU) — ~2× slower than Qwen3-ASR but handles language switches robustly.

```bash
meeting-transcribe ~/Downloads/bilingual-roundtable.mp4 --asr whisper
```

### Other modes

```bash
# Watchfolder — drop files into a directory, get .md + .srt next to each
meeting-transcribe watch ~/Downloads/百度网盘/

# Force a specific language instead of auto-detect
meeting-transcribe ~/Downloads/keynote.mp4 --language en

# Watchfolder with Whisper as the ASR engine
meeting-transcribe watch ~/Downloads/inbox/ --asr whisper
```

## Polish (LLM rewrite) — on by default

By default every run goes through **Qwen3-4B-Instruct** to:

- fix mistranscribed homophones (`物缘万里` → `不远万里`)
- restore transliterated English names (`莫拉基` → `Lucky`) even if not in the hotword list
- add CJK ↔ Latin spacing (`为了 Lucky`, not `为了Lucky`)
- preserve hotwords verbatim

To skip polish (raw ASR text only):

```bash
meeting-transcribe ~/Downloads/demo.mp4 --no-polish
```

With `--no-polish`, the polish model (2.5 GB) is **not downloaded** — useful on a tight disk or for a quick raw-text-only check. The output is still a `.md` + `.srt`, just without the LLM rewrite.

## Hotwords (preserve English terms in Chinese transcripts)

```bash
meeting-transcribe hotwords init   # seeds a sensible default list
meeting-transcribe hotwords edit   # opens in $EDITOR
meeting-transcribe hotwords show   # prints current list
```

The hotword list at `~/.config/meeting-transcribe/hotwords.txt` is injected both into the ASR `context` and the polish system prompt — so terms like `ChatGPT`, `MVP`, `SaaS`, `Kubernetes` stay verbatim instead of getting transliterated to "查 GPT" / "凯特".

## Output format

For `英文圆桌.mp4`:

- `英文圆桌.md` — plain-prose markdown (no timestamps in the body); one sentence per paragraph
- `英文圆桌.srt` — standard SRT for video players; cue text uses the **polished** transcript when sentence count aligns with ASR segments

Example (`lucky_2.md`):

```markdown
# lucky_2

> Source: `lucky_2.mp4` · 00:15 · Qwen3-ASR-0.6B (mlx-audio) → Qwen3-4B-Instruct (mlx-lm)
> Transcribed: 2026-06-08T12:56:24+08:00

天津的叔叔，不远万里开车过来，就为了 Lucky。

对呀，笑死！

Lucky，好，怎么样？
```

Notes:
- CJK ↔ Latin spacing is applied in the polish stage (e.g. `为了 Lucky`).
- Misheard idioms get restored where the LLM is confident (`物缘万里 → 不远万里`).
- Transliterated English names get restored (`莫拉基 → Lucky`) even if not in the hotword list.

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

# meeting-transcribe — Design

**Date:** 2026-06-08
**Status:** Draft, awaiting user approval
**Author:** Ernest + Claude (brainstorming session)

## 1. Overview

`meeting-transcribe` is a local-first command-line tool that turns long meeting / podcast / keynote videos into clean Chinese transcripts plus timestamped subtitles. The pipeline runs entirely on Apple Silicon via MLX: Qwen3-ASR-0.6B for transcription and Qwen3-4B-Instruct-2507 for polishing. The project is open-sourced under Apache-2.0.

The originating use case: a friend receives `.mp4` files (a mix of Chinese-majority content with English technical term interjections, including English roundtables) from 百度网盘 and currently uses 格式工厂 → manual ASR → manual cleanup. That workflow is broken because each step requires a human to babysit. This tool replaces it with one command (or a watchfolder) and returns ready-to-edit markdown plus SRT.

## 2. Goals

**In scope for v1:**
- Single-file CLI: `meeting-transcribe <path>` → outputs `<name>.md` + `<name>.srt`
- Watchfolder mode: `meeting-transcribe --watch <dir>` → auto-process new mp4s
- Long audio (1+ hour) handled correctly with VAD-based chunking
- Chinese-majority polish that preserves English technical terms via a user-maintained hotword list
- All processing local — no audio or transcript leaves the device
- Apple Silicon optimized via MLX
- Open-sourced under Apache-2.0

**Out of scope for v1 (deferred to v2):**
- Speaker diarization (multi-speaker labels)
- Subtitle burn-in to video (only soft SRT export)
- Web UI
- Windows / Linux native packaging (Python runs everywhere but is untested off macOS)
- Cloud ASR or cloud LLM fallback
- Upload to social platforms

**Non-goals (never):**
- A full Descript-style transcript-first video editor
- Multi-tenant SaaS
- Custom ASR model training

## 3. Architecture

Single Python process. No web server, no database, no message queue. State is `asyncio.Queue` + JSON file on disk.

```
┌─────────────────────────────────────────────────────────────┐
│  CLI (Typer)                                                 │
│  ─ meeting-transcribe FILE                                   │
│  ─ meeting-transcribe --watch DIR                            │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Pipeline (async state machine, in-process)                  │
│  pending → extracting → transcribing → polishing             │
│         → exporting → done / failed                          │
└─────────────────────────────────────────────────────────────┘
       │            │              │                │
       ▼            ▼              ▼                ▼
┌──────────┐  ┌───────────┐  ┌────────────┐  ┌─────────────┐
│ ffmpeg   │  │ Qwen3-ASR │  │ Qwen3-4B   │  │ Markdown    │
│ subprocess│  │ (mlx-audio│  │ -Instruct  │  │ + SRT       │
│ video→wav│  │ + VAD     │  │ (mlx-lm)   │  │ exporter    │
│ 16k mono │  │ chunking) │  │            │  │             │
└──────────┘  └───────────┘  └────────────┘  └─────────────┘

      Watchdog ─── monitors --watch dir, enqueues new mp4s
      JobStore ─── JSON file at ~/.cache/meeting-transcribe/jobs.json
                   for resumable state across process restarts
```

## 4. Modules

| Module | Path | Responsibility |
|---|---|---|
| CLI | `src/meeting_transcribe/cli.py` | Typer entry. Two subcommands: implicit single-file (default), `--watch DIR`. Settings overrides via flags. |
| Pipeline | `src/meeting_transcribe/pipeline.py` | Async state machine. One job = one file. Stages run sequentially; intermediate artifacts written to disk so a crash resumes from the last finished stage. |
| AudioExtractor | `src/meeting_transcribe/providers/extract.py` | `ffmpeg -i in.mp4 -ac 1 -ar 16000 -vn out.wav`. Subprocess. Validates ffmpeg is on PATH at startup. |
| ASRProvider | `src/meeting_transcribe/providers/asr.py` | Loads Qwen3-ASR-0.6B via `mlx-audio`. VAD-splits long audio using `silero-vad`, transcribes per chunk, reassembles with offset-corrected timestamps. |
| PolishProvider | `src/meeting_transcribe/providers/polish.py` | Loads Qwen3-4B-Instruct via `mlx-lm`. Injects hotword list into prompt. One-shot polish per full transcript (262K context tolerates ~1 hour). |
| Exporter | `src/meeting_transcribe/providers/export.py` | Writes markdown (header + timestamped sections) and SRT. |
| Watcher | `src/meeting_transcribe/watcher.py` | `watchdog` file system observer. Filters to mp4/mkv/mov/m4a/wav. Debounces "still writing" by waiting for file size to stabilize for 5 seconds before enqueueing. |
| JobStore | `src/meeting_transcribe/jobstore.py` | JSON file persistence. Reads on startup, writes after each stage transition. Format: `{job_id, source_path, stage, error?, started_at, finished_at}`. |
| Config | `src/meeting_transcribe/config.py` | Pydantic-Settings. Reads `~/.config/meeting-transcribe/config.toml` + env vars + CLI flags. Hotwords from `~/.config/meeting-transcribe/hotwords.txt`. |
| Models | `src/meeting_transcribe/models.py` | Dataclasses: `Job`, `Segment`, `Transcript`, `Hotwords`, `Settings`. |

## 5. Model Selection

| Stage | Model | HuggingFace repo | Quantization | Local size |
|---|---|---|---|---|
| ASR primary | Qwen3-ASR-0.6B | `mlx-community/Qwen3-ASR-0.6B-4bit` | 4bit | ~600 MB |
| ASR fallback | Whisper large-v3-turbo | `mlx-community/whisper-large-v3-turbo` | 4bit | ~800 MB |
| Polish | Qwen3-4B-Instruct-2507 | `mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510` | 4bit DWQ | ~2.5 GB |

Total cold-start download: ~3.9 GB. Models cached in `~/.cache/huggingface/`. First run requires network; subsequent runs are fully offline.

ASR fallback triggers ONLY at model-load time:
- User explicitly sets `--asr whisper`
- Qwen3-ASR model load fails (e.g., MLX runtime mismatch, weights missing, OOM during init)

Mid-run transcription errors (corrupt chunk, decode error) fail the current job loudly and move to the next file in the queue. They do NOT silently swap engines mid-job — that would invalidate timestamps and produce inconsistent output.

Polish has two tiers, both lives in `PolishProvider`:
- **Default:** Qwen3-4B-Instruct via `mlx-lm` (LLM polish)
- **Fallback:** Deterministic rule-based cleaner (strip filler words `嗯/啊/呃`, normalize punctuation, add CJK-Latin spacing). Triggers when LLM load fails OR `--no-polish` is set.

## 6. Long-Audio Strategy

**ASR chunking** — Qwen3-ASR's forced aligner is documented as supporting up to ~5 minutes. To handle 1-hour videos:

1. Run `silero-vad` over the wav to detect silence boundaries.
2. Greedy-pack speech segments into chunks ≤ 240 seconds, splitting only at silence (never mid-sentence).
3. Transcribe each chunk with `language` hint (auto / zh / en based on filename heuristic).
4. Offset each chunk's segment timestamps by the chunk's start time in the original audio.
5. Concatenate all segments into one `Transcript`.

**Polish is one-shot** — Qwen3-4B has 262K native context. A 60-min transcript ≈ 15K Chinese characters ≈ 25K tokens, well within limits. No chunking needed for polish.

**Filename language heuristic:**
```python
def language_hint(name: str) -> str | None:
    if re.search(r"\b(ENG|EN)\b", name) or "english" in name.lower():
        return "en"
    if re.search(r"[一-鿿]", name):
        return "zh"
    return None  # let model auto-detect
```

**Long monologue fallback:** If a single VAD speech segment exceeds 240 s without internal silence, split at the longest pause within that segment (even if shorter than the VAD threshold). Last resort: hard-cut at 240 s — log a warning so the user knows a chunk boundary landed mid-sentence.

## 7. Polish Prompt (v1)

```
You are a Chinese transcript editor. The raw transcript comes from speech recognition and may contain typos, missing punctuation, oral-only fillers, and misrecognized proper nouns.

Tasks:
1. Fix typos and add Chinese punctuation (，。！？；："" — full-width).
2. Restore English technical terms (see hotword list below) where they were transliterated.
3. Insert a half-width space between Chinese and adjacent Latin characters or digits.
4. Preserve the speaker's natural oral tone. Do NOT paraphrase, do NOT summarize, do NOT add facts.
5. Output plain text only. No markdown, no commentary.

English technical terms to preserve as-is:
{hotwords}

Raw transcript:
{transcript}
```

`{hotwords}` is the contents of `~/.config/meeting-transcribe/hotwords.txt` (one term per line, empty file is OK). Sampling: `temperature=0.2`, `top_p=0.8` (model card recommends `0.7 / 0.8 / 20` for general use; we use lower temperature because polish needs determinism, not creativity).

## 8. CLI Surface

```bash
# Single file (default)
$ meeting-transcribe ~/Downloads/英文圆桌.mp4
[1/4] Extracting audio (ffmpeg) ........... done (12s)
[2/4] Transcribing (Qwen3-ASR-0.6B) ....... 18 chunks
       chunk  1/18 ████████████████████ 100%
       chunk  2/18 ████████████░░░░░░░░  60%
       ...
[3/4] Polishing (Qwen3-4B-Instruct) ....... done (94s)
[4/4] Exporting ........................... done

✅ ~/Downloads/英文圆桌.md  (15.2 KB)
✅ ~/Downloads/英文圆桌.srt (8.4 KB)

# Watchfolder
$ meeting-transcribe --watch ~/Downloads/百度网盘/
👀 Watching ~/Downloads/百度网盘/  (resuming 2 jobs from last session)
[queued]    英文圆桌.mp4
[running]   demo2.mp4 → transcribing (12/24)
[done]      Keynote 2(ENG).mp4 → ~/Downloads/百度网盘/Keynote 2(ENG).md

# Flags
--asr {qwen3,whisper}      default: qwen3
--no-polish                skip LLM polish, output raw ASR
--language {auto,zh,en}    default: auto (uses filename heuristic, falls back to model)
--output-dir DIR           default: same dir as source
--keep-audio               default: false (delete extracted wav after pipeline)
--verbose / -v             default: false
--config PATH              default: ~/.config/meeting-transcribe/config.toml

# Subcommands
meeting-transcribe doctor   # diagnose: ffmpeg available? mlx working? models downloaded?
meeting-transcribe models   # list / download / remove cached models
meeting-transcribe hotwords # open hotword file in $EDITOR
```

## 9. Output Formats

**Markdown** (`<basename>.md`):

```markdown
# 英文圆桌

> Source: `英文圆桌.mp4` · 75 min 23 s · Qwen3-ASR-0.6B → Qwen3-4B-Instruct
> Transcribed: 2026-06-08T14:23:17+08:00

## [00:00]

第一段润色后的稿子内容，保持口语自然度，英文术语如 ChatGPT、MVP 保留原文……

## [03:42]

第二段……
```

Sections are demarcated at silence boundaries that align with VAD chunks. Each section heading is `## [mm:ss]` (or `## [hh:mm:ss]` if hours present). Output is UTF-8, no BOM, LF line endings.

**SRT** (`<basename>.srt`):

Standard SRT. Each cue is one ASR segment (typically 5–15 seconds). Single speaker label in v1. Example:

```
1
00:00:00,000 --> 00:00:04,250
今天我们要聊的是 ChatGPT 在产品设计里的几个用法。

2
00:00:04,250 --> 00:00:09,800
首先看 MVP 阶段，AI 怎么帮助快速验证。
```

## 10. Project Structure

```
meeting-transcribe/
├── src/meeting_transcribe/
│   ├── __init__.py
│   ├── cli.py
│   ├── pipeline.py
│   ├── jobstore.py
│   ├── watcher.py
│   ├── config.py
│   ├── models.py
│   └── providers/
│       ├── __init__.py
│       ├── extract.py
│       ├── asr.py
│       ├── polish.py
│       └── export.py
├── tests/
│   ├── unit/
│   │   ├── test_pipeline.py
│   │   ├── test_jobstore.py
│   │   ├── test_watcher.py
│   │   ├── test_export.py
│   │   ├── test_polish_prompt.py
│   │   └── providers/
│   │       └── test_*.py (mock-model tests)
│   ├── integration/
│   │   ├── test_e2e_short.py    (30-second sample, real models, marked @slow)
│   │   └── fixtures/
│   │       └── sample-30s.mp4
│   └── conftest.py
├── docs/
│   ├── superpowers/specs/
│   │   └── 2026-06-08-meeting-transcribe-design.md   (this file)
│   ├── Acceptance.md   (manual acceptance checklist)
│   └── Models.md       (model selection rationale + download instructions)
├── scripts/
│   ├── e2e.sh          (end-to-end smoke test with real models)
│   └── lint.sh
├── pyproject.toml      (hatchling build, dependencies, dev-deps)
├── uv.lock
├── README.md
├── LICENSE             (Apache-2.0)
├── .gitignore
└── .github/workflows/
    └── ci.yml          (ruff + mypy + pytest unit; integration runs locally only)
```

## 11. Testing Strategy

The user explicitly asked for **完成测试、验收** — testing must be visible, not implied.

**Unit tests (`tests/unit/`)** — fast, run on every commit:
- Pipeline state machine: transition validity, error propagation, resumability
- JobStore: serialize / deserialize / atomic write, corrupted file recovery
- Watcher: file debouncing, extension filter, ignores hidden / partial files
- Exporter: markdown formatting, SRT cue generation, escape characters, timestamp format
- Polish prompt: hotword injection, empty hotword list, prompt length under model limit
- Providers (with mock models): extract.py validates ffmpeg args, asr.py validates VAD chunking math, polish.py validates sampling params

**Coverage target (aspirational, not gating):** ≥ 85% line coverage on `pipeline.py`, `jobstore.py`, `watcher.py`, `export.py`. Provider coverage lower because model interaction is mocked. CI does not block on coverage; the number is tracked to flag regressions.

**Integration tests (`tests/integration/`)** — real models, marked `@pytest.mark.slow`, opt-in via `pytest -m slow`:
- 30-second bilingual sample mp4 → full pipeline → assert markdown contains expected proper nouns (one known Chinese phrase + one known English term)
- Same sample with `--no-polish` → assert raw ASR output is non-empty
- Same sample with `--asr whisper` → assert fallback path works

**E2E (`scripts/e2e.sh`)** — local-only, manual:
- Real 30-min mp4
- Full pipeline including watchfolder mode
- Diff markdown + SRT against a committed expected snapshot (hash, not byte-for-byte — segments allowed to drift slightly)

**Static checks:**
- `ruff check` + `ruff format --check`
- `mypy --strict` on `src/meeting_transcribe/`

**CI matrix:** Python 3.11 + 3.12, macOS-14 (Apple Silicon) only. Linux CI not configured in v1 (no MLX).

## 12. Acceptance Criteria

The friend can sign off on v1 when ALL of these hold for a representative real meeting file (1-hour mp4 from his actual workflow):

1. **Correctness:**
   - Markdown is generated and contains coherent Chinese text covering the full audio
   - SRT is generated, plays correctly when loaded into VLC alongside the video
   - English technical terms in the hotword list appear as English, not transliterated
   - No audio file leaks: extracted wav is removed unless `--keep-audio` is set

2. **Performance (on M2 Pro or better, 16 GB+ RAM):**
   - ASR completes in ≤ 0.5× real-time (1 hour audio → ≤ 30 minutes)
   - Polish completes in ≤ 5 minutes for a 1-hour transcript
   - Memory does not exceed 12 GB resident during a single job

3. **Reliability:**
   - Watchfolder mode runs continuously for 24 hours without crashing
   - Killing the process mid-job and restarting resumes from the last completed stage
   - Corrupted or unreadable mp4 produces a clear error message and the next file in the queue still processes

4. **Privacy:**
   - No network traffic during transcription or polish (verified with `lsof -i` or `nettop`) after initial model download
   - No audio path appears in any log file

5. **Ergonomics:**
   - Installing via `pipx install meeting-transcribe` from PyPI works on a fresh Mac
   - `meeting-transcribe doctor` correctly diagnoses missing ffmpeg, missing models, broken MLX
   - README is clear enough that someone other than the author can install and use it without follow-up questions

Manual acceptance checklist lives in `docs/Acceptance.md`. The friend's sign-off is recorded there.

## 13. Milestones

| Milestone | Duration | Deliverable |
|---|---|---|
| **M1: single-file CLI v0** | 3–5 days | `extract → asr → polish → export` end-to-end on a short file. No chunking, no watch. Unit tests for pipeline + exporter passing. |
| **M2: long-audio + chunking** | 2–3 days | silero-vad integration, timestamp reassembly. Integration test passes on a 30-min file. |
| **M3: watchfolder + JobStore** | 1–2 days | `--watch DIR` with resume-on-restart. JobStore tests passing. |
| **M4: polish + release v1.0** | 2 days | README, demo gif, PyPI publish, GitHub release, friend acceptance test. |
| **Total** | **~2 weeks** | Friend can install and use. |

Each milestone ends with: unit tests green, lint green, manual smoke test recorded.

## 14. Deferred to v2

Tracked in a v2 backlog, not in scope for v1:

- **Diarization** — sherpa-onnx + cam++ for multi-speaker labeling. Output: each markdown section and each SRT cue labeled with a speaker tag.
- **Subtitle burn-in** — soft SRT is enough for v1; v2 may add `--burn` to produce a new mp4 with hard-coded subtitles via ffmpeg.
- **Web UI** — optional `--serve` mode that exposes a localhost FastAPI + simple React frontend for queue management.
- **Swift wrapper** — Tauri or native SwiftUI macOS app that calls this CLI as a subprocess, only if Python CLI is validated by real usage.
- **Model auto-update** — periodic check for new model versions on HuggingFace.

## 14a. Revisions during implementation

- **2026-06-08:** Whisper fallback backend changed from `mlx-audio.stt` Whisper port to `faster-whisper` (CTranslate2). The MLX-community Whisper port has tokenizer / detect_language bugs in `mlx-audio 0.4.4` that block use of `large-v3-turbo`. `faster-whisper` is well-tested, handles bilingual audio robustly, and was already present in the user's environment. Trade-off: faster-whisper runs on CPU/CT2 (no MLX/ANE) so it's ~2× slower than Qwen3-ASR. Qwen3-ASR remains the default fast path.

## 15. Open Risks

1. **`mlx-audio` Qwen3-ASR support maturity** — the community port exists and is used by Piko, but Python bindings may lag behind Swift. Mitigation: ASR provider has a Whisper fallback that uses the mature `mlx-whisper` package.

2. **Qwen3-ASR transliteration of English terms** — the model card doesn't document code-switching behavior. If transliteration is bad even with hotword polish, the system loses one of its value props. Mitigation: integration test on a known bilingual sample, escalate to Whisper-as-primary if Qwen3-ASR's English term preservation is unacceptable.

3. **silero-vad accuracy on non-speech audio** — meetings with long pauses, applause, or music may produce uneven chunks. Mitigation: clamp minimum chunk size to 10 seconds, fall back to fixed 240-second windows if VAD returns implausibly few segments.

4. **`mlx-lm` polish latency on 25K-token transcripts** — one-shot polish may be slow even on M2 Pro. If polish takes > 10 minutes for 1 hour of audio, fall back to chunked polish (paragraph-by-paragraph, preserve term consistency via a shared system prompt).

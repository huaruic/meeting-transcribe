#!/usr/bin/env bash
# Generate a short bilingual sample video for testing.
# Uses macOS `say` (text-to-speech) + ffmpeg.
# Result is committed under tests/fixtures/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIXTURE_DIR="$ROOT_DIR/tests/fixtures"
mkdir -p "$FIXTURE_DIR"

AIFF_EN="$FIXTURE_DIR/sample-en.aiff"
AIFF_CN="$FIXTURE_DIR/sample-zh.aiff"
WAV_OUT="$FIXTURE_DIR/sample-mixed.wav"
MP4_OUT="$FIXTURE_DIR/sample-mixed.mp4"

EN_TEXT="${EN_TEXT:-Hello. This is a test. We are evaluating the meeting transcribe pipeline. Key terms to watch are ChatGPT, MVP, and SaaS.}"
ZH_TEXT="${ZH_TEXT:-你好，这是一个测试样本。我们要验证 meeting transcribe 这个工具的转写效果。}"

if ! command -v say >/dev/null 2>&1; then
  echo "macOS \`say\` command not found." >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found." >&2
  exit 1
fi

echo ">> generating English speech ($AIFF_EN)"
say --voice Samantha --output-file "$AIFF_EN" "$EN_TEXT"

echo ">> generating Chinese speech ($AIFF_CN)"
say --voice Tingting --output-file "$AIFF_CN" "$ZH_TEXT" 2>/dev/null \
  || say --output-file "$AIFF_CN" "$ZH_TEXT"

echo ">> concatenating to single wav ($WAV_OUT)"
ffmpeg -y \
  -i "$AIFF_EN" -i "$AIFF_CN" \
  -filter_complex "[0:a][1:a]concat=n=2:v=0:a=1[a]" \
  -map "[a]" -ac 1 -ar 16000 -acodec pcm_s16le \
  "$WAV_OUT" 2>/dev/null

echo ">> packaging as mp4 with a black video track ($MP4_OUT)"
DURATION=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WAV_OUT")
ffmpeg -y \
  -f lavfi -i "color=size=320x240:duration=${DURATION}:rate=15:color=black" \
  -i "$WAV_OUT" \
  -c:v libx264 -tune stillimage -pix_fmt yuv420p \
  -c:a aac -ar 16000 -ac 1 \
  -shortest "$MP4_OUT" 2>/dev/null

echo
echo "fixtures written:"
ls -lh "$FIXTURE_DIR"

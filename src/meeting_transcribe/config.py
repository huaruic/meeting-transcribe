"""Settings + hotword loading."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_config_dir() -> Path:
    return Path.home() / ".config" / "meeting-transcribe"


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "meeting-transcribe"


class Settings(BaseSettings):
    """Runtime settings. Override priority: CLI flags > env vars > config.toml > defaults."""

    model_config = SettingsConfigDict(
        env_prefix="MT_",
        env_file=None,
        extra="ignore",
    )

    asr_engine: str = Field(default="qwen3", description="qwen3 | whisper")
    asr_qwen3_repo: str = "mlx-community/Qwen3-ASR-0.6B-4bit"
    # Whisper goes through faster-whisper / CTranslate2, not MLX, because mlx-audio's
    # Whisper backend (as of 0.4.4) has tokenizer / detect_language bugs that affect
    # the large-v3-turbo port. faster-whisper is the well-supported alternative.
    asr_whisper_repo: str = "Systran/faster-whisper-large-v3"
    polish_repo: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510"

    chunk_duration_sec: float = 240.0
    polish_max_tokens: int = 8192
    polish_temperature: float = 0.2
    polish_top_p: float = 0.8

    config_dir: Path = Field(default_factory=_default_config_dir)
    cache_dir: Path = Field(default_factory=_default_cache_dir)

    keep_audio: bool = False

    def hotwords_path(self) -> Path:
        return self.config_dir / "hotwords.txt"

    def jobs_path(self) -> Path:
        return self.cache_dir / "jobs.json"

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


def load_hotwords(path: Path) -> list[str]:
    """Read hotword list from a text file. One term per line, empty lines and # comments ignored."""
    if not path.exists():
        return []
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def default_hotwords() -> list[str]:
    """Seed hotwords for tech / product / AI domain — likely targets in user's content."""
    return [
        "ChatGPT", "Claude", "Cursor", "OpenAI", "Anthropic",
        "MVP", "MRR", "ARR", "SaaS", "B2B", "B2C", "API",
        "Supabase", "Vercel", "Next.js", "TypeScript", "Python", "Swift",
        "AI", "LLM", "RAG", "GPU", "MLX", "HuggingFace",
        "Y Combinator", "PMF", "GTM", "ICP",
    ]

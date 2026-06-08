"""Model presence detection + HuggingFace pre-download.

The mlx-audio / mlx-lm / faster-whisper libraries auto-download lazily on first
call. We do this explicitly up front so a long download doesn't surprise the user
mid-pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download, try_to_load_from_cache

from .config import Settings


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    role: str  # "asr" | "polish" | "asr-fallback"
    approx_size_mb: int


def required_models(settings: Settings) -> list[ModelSpec]:
    asr_repo = (
        settings.asr_qwen3_repo
        if settings.asr_engine == "qwen3"
        else settings.asr_whisper_repo
    )
    return [
        ModelSpec(repo_id=asr_repo, role="asr", approx_size_mb=650),
        ModelSpec(
            repo_id=settings.polish_repo,
            role="polish",
            approx_size_mb=2500,
        ),
    ]


def is_cached(repo_id: str) -> bool:
    """Heuristic: at least one of common weight/config filenames is in the local HF cache."""
    candidates = [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "weights.safetensors",
        "model.bin",  # CTranslate2 (faster-whisper)
        "vocabulary.json",  # CTranslate2 tokenizer
    ]
    for fn in candidates:
        hit = try_to_load_from_cache(repo_id=repo_id, filename=fn)
        if hit is not None and hit is not _Sentinel:
            return True
    return False


def cache_dir_for(repo_id: str) -> Path:
    """Compute the local cache directory path for a repo_id (may not exist)."""
    safe = repo_id.replace("/", "--")
    return Path.home() / ".cache" / "huggingface" / "hub" / f"models--{safe}"


class _Sentinel:
    pass


def download_model(repo_id: str, *, progress: bool = True) -> Path:
    """Force-download a model into the local HF cache. Returns the snapshot dir."""
    return Path(
        snapshot_download(
            repo_id=repo_id,
            ignore_patterns=[
                ".gitattributes",
                "*.mp4",
                "*.mov",
                "*.png",
                "*.jpg",
                "*.jpeg",
                "*.gif",
            ],
        )
    )


def missing_models(settings: Settings) -> list[ModelSpec]:
    return [m for m in required_models(settings) if not is_cached(m.repo_id)]

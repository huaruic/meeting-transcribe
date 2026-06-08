"""Polish prompt regression tests.

Locks in the v0.1.0 polish prompt's three behaviors that were demonstrated to
work on real-world ASR errors:

1. Restoring transliterated English names (莫拉基 → Lucky) even when not in the
   hotword glossary
2. Correcting obviously misheard Chinese idioms (物缘万里 → 不远万里)
3. Enforcing half-width spaces around English/digits embedded in Chinese text

Each test runs the REAL Qwen3-4B-Instruct model. They are marked slow so they
opt in via `pytest -m slow`.
"""

from __future__ import annotations

import pytest

from meeting_transcribe.config import Settings
from meeting_transcribe.providers.polish import llm_polish


@pytest.mark.slow
def test_polish_restores_transliterated_english_pet_name():
    settings = Settings()
    raw = "天津的叔叔为了莫拉基开车过来。莫拉基爱心又帅气。"
    polished = llm_polish(
        raw,
        model_repo=settings.polish_repo,
        hotwords=[],  # explicitly empty to verify the "even without hotword" rule
        max_tokens=512,
        temperature=settings.polish_temperature,
        top_p=settings.polish_top_p,
    )
    assert "Lucky" in polished, f"polish did not restore 莫拉基→Lucky: {polished!r}"
    assert "莫拉基" not in polished, f"polish kept transliteration: {polished!r}"


@pytest.mark.slow
def test_polish_fixes_misheard_chinese_idiom():
    settings = Settings()
    raw = "他物缘万里赶来看望老朋友，真不容易。"
    polished = llm_polish(
        raw,
        model_repo=settings.polish_repo,
        hotwords=[],
        max_tokens=512,
        temperature=settings.polish_temperature,
        top_p=settings.polish_top_p,
    )
    assert "不远万里" in polished, f"polish did not fix idiom: {polished!r}"
    assert "物缘万里" not in polished, f"polish kept idiom error: {polished!r}"


@pytest.mark.slow
def test_polish_inserts_cjk_latin_spacing():
    settings = Settings()
    # Use a case where both English tokens are wedged between Chinese characters,
    # so the spacing rule unambiguously applies on both sides.
    raw = "我用ChatGPT写代码，叫Lucky的猫在旁边看。"
    polished = llm_polish(
        raw,
        model_repo=settings.polish_repo,
        hotwords=["ChatGPT"],
        max_tokens=512,
        temperature=settings.polish_temperature,
        top_p=settings.polish_top_p,
    )
    # Both English tokens are between Chinese characters; both must have a
    # half-width space on each side.
    assert " ChatGPT " in polished, f"no spaces around ChatGPT: {polished!r}"
    assert " Lucky " in polished, f"no spaces around Lucky: {polished!r}"


@pytest.mark.slow
def test_polish_preserves_normal_chinese():
    """Regression: polish should not paraphrase or summarize plain Chinese."""
    settings = Settings()
    raw = "今天天气很好，我们去公园散步。"
    polished = llm_polish(
        raw,
        model_repo=settings.polish_repo,
        hotwords=[],
        max_tokens=512,
        temperature=settings.polish_temperature,
        top_p=settings.polish_top_p,
    )
    # The polished version may add punctuation but should preserve all content words.
    for tok in ("今天", "天气", "公园", "散步"):
        assert tok in polished, f"content word {tok!r} lost: {polished!r}"

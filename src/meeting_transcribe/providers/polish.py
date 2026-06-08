"""Polish via mlx-lm Qwen3-4B-Instruct (real model). Rule-based fallback for failures.

The LLM receives transcript TEXT only. No audio reaches this layer.
"""

from __future__ import annotations

import re

SYSTEM_PROMPT_TEMPLATE = """You are a Chinese transcript editor. The raw transcript comes from speech recognition (ASR) and commonly contains:
- Missing punctuation and oral fillers
- English names, brands, products, or technical terms that were transliterated into Chinese characters (e.g. 莫拉基 ← Lucky, 查特GPT ← ChatGPT, 推特 ← Twitter)
- Misheard Chinese idioms / fixed phrases (e.g. 物缘万里 ← 不远万里, 千里挑挑 ← 千里迢迢)
- Missing half-width spaces between Chinese characters and English/digits

Rules (apply ALL of them):

1. PUNCTUATION — add full-width Chinese punctuation (，。！？；："") where the sentence needs it.

2. CJK-LATIN SPACING (MANDATORY) — ALWAYS put exactly one half-width space between a Chinese character and an adjacent Latin letter or digit. This rule is non-negotiable.
   Examples:
   - "我用ChatGPT" → "我用 ChatGPT"
   - "看Lucky玩" → "看 Lucky 玩"
   - "iPhone的功能" → "iPhone 的功能"

3. RESTORE ENGLISH TERMS — if a Chinese character cluster looks like a phonetic transliteration of an English name, brand, product, or technical term, restore the original English. This applies even when the term is NOT in the glossary below — use context to decide.
   Examples:
   - "天津的叔叔为了莫拉基开车过来" → "天津的叔叔为了 Lucky 开车过来" (pet name context)
   - "用查特GPT写代码" → "用 ChatGPT 写代码"
   - "发推特" → "发 Twitter" or "发推特"（only restore when context clearly suggests a foreign brand）
   Only restore when you are reasonably confident — leave ambiguous cases alone.

4. CORRECT MISHEARD CHINESE IDIOMS / FIXED PHRASES — common 4-character idioms (成语) or proverbs that came out mangled should be restored to the obviously intended form.
   Examples:
   - "物缘万里开车过来" → "不远万里开车过来"
   - "千里挑挑赶来" → "千里迢迢赶来"
   - "马马虎虎" stays as-is (already correct)
   Only correct when the intended idiom is unambiguous from context.

5. PRESERVE ORAL TONE — keep the speaker's natural language otherwise. Do NOT paraphrase, do NOT summarize, do NOT add information that is not in the source. If you are unsure whether something is an ASR error or the speaker's actual word choice, LEAVE IT ALONE.

6. OUTPUT — plain text only. No markdown, no commentary, no prefix like "Output:" or "清理后:". Return only the cleaned transcript.

Glossary (always preserve these terms verbatim in their listed form):
{hotwords}
"""


class PolishError(RuntimeError):
    pass


# ---------- rule-based fallback ----------------------------------------------

_FILLERS = ("嗯", "呃", "啊", "唉", "那个那个", "就是说就是", "就是就是")
_RUN_SPACE = re.compile(r" +")


def rule_clean(text: str) -> str:
    """Deterministic light cleanup. Used when LLM unavailable or --no-polish."""
    if not text:
        return text
    out = text
    for filler in _FILLERS:
        out = out.replace(filler, "")
    # CJK ↔ Latin/digit spacing
    out = re.sub(r"([一-鿿])([A-Za-z0-9])", r"\1 \2", out)
    out = re.sub(r"([A-Za-z0-9])([一-鿿])", r"\1 \2", out)
    # Replace ASCII punctuation following CJK with full-width equivalents.
    out = re.sub(r"([一-鿿])\?", r"\1？", out)
    out = re.sub(r"([一-鿿])!", r"\1！", out)
    out = re.sub(r"([一-鿿]),", r"\1，", out)
    out = re.sub(r"([一-鿿])\.", r"\1。", out)
    out = re.sub(r"([一-鿿]):", r"\1：", out)
    out = re.sub(r"([一-鿿]);", r"\1；", out)
    # Collapse runs of spaces.
    out = _RUN_SPACE.sub(" ", out).strip()
    return out


# ---------- LLM polish via mlx-lm --------------------------------------------


def _build_messages(text: str, hotwords: list[str]) -> list[dict]:
    hot_block = "\n".join(f"- {w}" for w in hotwords) if hotwords else "(none)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(hotwords=hot_block)},
        {"role": "user", "content": text},
    ]


def _strip_markers(text: str) -> str:
    """Drop common leading markers the model may produce despite the instruction."""
    s = text.strip()
    for marker in ("Output:", "Cleaned:", "清理后:", "输出:", "Polished:", "润色后:"):
        if s.lower().startswith(marker.lower()):
            s = s[len(marker):].lstrip(" :：\n")
    return s.strip()


def llm_polish(
    text: str,
    *,
    model_repo: str,
    hotwords: list[str],
    max_tokens: int = 8192,
    temperature: float = 0.2,
    top_p: float = 0.8,
    verbose: bool = False,
) -> str:
    """Run a single-shot polish through Qwen3-4B-Instruct via mlx-lm.

    Raises PolishError on any failure so callers can fall back to rule_clean.
    """
    if not text.strip():
        return text
    try:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as e:
        raise PolishError(f"mlx-lm not installed or import failed: {e}") from e

    try:
        model, tokenizer = load(model_repo)
    except Exception as e:
        raise PolishError(f"failed to load polish model {model_repo!r}: {e}") from e

    messages = _build_messages(text, hotwords)
    try:
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    except Exception as e:
        raise PolishError(f"failed to render chat template: {e}") from e

    try:
        sampler = make_sampler(temp=temperature, top_p=top_p)
    except TypeError:
        sampler = make_sampler(temperature, top_p)
    except Exception as e:
        raise PolishError(f"failed to build sampler: {e}") from e

    try:
        out = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=verbose,
        )
    except Exception as e:
        raise PolishError(f"polish generation failed: {e}") from e

    return _strip_markers(out)

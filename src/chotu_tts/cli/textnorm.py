from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_VI_VOICES = frozenset(
    {
        "diem_trinh",
        "hung_thinh",
        "mai_linh",
        "mai_loan",
        "manh_dung",
        "my_yen",
        "ngoc_huyen",
        "phat_tai",
        "thanh_dat",
        "thuc_trinh",
        "tuan_ngoc",
        "storyvert",
        "duc_an",
        "duc_duy",
    }
)


def is_british_voice(voice: str) -> bool:
    # HF convention: bf_* / bm_* are British voices.
    return voice.startswith(("bf_", "bm_"))


def is_vietnamese_voice(voice: str) -> bool:
    """Return True if the voice name indicates Vietnamese (vi_* or Kokoro-Vi voice)."""
    v = (voice or "").strip().lower()
    if not v:
        return False
    if v.startswith("vi_") or v == "vi":
        return True
    return v in _VI_VOICES or any(v.startswith(f"{name}_") for name in _VI_VOICES)


@lru_cache(maxsize=2)
def _get_g2p(british: bool):
    try:
        from misaki import en  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Text-to-phoneme dependency missing. Install with `pip install chotu-tts[onnx]` "
            "(or add misaki[en])."
        ) from e
    return en.G2P(trf=False, british=british)


def _phonemize_vi(text: str) -> str:
    try:
        from vig2p import phonemize_text  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Vietnamese G2P dependency missing. Install with `pip install vig2p` "
            "(https://github.com/18200245/vig2p)."
        ) from e
    return str(phonemize_text(text))


def load_vocab(vocab_path: str | Path) -> dict[str, int]:
    """Load a flat vocab.json or extract the 'vocab' table from a Kokoro config.json."""
    data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("vocab"), dict):
        return {str(k): int(v) for k, v in data["vocab"].items()}
    return {str(k): int(v) for k, v in data.items()}


def text_to_phoneme_ids(
    text: str,
    vocab_path: str | Path,
    voice: str,
    *,
    lang: str | None = None,
) -> list[int]:
    """Convert text to Chotu v0.3 phoneme IDs (BOS + phonemes + EOS)."""
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")

    vocab = load_vocab(vocab_path)
    use_vi = (lang or "").strip().lower() == "vi" or (
        lang is None and is_vietnamese_voice(voice)
    )
    if use_vi:
        ipa = _phonemize_vi(text)
    else:
        g2p = _get_g2p(is_british_voice(voice))
        ipa, _ = g2p(text)

    ids: list[int] = [0]  # BOS
    for ch in ipa:
        if ch in vocab:
            ids.append(int(vocab[ch]))
    ids.append(0)  # EOS

    if len(ids) <= 2:
        raise ValueError(
            "No phonemes were produced for the input text. "
            "Check the text language/content and vocab.json."
        )
    return ids

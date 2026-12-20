"""Feed an LLM token stream into Chotu-TTS and yield audio chunks.

This is sentence-level duplex: text is synthesized as soon as a sentence is
complete, while the token generator keeps producing the next one. True
token-level duplex needs the raw ONNX graph (see the HF model card).

Run: python examples/llm_duplex.py
"""

import wave
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

FAKE_REPLY = (
    "Small models run anywhere. They fit on a single CPU core. "
    "That makes real-time speech possible on cheap hardware!"
)


def fake_llm_tokens() -> Iterator[str]:
    """Stand-in for a real LLM token stream."""
    for word in FAKE_REPLY.split(" "):
        yield word + " "


def stream_llm_to_audio(
    tokens: Iterable[str], tts: OnnxBackend, voice_path: str | Path, voice: str = "af_heart"
) -> Iterator[np.ndarray]:
    buf = ""
    for token in tokens:
        buf += token
        if token.endswith((".", "!", "?", "\n")):
            yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)
            buf = ""
    if buf.strip():
        yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),
        vocab_path=get_vocab_path(),
    )
    voice_path = get_voice_path("af_heart")

    chunks = list(stream_llm_to_audio(fake_llm_tokens(), tts, voice_path))
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open("duplex.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes(pcm.tobytes())
    print(f"wrote duplex.wav ({audio.size / tts.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()

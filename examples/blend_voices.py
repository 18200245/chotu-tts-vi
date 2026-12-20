"""Blend two voices by linear interpolation and synthesize with the result.

Run: python examples/blend_voices.py
"""

import wave
from pathlib import Path

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
from chotu_tts.cli.voices import blend_voices


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),
        vocab_path=get_vocab_path(),
    )

    blended = blend_voices(
        [get_voice_path("af_heart"), get_voice_path("am_michael")],
        weights=[0.5, 0.5],
    )
    blend_path = Path("blend.bin")
    blended.tofile(str(blend_path))

    # `voice` only selects the G2P accent; the timbre comes from blend.bin.
    audio = tts.synthesize("A blended voice.", voice="af_heart", voice_path=blend_path)

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open("blend.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes(pcm.tobytes())
    print(f"wrote blend.wav ({audio.size / tts.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()

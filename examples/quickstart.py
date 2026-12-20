"""Synthesize one sentence to a WAV file with the ONNX backend.

Run: python examples/quickstart.py
"""

import wave

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
        vocab_path=get_vocab_path(),
    )
    voice_path = get_voice_path("af_heart")  # bf_* / bm_* switch G2P to British

    # Full waveform: float32 mono, 24 kHz, range [-1, 1].
    audio = tts.synthesize("Hello from Chotu-TTS!", voice="af_heart", voice_path=voice_path)

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open("hello.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes(pcm.tobytes())

    print(f"wrote hello.wav ({audio.size / tts.sample_rate:.2f}s @ {tts.sample_rate} Hz)")


if __name__ == "__main__":
    main()

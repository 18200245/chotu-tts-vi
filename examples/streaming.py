"""Stream audio chunks as they are generated.

Plays through the speakers when sounddevice has an output device, otherwise
falls back to writing stream.wav.

Run: python examples/streaming.py
"""

import wave

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

TEXT = "Streaming works out of the box with Chotu-TTS."


def _save_wav(path: str, chunks: list[np.ndarray], sample_rate: int) -> None:
    audio = np.concatenate([c for c in chunks if c.size]) if chunks else np.zeros(0, np.float32)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {path} ({audio.size / sample_rate:.2f}s)")


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),
        vocab_path=get_vocab_path(),
    )
    voice_path = get_voice_path("af_heart")
    chunks = tts.stream(TEXT, voice="af_heart", voice_path=voice_path)

    try:
        import sounddevice as sd
    except Exception:
        sd = None

    collected: list[np.ndarray] = []
    if sd is not None:
        try:
            with sd.OutputStream(samplerate=tts.sample_rate, channels=1, dtype="float32") as out:
                for chunk in chunks:
                    collected.append(chunk)
                    out.write(np.asarray(chunk, dtype=np.float32).reshape(-1, 1))
            print("played through speakers")
            return
        except Exception as exc:
            print(f"playback unavailable ({exc}); writing WAV instead")

    # Collect whatever is left (all of it when sounddevice is missing).
    collected.extend(chunks)
    _save_wav("stream.wav", collected, tts.sample_rate)


if __name__ == "__main__":
    main()

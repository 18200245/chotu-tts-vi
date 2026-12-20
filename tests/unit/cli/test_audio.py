from __future__ import annotations

import wave

import numpy as np
import pytest

from chotu_tts.cli.audio import save_wav
from chotu_tts.cli._cli import _stream_chunks


def test_save_wav_roundtrip(tmp_path, fake_wav):
    p = save_wav(tmp_path / "a.wav", fake_wav, 24000)
    with wave.open(str(p), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == len(fake_wav)


def test_save_wav_clips(tmp_path):
    loud = np.array([2.0, -2.0, 0.5], dtype=np.float32)
    p = save_wav(tmp_path / "loud.wav", loud, 24000)
    with wave.open(str(p), "rb") as wf:
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert data.max() <= 32767
    assert data.min() >= -32767


def test_stream_chunks_empty_raises():
    with pytest.raises(RuntimeError):
        _stream_chunks(iter([]), None, 24000)


def test_stream_chunks_saves(tmp_path, fake_wav):
    out = tmp_path / "s.wav"
    _stream_chunks(iter([fake_wav[:1000], np.zeros(0, dtype=np.float32), fake_wav[1000:]]), str(out), 24000)
    assert out.exists()


def test_play_audio_no_backend_raises(monkeypatch, fake_wav):
    import sys

    import chotu_tts.cli.audio as audio_mod

    # Force sounddevice import to fail and disable system players.
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setattr(audio_mod, "_play_with_system_command", lambda path: False)

    with pytest.raises(RuntimeError, match="No audio playback backend"):
        audio_mod.play_audio(fake_wav, 24000)

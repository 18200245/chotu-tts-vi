from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _play_with_system_command(path: Path) -> bool:
    if shutil.which("ffplay"):
        r = subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", str(path)])
        if r.returncode == 0:
            return True
    if sys.platform.startswith("win"):
        # winsound is stdlib on Windows.
        try:
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME)
            return True
        except Exception:
            pass
        # PowerShell fallback (single quotes escaped for PowerShell).
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            safe = str(path).replace("'", "''")
            cmd = [
                ps,
                "-NoProfile",
                "-Command",
                f"(New-Object Media.SoundPlayer '{safe}').PlaySync()",
            ]
            if subprocess.run(cmd).returncode == 0:
                return True
    if shutil.which("aplay"):
        if subprocess.run(["aplay", str(path)]).returncode == 0:
            return True
    if shutil.which("paplay"):
        if subprocess.run(["paplay", str(path)]).returncode == 0:
            return True
    if sys.platform == "darwin" and shutil.which("afplay"):
        if subprocess.run(["afplay", str(path)]).returncode == 0:
            return True
    return False


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Play audio using the best available backend."""
    # 1) sounddevice (best for in-memory playback)
    try:
        import sounddevice as sd  # type: ignore

        sd.play(np.asarray(audio, dtype=np.float32), sample_rate)
        sd.wait()
        return
    except Exception:
        pass

    # 2) system player via temp wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        save_wav(tmp_path, audio, sample_rate)
        if _play_with_system_command(tmp_path):
            return
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    raise RuntimeError(
        "No audio playback backend available. Install with `pip install chotu-tts[play]` "
        "or pass --out <file.wav>."
    )

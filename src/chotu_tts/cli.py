from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .audio import play_audio, save_wav
from .config import DEFAULT_VOICE, ONNX_FILES, SAMPLE_RATE, VERSION, VOICES
from .hub import get_onnx_model_path, get_pt_model_path, get_vocab_path, get_voice_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chotu-tts", description="Chotu-TTS v0.3 CLI")
    p.add_argument("--version", action="version", version=f"chotu-tts {__version__} ({VERSION})")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("text", help="Text to synthesize")
        sp.add_argument("--voice", default=DEFAULT_VOICE, help=f"Voice name (default: {DEFAULT_VOICE})")
        sp.add_argument("--model-version", default="v0.3", help="Model version (default: v0.3, hardcoded)")
        sp.add_argument("--backend", choices=["auto", "onnx", "pt"], default="auto")
        sp.add_argument("--onnx-model", choices=sorted(ONNX_FILES), default="int8_mm", help="ONNX build to use")
        sp.add_argument("--out", default=None, help="Output WAV path. If omitted, plays audio.")
        sp.add_argument("--device", default="cpu", help="Device for torch backend (cpu/cuda)")

    synth = sub.add_parser("synth", help="Synthesize text to audio")
    add_common(synth)

    stream = sub.add_parser("stream", help="Stream synthesized audio")
    add_common(stream)

    sub.add_parser("voices", help="List available v0.3 voices")
    sub.add_parser("models", help="List available v0.3 model builds")
    return p


def _pick_backend(name: str) -> str:
    if name != "auto":
        return name
    # Prefer ONNX for portability/speed; fall back to torch.
    try:
        import onnxruntime  # noqa: F401

        return "onnx"
    except Exception:
        try:
            import torch  # noqa: F401

            return "pt"
        except Exception:
            raise RuntimeError(
                "No backend available. Install `chotu-tts[onnx]` or `chotu-tts[torch]`."
            )


def _load_backend(args: argparse.Namespace):
    backend = _pick_backend(args.backend)
    vocab_path = get_vocab_path()
    if backend == "onnx":
        from .backends.onnx_backend import OnnxBackend

        model_path = get_onnx_model_path(args.onnx_model)
        return backend, OnnxBackend(model_path=model_path, vocab_path=vocab_path, sample_rate=SAMPLE_RATE)
    if backend == "pt":
        from .backends.torch_backend import TorchBackend

        model_path = get_pt_model_path()
        return backend, TorchBackend(model_path=str(model_path), device=args.device, sample_rate=SAMPLE_RATE)
    raise ValueError(f"Unknown backend: {backend}")


def _emit(audio: np.ndarray, out: str | None) -> None:
    if out:
        path = save_wav(out, audio, SAMPLE_RATE)
        print(str(path))
    else:
        play_audio(audio, SAMPLE_RATE)


def _stream_chunks(chunks, out: str | None) -> None:
    # Materialize once so fallbacks don't consume an exhausted generator.
    chunk_list = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
    chunk_list = [c for c in chunk_list if c.size]
    if not chunk_list:
        raise RuntimeError("No audio chunks were generated.")

    # For --out, save (simple/reliable).
    if out:
        audio = np.concatenate(chunk_list).astype(np.float32)
        path = save_wav(out, audio, SAMPLE_RATE)
        print(str(path))
        return

    # Incremental playback via sounddevice if available; fallback to collect+play.
    try:
        import sounddevice as sd  # type: ignore

        with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
            for chunk in chunk_list:
                stream.write(chunk.reshape(-1, 1))
        return
    except Exception:
        pass

    audio = np.concatenate(chunk_list).astype(np.float32)
    play_audio(audio, SAMPLE_RATE)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "voices":
        for v in VOICES:
            mark = " (default)" if v == DEFAULT_VOICE else ""
            print(f"{v}{mark}")
        return 0

    if args.command == "models":
        print(f"version: {VERSION} (default)")
        print("onnx:")
        for k, v in ONNX_FILES.items():
            print(f"  {k}: {v}")
        print("pt:")
        print("  chotu_tts_v0_3.pt")
        return 0

    if args.model_version != "v0.3":
        print(f"[warn] Only v0.3 is supported for now; using v0.3 (requested: {args.model_version})", file=sys.stderr)

    backend_name, backend = _load_backend(args)
    voice_path = get_voice_path(args.voice)
    print(f"[chotu-tts] version={VERSION} backend={backend_name} voice={args.voice}", file=sys.stderr)

    if args.command == "synth":
        audio = backend.synthesize(args.text, args.voice, voice_path=str(voice_path))
        _emit(audio, args.out)
        return 0

    if args.command == "stream":
        chunks = backend.stream(args.text, args.voice, voice_path=str(voice_path))
        _stream_chunks(chunks, args.out)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2

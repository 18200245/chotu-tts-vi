from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from typing import Iterable, Iterator

import numpy as np

from . import __version__
from .audio import play_audio, save_wav
from .config import DEFAULT_PT_FILE, DEFAULT_VOICE, ONNX_FILES, SAMPLE_RATE, VERSION, VOICES
from .hub import get_onnx_model_path, get_pt_model_path, get_vocab_path, get_voice_path

LOG_MODES = ("quiet", "default", "verbose")


class RunStats:
    """Measures TTFA, total generation time, RTF and audio duration for a run."""

    def __init__(self, mode: str = "default", sample_rate: int = SAMPLE_RATE, label: str = ""):
        if mode not in LOG_MODES:
            raise ValueError(f"Unknown log mode: {mode}. Options: {LOG_MODES}")
        self.mode = mode
        self.sample_rate = int(sample_rate)
        self.label = label
        self.t_start = 0.0
        self.ttfa_s: float | None = None
        self.last_ts: float | None = None
        self.total_s: float = 0.0
        self.audio_s: float = 0.0
        self.n_samples: int = 0
        self.n_chunks: int = 0

    def wrap(self, chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Measure generation in a producer thread.

        Chunks are timestamped when the model *produces* them, not when the
        consumer (e.g. blocking playback) drains them, so RTF stays honest
        even when audio is played in real time.
        """
        self.t_start = time.perf_counter()
        q: queue.Queue = queue.Queue(maxsize=4)
        done = object()

        def producer() -> None:
            try:
                for chunk in chunks:
                    q.put((np.asarray(chunk, dtype=np.float32).reshape(-1), time.perf_counter()))
            except BaseException as e:  # forward errors to the consumer
                q.put((e, None))
            q.put((done, None))

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()

        while True:
            item, ts = q.get()
            if item is done:
                break
            if isinstance(item, BaseException):
                raise item
            c = item
            if c.size == 0:
                continue
            if self.ttfa_s is None:
                self.ttfa_s = ts - self.t_start
            self.last_ts = ts
            self.n_chunks += 1
            self.n_samples += c.size
            if self.mode == "verbose":
                audio_s = self.n_samples / self.sample_rate
                elapsed = ts - self.t_start
                print(
                    f"[chunk {self.n_chunks:03d}] {c.size:6d} samples | "
                    f"elapsed={elapsed * 1000:8.1f} ms | audio={audio_s:6.2f} s",
                    file=sys.stderr,
                )
            yield c
        thread.join(timeout=1.0)
        self.total_s = (self.last_ts - self.t_start) if self.last_ts is not None else 0.0
        self.audio_s = self.n_samples / self.sample_rate

    @property
    def rtf(self) -> float:
        return self.total_s / self.audio_s if self.audio_s > 0 else 0.0

    def report(self) -> None:
        if self.mode == "quiet":
            return
        rtfa = self.ttfa_s if self.ttfa_s is not None else self.total_s
        rtf = self.rtf
        speed = f" ({1.0 / rtf:.1f}x RT)" if rtf > 0 else ""
        tag = f"[stats:{self.label}] " if self.label else "[stats] "
        print(
            f"{tag}ttfa={rtfa * 1000:.2f} ms | total={self.total_s:.2f} s | "
            f"audio={self.audio_s:.2f} s | rtf={rtf:.4f}{speed}",
            file=sys.stderr,
        )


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
        sp.add_argument(
            "--device",
            choices=["auto", "cpu", "cuda", "mps"],
            default="auto",
            help="Device for torch backend (auto/cpu/cuda/mps; auto picks cuda, then mps, else cpu)",
        )
        sp.add_argument(
            "--threads",
            type=int,
            default=1,
            help="CPU thread count for torch backend (default: 1 on CPU)",
        )
        sp.add_argument(
            "--log",
            choices=LOG_MODES,
            default="default",
            help="Log mode: quiet | default (stats at end) | verbose (per-chunk stats)",
        )

    synth = sub.add_parser("synth", help="Synthesize text to audio")
    add_common(synth)

    stream = sub.add_parser("stream", help="Stream synthesized audio")
    add_common(stream)

    sub.add_parser("voices", help="List available v0.3 voices")
    sub.add_parser("models", help="List available v0.3 model builds")
    return p


def _pick_backend(name: str, device: str = "auto") -> str:
    if name != "auto":
        return name
    # Auto: the PyTorch backend is the only one that can use CUDA/MPS, so prefer
    # it when a GPU is requested/available. Otherwise prefer ONNX, then fall back to PT.
    if _resolve_device(device) in ("cuda", "mps"):
        return "pt"
    try:
        import onnxruntime  # noqa: F401

        return "onnx"
    except Exception:
        pass
    try:
        import torch  # noqa: F401

        return "pt"
    except Exception:
        raise RuntimeError(
            "No inference backend available. Install `chotu-tts[onnx]` or `chotu-tts[torch]`."
        )


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _load_backend(args: argparse.Namespace):
    backend = _pick_backend(args.backend, args.device)
    vocab_path = get_vocab_path()
    if backend == "onnx":
        from chotu_tts.inference.onnx import OnnxBackend

        model_path = get_onnx_model_path(args.onnx_model)
        return backend, OnnxBackend(model_path=model_path, vocab_path=vocab_path, sample_rate=SAMPLE_RATE)
    if backend == "pt":
        from chotu_tts.inference.torch import TorchBackend

        model_path = get_pt_model_path()
        device = _resolve_device(args.device)
        return backend, TorchBackend(
            model_path=str(model_path),
            device=device,
            sample_rate=SAMPLE_RATE,
            num_threads=args.threads,
        )
    raise ValueError(f"Unknown backend: {backend}")


def _validate_voice(voice: str) -> None:
    if voice not in VOICES:
        raise SystemExit(
            f"Unknown voice: {voice!r}. Available: {', '.join(VOICES)} (default: {DEFAULT_VOICE})"
        )


def _emit(audio: np.ndarray, out: str | None, sample_rate: int) -> None:
    if out:
        path = save_wav(out, audio, sample_rate)
        print(str(path))
    else:
        play_audio(audio, sample_rate)


def _stream_chunks(chunks: Iterable[np.ndarray], out: str | None, sample_rate: int) -> None:
    if out:
        chunk_list = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
        chunk_list = [c for c in chunk_list if c.size]
        if not chunk_list:
            raise RuntimeError("No audio chunks were generated.")
        save_path = save_wav(out, np.concatenate(chunk_list).astype(np.float32), sample_rate)
        print(str(save_path))
        return

    # Incremental playback when sounddevice is available.
    try:
        import sounddevice as sd  # type: ignore
    except Exception:
        sd = None

    if sd is not None:
        played = False
        try:
            with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
                for chunk in chunks:
                    c = np.asarray(chunk, dtype=np.float32).reshape(-1, 1)
                    if c.size:
                        stream.write(c)
                        played = True
            if played:
                return
        except Exception as e:
            if played:
                raise RuntimeError(f"Playback failed mid-stream: {e}") from e

    # Fallback: collect then play.
    parts = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
    parts = [p for p in parts if p.size]
    if not parts:
        raise RuntimeError("No audio chunks were generated.")
    play_audio(np.concatenate(parts).astype(np.float32), sample_rate)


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
        print(f"  {DEFAULT_PT_FILE}")
        return 0

    if args.model_version != "v0.3":
        print(f"[warn] Only v0.3 is supported for now; using v0.3 (requested: {args.model_version})", file=sys.stderr)

    _validate_voice(args.voice)
    backend_name, backend = _load_backend(args)
    voice_path = get_voice_path(args.voice)
    if args.log != "quiet":
        print(f"[chotu-tts] version={VERSION} backend={backend_name} voice={args.voice}", file=sys.stderr)

    # Warm up G2P/spacy once so stats measure TTS generation, not one-time setup.
    from .textnorm import text_to_phoneme_ids

    text_to_phoneme_ids(args.text, get_vocab_path(), args.voice)

    stats = RunStats(mode=args.log, sample_rate=getattr(backend, "sample_rate", SAMPLE_RATE), label=args.command)

    if args.command == "synth":
        # Run inside the measured generator so TTFA/total cover the actual synthesis.
        def _synth() -> Iterator[np.ndarray]:
            yield backend.synthesize(args.text, args.voice, voice_path=str(voice_path))

        out_chunks = list(stats.wrap(_synth()))
        stats.report()
        _emit(np.concatenate(out_chunks), args.out, stats.sample_rate)
        return 0

    if args.command == "stream":
        chunks = backend.stream(args.text, args.voice, voice_path=str(voice_path))
        measured = stats.wrap(chunks)
        try:
            _stream_chunks(measured, args.out, stats.sample_rate)
        finally:
            stats.report()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2

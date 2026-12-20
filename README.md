# Chotu-TTS

Ultra-small, fast, streaming text-to-speech built for CPU and edge devices.

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-Chotu--TTS--v0.3-yellow)](https://huggingface.co/KingNish/Chotu-TTS-v0.3)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Space-Live%20Demo-blue)](https://huggingface.co/spaces/KingNish/Chotu-TTS)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

## Highlights (v0.3)

- **~0.95 MB** (~800K params) — runs locally on CPU or in the browser
- **125x+ realtime** on CPU with **~5 ms TTFA** streaming latency (lookahead phonemes)
- **8 built-in English voices** (US + UK)
- **Weight-tied Transformer predictor** + **ConvNeXt source-filter vocoder**
- **ONNX + PyTorch** inference with auto-download from Hugging Face Hub

Try it right now in the [live browser demo](https://huggingface.co/spaces/KingNish/Chotu-TTS).

- **Weights:** [huggingface.co/KingNish/Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3)
- **Code:** [github.com/KingNish24/chotu-tts](https://github.com/KingNish24/chotu-tts)
- **License:** Apache-2.0

## Install

```bash
# ONNX backend (recommended for CPU/edge)
pip install "chotu-tts[onnx]"

# PyTorch backend
pip install "chotu-tts[torch]"

# Or with uv
uv pip install "chotu-tts[onnx]"
```

From source (before a PyPI release):

```bash
pip install "chotu-tts[onnx] @ git+https://github.com/KingNish24/chotu-tts.git"
```

## CLI Quickstart

```bash
# List available voices and model variants
chotu-tts voices
chotu-tts models

# Synthesize to a WAV file (default voice: af_bella, default ONNX: int8_mm)
chotu-tts synth "Hello world" --backend onnx --out hello.wav

# Stream audio directly to your speakers (omit --out)
chotu-tts stream "Hello world" --backend onnx

# Choose a quantized model and voice
chotu-tts synth "Hello world" --backend onnx --onnx-model int8_all --voice af_heart --out heart.wav

# PyTorch backend
chotu-tts synth "Hello world" --backend pt --out hello_pt.wav
```

### CLI Options

```text
chotu-tts synth  "text" [--voice af_bella] [--model-version v0.3] [--backend auto|onnx|pt]
                        [--onnx-model fp32|int8_mm|int8_all] [--out out.wav]
                        [--device auto|cpu|cuda|mps] [--threads N] [--log quiet|default|verbose]
chotu-tts stream "text" [same options]
chotu-tts voices
chotu-tts models
```

- If `--out` is omitted, audio plays directly through the system audio backend.
- `--log default` prints end-of-run stats (TTFA, total time, duration, RTF, speed); `--log verbose` logs per chunk.

## Python Inference

### ONNX (batch + streaming)

```python
import wave
import numpy as np
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(
    model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
    vocab_path=get_vocab_path(),
)
voice_path = get_voice_path("af_heart")

# Full waveform (float32 mono in [-1, 1], 24 kHz)
audio = tts.synthesize("Hello from Chotu TTS!", voice="af_heart", voice_path=voice_path)

# Streaming chunks
chunks = list(tts.stream("Streaming works out of the box.", voice="af_heart", voice_path=voice_path))
streamed_audio = np.concatenate(chunks)

# Save as 16-bit PCM WAV (stdlib only)
pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("hello.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(tts.sample_rate)
    wf.writeframes(pcm.tobytes())
```

### PyTorch

```python
from chotu_tts import TorchBackend, get_pt_model_path

tts = TorchBackend(model_path=str(get_pt_model_path()), device="cpu")
audio = tts.synthesize("Hello from PyTorch!", voice="af_bella")
```

## Voices (v0.3)

| Voice | Accent | Style |
|---|---|---|
| `af_bella` | US | Female (default) |
| `af_heart` | US | Female |
| `af_nicole` | US | Female |
| `am_adam` | US | Male |
| `am_fenrir` | US | Male |
| `am_michael` | US | Male |
| `bf_emma` | UK | Female |
| `bm_lewis` | UK | Male |

## Data, Training & Scripts

The `chotu-tts` wheel ships **inference only**. Data prep, training, and helper scripts live in this repo:

- **[`data/README.md`](data/README.md)** — Kokoro-TTS dataset generation, alignment, 80 Hz feature extraction, and manifest pipeline.
- **[`training/README.md`](training/README.md)** — 3-stage training recipe (duration → decoder → end-to-end with MPD/MRD + optional WSS/UTMOS), held-out eval, and [`scripts/`](training/README.md#helper-scripts) wrappers.
- **[`examples/README.md`](examples/README.md)** — End-to-end Google Colab GPU notebook and local CPU walkthrough.

## Project Layout

```text
src/chotu_tts/  # pip package (`chotu_tts`):
  __init__.py   # public API (OnnxBackend, TorchBackend, get_*_path)
  cli/          # CLI entrypoint (`chotu_tts.cli:main`), hub downloads, audio, textnorm, voices
  inference/    # Backend interface + ONNX and PyTorch runtimes (batch + streaming)
  models/       # Shared v0.3 model definitions (predictor + ConvNeXt source-filter vocoder)
data/           # Dataset generation, alignment, feature extraction (repo only)
training/       # 3-stage training, discriminators, perceptual losses, eval (repo only)
scripts/        # Convenience shell runners + checkpoint audio sampler (repo only)
examples/       # Colab notebook to train from scratch (repo only)
tests/          # Unit and integration tests
```

## Development

```bash
git clone https://github.com/KingNish24/chotu-tts.git
cd chotu-tts
uv venv .venv
uv pip install -e ".[dev,onnx]"
```

Run tests:

```bash
uv run pytest -q
```

Tests marked `integration` download assets from Hugging Face Hub and run the ONNX model.

## Releasing (PyPI Auto-Deploy)

Pushing a version tag that matches `pyproject.toml` triggers `.github/workflows/publish.yml` to build with `uv` and publish via PyPI Trusted Publishing:

```bash
# After bumping version in pyproject.toml
git tag v0.3.0
git push origin v0.3.0
```

## Credits

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) — synthetic audio and alignment source for the v0.3 dataset.

## Citation

```bibtex
@misc{chotu-tts,
  title        = {Chotu-TTS: Small, Fast, Streaming Text-to-Speech},
  author       = {KingNish},
  year         = {2026},
  howpublished = {\url{https://github.com/KingNish24/chotu-tts}},
  note         = {Model weights: \url{https://huggingface.co/KingNish/Chotu-TTS-v0.3}},
  license      = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).

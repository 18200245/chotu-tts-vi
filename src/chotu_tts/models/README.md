---
license: apache-2.0
language:
  - en
pipeline_tag: text-to-speech
tags:
  - tts
  - text-to-speech
  - streaming
  - onnx
  - pytorch
  - edge-ai
  - cpu
---

# Chotu-TTS v0.3

Ultra-small (~0.95 MB, ~800K params), fast, streaming text-to-speech built for CPU, browser, and edge devices.

- **GitHub (code, CLI, training):** [github.com/KingNish24/chotu-tts](https://github.com/KingNish24/chotu-tts)
- **Live Demo (runs in browser):** [huggingface.co/spaces/KingNish/Chotu-TTS](https://huggingface.co/spaces/KingNish/Chotu-TTS)
- **License:** Apache-2.0

> Ready-to-push Hugging Face model card for `KingNish/Chotu-TTS-v0.3`.

## Highlights

- **Tiny:** ~0.95 MB (~800K parameters)
- **Fast:** 125x+ realtime on standard CPU
- **Low-latency streaming:** ~5 ms TTFA with lookahead phoneme chunking
- **Architecture:** Weight-tied Transformer duration/acoustic predictor + ConvNeXt source-filter vocoder
- **8 built-in English voices:** US + UK accents
- **Formats:** ONNX (`fp32`, `int8_mm`, `int8_all`) and PyTorch (`chotu_tts_v0_3.pt`)

## Quickstart

### Install

```bash
pip install "chotu-tts[onnx]"
# or PyTorch:
pip install "chotu-tts[torch]"
```

### CLI

```bash
chotu-tts voices
chotu-tts synth "Hello world" --backend onnx --out hello.wav
chotu-tts stream "Hello world" --backend onnx
chotu-tts synth "Hello world" --backend onnx --onnx-model int8_all --voice af_heart --out heart.wav
```

### Python (ONNX)

```python
import wave
import numpy as np
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(
    model_path=get_onnx_model_path("int8_mm"),
    vocab_path=get_vocab_path(),
)
voice_path = get_voice_path("af_heart")

# Full synthesis (float32 mono in [-1, 1], 24 kHz)
audio = tts.synthesize("Hello from Chotu TTS!", voice="af_heart", voice_path=voice_path)

# Streaming chunks
streamed = np.concatenate(list(tts.stream("Streaming works too.", voice="af_heart", voice_path=voice_path)))

# Save 16-bit PCM WAV
pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("hello.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(tts.sample_rate)
    wf.writeframes(pcm.tobytes())
```

## Voices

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

## Training & Data

- Dataset audio and token alignments generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).
- Full data pipeline, 3-stage training code, and Colab notebook are on [GitHub](https://github.com/KingNish24/chotu-tts).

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

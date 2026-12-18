# Chotu-TTS

Small, fast, streaming text-to-speech — built for edge/CPU use.

> **Status:** v0.3 — ONNX + PyTorch inference CLI working; data pipeline scripts included.

- **Hugging Face (models/weights):** https://huggingface.co/KingNish/Chotu-TTS-v0.3
- **GitHub (code):** https://github.com/KingNish/chotu-tts
- **License:** Apache-2.0

## What’s in this repo (v0.3)

- `chotu-tts` CLI with `synth` and `stream` subcommands (ONNX + PyTorch backends)
- Auto-download of model/voice assets from Hugging Face (default: v0.3)
- Cross-platform playback when `--out` is not provided
- Data pipeline scripts (text.csv + Kokoro-TTS generation + alignment/manifest; feature extraction contract stub)

> Model weights are hosted on Hugging Face (canonical). This repo contains code only.

## Quickstart

```bash
pip install "chotu-tts[onnx]"
# optional: pip install "chotu-tts[torch]" (PT backend WIP)

# List voices / models
chotu-tts voices
chotu-tts models

# Synthesize to file (default voice: af_bella, default ONNX: int8_mm)
chotu-tts synth "Hello world" --backend onnx --out hello.wav

# Stream (plays directly when --out is omitted)
chotu-tts stream "Hello world" --backend onnx

# Choose model/voice
chotu-tts synth "Hello world" --backend onnx --onnx-model int8_all --voice af_heart --out heart.wav

# PyTorch backend (loads chotu_tts_v0_3.pt from Hugging Face)
pip install "chotu-tts[torch]"
chotu-tts synth "Hello world" --backend pt --out hello_pt.wav
```

## CLI

```text
chotu-tts synth  "text" [--voice af_bella] [--model-version v0.3] [--backend auto|onnx|pt]
                        [--onnx-model fp32|int8_mm|int8_all] [--out out.wav] [--device cpu]
                        [--log quiet|default|verbose]
chotu-tts stream "text" [same options]
chotu-tts voices
chotu-tts models
```

- Default voice: `af_bella`
- Default model version: `v0.3` (hardcoded for now)
- If `--out` is omitted, audio is played directly (best available system audio backend).
- `--log` prints run stats at the end (`default`) or per-chunk stats (`verbose`):
  TTFA, total generation time, audio duration, RTF and real-time speed. Example:
  `[stats:stream] ttfa=24.14 ms | total=0.11 s | audio=2.55 s | rtf=0.0420 (23.8x RT)`

## Voices (v0.3)

`af_heart`, `am_fenrir`, `am_michael`, `af_bella` (default), `am_adam`, `bf_emma`, `bm_lewis`, `af_nicole`

## Data pipeline (v0.3)

The v0.3 dataset was prepared using text + Kokoro-TTS-generated audio. Duration/alignment information was extracted from Kokoro outputs.

Scripts in `scripts/data/`:

- `generate_kokoro_dataset.py` — generate audio + metadata from text using Kokoro TTS
- `align_kokoro_durations.py` — build/align durations from Kokoro outputs
- `extract_features.py` — extract acoustic features
- `build_manifest.py` — build train-ready manifest
- `run_pipeline.py` — orchestrate the pipeline end-to-end

See [`scripts/data/README.md`](scripts/data/README.md).

## Project layout

```text
src/chotu_tts/      # pip package (CLI, backends, streaming, HF hub)
scripts/data/       # dataset/data-pipeline scripts
assets/             # small repo assets
```

## Development

```bash
git clone https://github.com/KingNish/chotu-tts
cd chotu-tts
uv venv .venv
uv pip install -e ".[dev,onnx]" --python .venv/Scripts/python.exe   # Windows
# Linux/macOS: uv pip install -e ".[dev,onnx]" --python .venv/bin/python
```

Run the tests:

```bash
.venv/Scripts/python.exe -m pytest -q      # Windows
.venv/bin/python -m pytest -q              # Linux/macOS
```

Tests marked `integration` hit the Hugging Face Hub and run the ONNX model.

## Credits

- [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) — used for synthetic data generation during v0.3 dataset preparation.

## Citation

```bibtex
@misc{chotu-tts-v0-3,
  title        = {Chotu-TTS v0.3},
  author       = {KingNish},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/KingNish/Chotu-TTS-v0.3}},
  license      = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).

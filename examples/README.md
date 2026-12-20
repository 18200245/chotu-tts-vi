# Examples

Train Chotu-TTS v0.3 from scratch using Google Colab (GPU) or your local CPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KingNish24/chotu-tts/blob/main/examples/train_from_scratch.ipynb)

## `train_from_scratch.ipynb`

End-to-end walkthrough:

1. **Setup** — clone repo and install dependencies
2. **Config** — paths, voices, and step counts
3. **Dataset** — generate Kokoro-TTS audio for **4 voices** (`af_heart`, `af_bella`, `am_adam`, `am_michael`), build manifest, and extract 80 Hz features
4. **Stage 1** — train duration path
5. **Stage 2** — train predictor decoder path
6. **Stage 3** — end-to-end training (predictor + vocoder, with WSS + UTMOS)
7. **Listen** — synthesize and play audio from each stage checkpoint

## Requirements

- **Colab:** GPU runtime (`Runtime → Change runtime type → GPU`)
- **Local:** Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) (CPU works with `--disc-size small` for lower memory usage)

## Running Locally

Every step in the notebook calls standard repo CLIs. See:

- [`data/README.md`](../data/README.md) for dataset generation and feature extraction flags
- [`training/README.md`](../training/README.md) for stage commands, eval metrics, and `scripts/` runners (`run_short.sh`, `run_overnight.sh`, `sample_checkpoints.py`)

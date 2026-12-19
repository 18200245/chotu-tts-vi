# Examples

Train Chotu-TTS from scratch on a GPU (Google Colab).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KingNish24/chotu-tts/blob/main/examples/train_from_scratch.ipynb)

## `train_from_scratch.ipynb`

End-to-end GPU walkthrough:

1. Setup (clone repo, install deps)
2. Config
3. Dataset: Kokoro TTS with **4 voices** (2 female: `af_heart`, `af_bella`; 2 male: `am_adam`, `am_michael`) -> manifest -> 80 Hz features
4. Stage 1: duration path
5. Stage 2: decoder path
6. Stage 3: full vocoder (WSS + UTMOS)
7. Stage 4: end-to-end
8. Listen to samples from each checkpoint

## Requirements

- Google Colab with a **GPU** runtime (Runtime > Change runtime type > GPU)
- The GitHub repo is private at the moment: set `GITHUB_TOKEN` in the setup cell

## Running locally (CPU)

The notebook is GPU-oriented, but every command it runs is a normal CLI, so the
same flow works on CPU (use `--disc-size small` on low-memory machines).
The CPU path was verified on the SSH box with 5 texts across the 4 voices.

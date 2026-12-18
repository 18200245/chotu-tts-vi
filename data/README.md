# Chotu-TTS v0.3 Data Pipeline

This folder contains the v0.3 data-prep pipeline (code-only; no datasets/weights committed).

## v0.3 data source (as reported)

- Text prompts + synthetic audio generated with **Kokoro TTS**
- Duration alignment extracted from Kokoro model outputs

## Planned pipeline

1. `generate_kokoro_dataset.py` — input text list -> Kokoro-generated audio + metadata
2. `align_kokoro_durations.py` — extract/normalize durations/alignment from Kokoro outputs
3. `extract_features.py` — compute acoustic features for training
4. `build_manifest.py` — assemble train-ready manifest
5. `run_pipeline.py` — run the full pipeline with one command

## Status

- `generate_kokoro_dataset.py` — implemented (text-only CSV input; `--dry-run` for testing; captures per-token durations from Kokoro's `start_ts`/`end_ts`)
- `align_kokoro_durations.py` — implemented (alignment passthrough from Kokoro metadata)
- `build_manifest.py` — implemented
- `run_pipeline.py` — implemented (supports `--dry-run`)
- `extract_features.py` — implemented (80 Hz features matching the training contract)

## Notes

- Do not commit generated audio, features, caches, or model weights.
- Keep paths/configurable via CLI args or env vars (no machine-specific hardcoded paths).

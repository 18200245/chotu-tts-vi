# Chotu-TTS Training (v0.3)

Training code for the Chotu-TTS v0.3 predictor. **Not shipped in the pip wheel** — this
lives in the repo only. The package (`chotu_tts`) ships inference only; model
definitions are shared from the top-level `models/` package.

## Data contract

`--manifest` is a JSONL file, one row per sample:

```json
{"id": "000001", "text": "Hello world.", "audio_path": "wavs/000001.wav", "feat_path": "feats/000001.npz", "spk_id": 1}
```

Each `feat_path` is an `.npz` produced by `data/extract_features.py`:

| key | dtype | shape | meaning |
|---|---|---|---|
| `ids` | int64 | [P] | phoneme ids |
| `spk_id` | int | scalar | speaker/voice index |
| `durs` | int64 | [P] | duration in 80 Hz frames per phoneme |
| `mcep` | float32 | [T, 48] | mel-cepstrum |
| `bap` | float32 | [T, 5] | aperiodicity bands |
| `log_f0` | float32 | [T] | log F0 |
| `voicing` | float32 | [T] | voicing probability |
| `energy` | float32 | [T] | log-RMS energy |

## Run

```bash
# From the repo root, repo venv:
.venv/Scripts/python.exe training/train.py \
  --manifest out/manifest.jsonl \
  --out-dir runs/v03_s1 \
  --steps 1000 --batch-size 2 --crop-frames 96 --lr 1e-4

# Resume
.venv/Scripts/python.exe training/train.py \
  --manifest out/manifest.jsonl --out-dir runs/v03_s1 \
  --steps 2000 --resume runs/v03_s1/checkpoints/v03_s1_latest.pt
```

Outputs:

```
runs/v03_s1/
  train_log.jsonl
  checkpoints/
    v03_s1_step100.pt ...
    v03_s1_latest.pt
```

Checkpoints contain the model config, state dict, optimizer state and step, so
they can be resumed or exported for inference.

## Layout

```
training/
  config.py    # TrainConfig dataclass + loss weights
  dataset.py   # manifest + npz loading, cropping, phoneme->frame expansion
  losses.py    # duration, mcep, lf0/energy delta+std, bap/voicing BCE
  train.py     # CLI entrypoint: train loop, val, checkpoint save/resume
```

## Tests

`tests/unit/test_training.py` covers manifest loading, frame mapping, batch shapes,
loss finiteness, and a smoke train + resume run on synthetic data.

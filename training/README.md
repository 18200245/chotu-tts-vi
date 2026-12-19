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

## Training stages (v0.3 recipe)

| Stage | Script | What trains | Frozen |
|---|---|---|---|
| 1 | `training/train.py --stage 1` | duration path: `emb`, `voice_table`, `encoder`, `dur_head` | decoder path |
| 2 | `training/train.py --stage 2` | predictor decoder path: `dec_in`, `dec_spk_proj`, `dec_film`, `decoder`, `out_head` | `emb`, `encoder`, `dur_head`, `voice_table` |
| 3 | `training/train_vocoder.py --stage 3` | full vocoder (+ speaker table) | predictor not used |
| 4 | `training/train_vocoder.py --stage 4` | predictor + vocoder end-to-end | nothing |

```bash
# Stage 1: duration path, validation reports MAE / Pearson r / total ratio vs GT
.venv/Scripts/python.exe training/train.py --manifest out/manifest_with_feats.jsonl \
  --out-dir runs/v03_s1 --stage 1 --dur-loss mse

# Stage 2: predictor decoder path, resumed from stage 1
.venv/Scripts/python.exe training/train.py --manifest out/manifest_with_feats.jsonl \
  --out-dir runs/v03_s2 --stage 2 --steps 2000 --resume runs/v03_s1/checkpoints/v03_s1_latest.pt

# Stage 3: full vocoder, with speaker similarity + UTMOS
.venv/Scripts/python.exe training/train_vocoder.py --manifest out/manifest_with_feats.jsonl \
  --out-dir runs/v03_s3 --stage 3 --w-wss 1.0 --w-utmos 1.0

# Stage 4: end-to-end, nothing frozen
.venv/Scripts/python.exe training/train_vocoder.py --manifest out/manifest_with_feats.jsonl \
  --out-dir runs/v03_s4 --stage 4 --init-predictor runs/v03_s2/checkpoints/v03_s2_latest.pt \
  --init-ckpt runs/v03_s3/checkpoints/v03_s3_latest.pt
```

Perceptual losses (`training/perceptual.py`, lazy and optional):
- **WSS** = `1 - cosine(WeSpeaker(fake), WeSpeaker(real))`, ResNet34/TSTP ported
  from WeSpeaker (Apache-2.0), checkpoint `Wespeaker/wespeaker-voxceleb-resnet34-LM`.
- **UTMOS** = `-mean(MOS(fake))` from `tarepan/SpeechMOS` (`utmos22_strong`).

## Held-out eval

Records go to `<out-dir>/eval_log.jsonl`:

| Stage | Metrics |
|---|---|
| 1 | duration `mae` / Pearson `r` / total `ratio` vs GT alignment |
| 2 | `mel_sim` vs GT; `wss_sim` and `utmos` with `--eval-wss` / `--eval-utmos` |
| 3 | loss terms + duration metrics; with `--eval-vocoder <ckpt>` also `mel_sim`, `wss_sim`, `utmos` on synthesized audio |
| 4 | `mel_sim`, `wss_sim`, `utmos` + duration metrics |

`wss_sim = 1 - WSS loss` (1 = same speaker), `utmos` is the predicted MOS.

## Run

```bash
# From the repo root, repo venv:
.venv/Scripts/python.exe training/train.py \
  --manifest out/manifest.jsonl \
  --out-dir runs/v03_s3 \
  --steps 1000 --batch-size 2 --crop-frames 96 --lr 1e-4

# Resume
.venv/Scripts/python.exe training/train.py \
  --manifest out/manifest.jsonl --out-dir runs/v03_s3 \
  --steps 2000 --resume runs/v03_s3/checkpoints/v03_s3_latest.pt
```

Outputs:

```
runs/v03_s3/
  train_log.jsonl
  checkpoints/
    v03_s3_step100.pt ...
    v03_s3_latest.pt
```

Checkpoints contain the model config, state dict, optimizer state and step, so
they can be resumed or exported for inference.

## Layout

```
training/
  config.py          # TrainConfig dataclass + loss weights + stage
  dataset.py         # manifest + npz loading, aligned feature/wav crops, p->f expansion
  losses.py          # duration (MSE/L1) + metrics, mcep, lf0/energy delta+std, bap/voicing BCE
  train.py           # predictor: stages 1/3, CLI entrypoint, train loop, val, save/resume
  discriminators.py  # MPD + MRD (HiFi-GAN style) + hinge/FM losses
  perceptual.py      # optional WSS (WeSpeaker) + UTMOS losses
  train_vocoder.py   # vocoder/E2E: stages 2/4, CLI entrypoint, train loop, save/resume
```

## Tests

`tests/unit/training/` covers manifest loading, frame mapping, batch/crop alignment,
loss finiteness and masking, duration metrics, stage freezing, and smoke runs for
stages 1, 2 and 4 on synthetic data.

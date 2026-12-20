#!/usr/bin/env python
"""Synthesize one sample from each stage checkpoint so they can be listened to.

For each stage it uses the most complete available pair of models:

  s1 (duration path)  : predictor s1 + vocoder s3
  s2 (decoder path)   : predictor s2 + vocoder s3
  s3 (E2E)            : predictor s3 + vocoder s3

Usage:
    python scripts/sample_checkpoints.py --run-dir runs/short50 --out-dir runs/short50/samples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch

from chotu_tts.cli.hub import get_vocab_path
from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

TEXT = "Hello, this is Chotu speaking from a training checkpoint."
VOICE = "af_heart"
VOICES = (
    "af_heart", "af_bella", "af_nicole", "am_adam",
    "am_fenrir", "am_michael", "bf_emma", "bm_lewis",
)


def _load_predictor(path: Path) -> ChotuV03Predictor:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("model_config") or ck.get("predictor_config") or {}
    sd = ck.get("model_state_dict") or ck.get("predictor_state_dict")
    if sd is None:
        raise KeyError(f"{path}: no model_state_dict/predictor_state_dict")
    model = ChotuV03Predictor(cfg)
    model.load_state_dict(sd)
    return model.eval()


def _load_vocoder(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    voc = ChotuV03Vocoder(ck.get("vocoder_config") or {})
    voc.load_state_dict(ck["vocoder_state_dict"])
    spk_emb = None
    if ck.get("spk_emb_state_dict"):
        w = ck["spk_emb_state_dict"]["weight"]
        spk_emb = torch.nn.Embedding(w.shape[0], w.shape[1])
        spk_emb.load_state_dict(ck["spk_emb_state_dict"])
        spk_emb.eval()
    return voc.eval(), spk_emb


def _synth(pred, voc, spk_emb, use_voice_table: bool, vocab: Path, text: str, voice: str) -> torch.Tensor:
    ids = torch.tensor(text_to_phoneme_ids(text, vocab, voice), dtype=torch.long)[None]
    spk_id = VOICES.index(voice) if voice in VOICES else 0
    spk = torch.tensor([spk_id], dtype=torch.long)
    with torch.inference_mode():
        enc, log_dur = pred.encode_phonemes(ids, spk)
        durs = torch.round(torch.exp(log_dur)).clamp(min=1).long()[0]
        exp_enc, pos = pred.build_expansion_single(enc, durs)
        dec_spk = pred.get_dec_spk(spk) if use_voice_table or spk_emb is None else spk_emb(spk)
        lf0, voi, mcep, bap, lat, energy = pred.decode_frames_voice(exp_enc, pos, dec_spk)
        return voc(lf0, voi, mcep, bap, lat, energy, dec_spk)[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--voice", default=VOICE)
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run / "samples"
    out.mkdir(parents=True, exist_ok=True)
    vocab = get_vocab_path()

    ck = {
        "s1": run / "s1" / "checkpoints" / "v03_s1_latest.pt",
        "s2": run / "s2" / "checkpoints" / "v03_s2_latest.pt",
        "s3": run / "s3" / "checkpoints" / "v03_s3_latest.pt",
    }
    jobs = [
        ("s1_duration", "s1", "s3", False),
        ("s2_decoder", "s2", "s3", False),
        ("s3_e2e", "s3", "s3", True),
    ]
    preds: dict[str, ChotuV03Predictor] = {}
    vocs: dict[str, tuple] = {}
    for name, p, v, use_vt in jobs:
        if not ck[p].exists() or not ck[v].exists():
            print(f"[skip] {name}: missing {ck[p] if not ck[p].exists() else ck[v]}")
            continue
        if p not in preds:
            preds[p] = _load_predictor(ck[p])
        if v not in vocs:
            vocs[v] = _load_vocoder(ck[v])
        voc, spk_emb = vocs[v]
        wav = _synth(preds[p], voc, spk_emb, use_vt, vocab, args.text, args.voice)
        path = out / f"{name}.wav"
        sf.write(str(path), wav.numpy(), 24000)
        print(f"[ok] {name}: {len(wav) / 24000:.2f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

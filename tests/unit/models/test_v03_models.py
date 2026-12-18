from __future__ import annotations

import numpy as np
import pytest
import torch

from models.v03 import ChotuV03Predictor, ChotuV03Vocoder

TINY_PRED = {
    "enc_dim": 16,
    "enc_heads": 2,
    "enc_loops": 1,
    "enc_window": 4,
    "enc_lookahead": 1,
    "dec_dim": 16,
    "dec_heads": 2,
    "dec_loops": 1,
    "dec_window": 4,
    "dec_lookahead": 1,
}

TINY_VOC = {
    "dim": 16,
    "mid_dim": 32,
    "head_mid": 8,
    "spk_dim": 8,
    "film_hidden": 4,
    "latent_dim": 8,
    "lookahead": 1,
}


def test_predictor_forward_shapes():
    pred = ChotuV03Predictor(TINY_PRED).eval()
    ids = torch.randint(1, 170, (1, 8))
    spk = torch.zeros(1, dtype=torch.long)

    with torch.inference_mode():
        enc, log_dur = pred.encode_phonemes(ids, spk)
        assert enc.shape == (1, 8, 16)
        assert log_dur.shape == (1, 8)

        durs = torch.tensor([3, 4, 2, 5, 3, 3, 4, 2])
        exp_enc, pos = pred.build_expansion_single(enc, durs)
        t = int(durs.sum())
        assert exp_enc.shape == (1, t, 16)
        assert pos.shape == (1, t, 6)

        lf0, voi, mcep, bap, lat, energy = pred.decode_frames(exp_enc, pos, spk)
        assert lf0.shape == (1, t)
        assert voi.shape == (1, t)
        assert mcep.shape == (1, t, pred.n_mcep)
        assert bap.shape == (1, t, pred.n_bap)
        assert lat.shape == (1, t, pred.n_latent)
        assert energy.shape == (1, t)
        for x in (lf0, voi, mcep, bap, lat, energy):
            assert torch.isfinite(x).all()


def test_predictor_config_roundtrip():
    cfg = dict(TINY_PRED, n_mcep=12, n_bap=3, n_latent=4)
    pred = ChotuV03Predictor(cfg)
    out = pred.config()
    assert out["enc_dim"] == 16
    assert out["dec_dim"] == 16
    assert out["n_mcep"] == 12
    assert out["n_bap"] == 3
    assert out["n_latent"] == 4


def test_vocoder_forward_shape():
    voc = ChotuV03Vocoder(TINY_VOC).eval()
    t = 10
    b = 1
    lat_dim = TINY_VOC["latent_dim"]
    args = (
        torch.randn(b, t) * 0.1 + 5.0,
        torch.rand(b, t),
        torch.randn(b, t, 48) * 0.1,
        torch.rand(b, t, 5),
        torch.randn(b, t, lat_dim) * 0.1,
        torch.randn(b, t) * 0.1,
        torch.randn(b, TINY_VOC["spk_dim"]) * 0.1,
    )
    with torch.inference_mode():
        wav = voc(*args)
    assert wav.shape == (b, t * 300)
    assert torch.isfinite(wav).all()

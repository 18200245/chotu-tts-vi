from __future__ import annotations

import numpy as np
import pytest
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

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


def _dense_ref_block_forward(block, x: torch.Tensor, mask: torch.Tensor | None, film: torch.Tensor | None):
    """Reference dense sliding-window XSA-SWA forward for exact parity checks."""
    from chotu_tts.models.v03.predictor import apply_rope

    bsz, seq_len, _ = x.shape
    device = x.device
    pos = torch.arange(seq_len, device=device, dtype=torch.int64)
    cos, sin = block._rope_cos_sin(pos)
    q_pos = pos.unsqueeze(1)
    k_pos = pos.unsqueeze(0)
    win_valid = (k_pos >= (q_pos - block.window + 1)) & (k_pos <= (q_pos + block.lookahead))
    sink_valid = torch.ones((seq_len, block.num_sinks), device=device, dtype=torch.bool)
    valid = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)
    if mask is not None:
        key_pad = mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)
        sink_pad = torch.ones((bsz, 1, 1, block.num_sinks), device=device, dtype=torch.bool)
        valid = valid & torch.cat((sink_pad, key_pad), dim=-1)
    attn_bias = torch.where(
        valid,
        torch.tensor(0.0, device=device, dtype=x.dtype),
        torch.tensor(-1e9, device=device, dtype=x.dtype),
    )
    h = x
    for loop_idx in range(block.num_loops):
        h_in = block._film(block.norm1(h + block.loop_emb[loop_idx]), loop_idx, film)
        qkv = block.qkv(h_in).view(bsz, seq_len, 3, block.num_heads, block.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        sk = block.sink_k[loop_idx].expand(bsz, -1, -1, -1)
        sv = block.sink_v[loop_idx].expand(bsz, -1, -1, -1)
        k_full = torch.cat((sk, k), dim=2)
        v_full = torch.cat((sv, v), dim=2)
        scores = torch.matmul(q, k_full.transpose(-2, -1)) * block.scale
        attn = torch.softmax(scores + attn_bias, dim=-1)
        y = torch.matmul(attn, v_full)
        v_norm = v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-6)
        z = y - (y * v_norm).sum(dim=-1, keepdim=True) * v_norm
        z = z.transpose(1, 2).contiguous().view(bsz, seq_len, block.dim)
        h = h + block.out_proj(z)
        h = h + block.ffn(block.norm2(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1)
    return h


@pytest.mark.parametrize("seq_len", [1, 8, 60, 128, 300, 800])
@pytest.mark.parametrize("with_mask", [False, True])
def test_predictor_forward_and_stream_parity(seq_len: int, with_mask: bool):
    torch.manual_seed(17 + seq_len)
    pred = ChotuV03Predictor(TINY_PRED).eval()
    x = torch.randn(1, seq_len, pred.dec_dim) * 0.2
    mask = None
    if with_mask:
        mask = torch.ones(1, seq_len, dtype=torch.float32)
        if seq_len > 2:
            mask[:, -max(1, seq_len // 5) :] = 0.0
    film = pred._film_from_voice(pred.get_dec_spk(torch.zeros(1, dtype=torch.long)))

    with torch.inference_mode():
        got = pred.decoder(x, mask=mask, film=film)
        ref = _dense_ref_block_forward(pred.decoder, x, mask=mask, film=film)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

        if not with_mask:
            blk = pred.decoder
            chunk = 8 if seq_len < 128 else 32
            kv = torch.zeros(
                (blk.num_loops, 2, 1, blk.num_heads, blk.window, blk.head_dim), dtype=x.dtype
            )
            pos = torch.zeros((1,), dtype=torch.int64)
            outs = []
            i = 0
            while i < seq_len:
                c = min(chunk, seq_len - i)
                win_end = min(seq_len, i + c + blk.lookahead)
                h, kv, pos = blk.forward_step(
                    x[:, i:win_end, :], kv, pos, torch.tensor([c], dtype=torch.int64), film=film
                )
                outs.append(h[:, :c, :])
                i += c
            streamed = torch.cat(outs, dim=1)
            torch.testing.assert_close(streamed, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("seq_len", [1, 8, 60, 128, 300, 800])
def test_vocoder_forward_stream_parity(seq_len: int):
    torch.manual_seed(42 + seq_len)
    voc = ChotuV03Vocoder(TINY_VOC).eval()
    lat_dim = TINY_VOC["latent_dim"]
    lf0 = torch.randn(1, seq_len) * 0.1 + 5.0
    voi = torch.rand(1, seq_len)
    mcep = torch.randn(1, seq_len, 48) * 0.1
    bap = torch.rand(1, seq_len, 5)
    lat = torch.randn(1, seq_len, lat_dim) * 0.1
    energy = torch.randn(1, seq_len) * 0.1
    dec_spk = torch.randn(1, TINY_VOC["spk_dim"]) * 0.1

    with torch.inference_mode():
        full = voc(lf0, voi, mcep, bap, lat, energy, dec_spk)
        v_c = torch.clamp(voi, 0.0, 1.0)
        feat = torch.cat(
            [
                ((lf0 - 5.2) * 2.5).unsqueeze(-1),
                v_c.unsqueeze(-1),
                mcep * 0.25,
                bap,
                lat,
                energy.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_pad = torch.nn.functional.pad(feat, (0, 1), mode="constant", value=0.0)

        # Single-chunk streaming avoids multi-chunk float32 cumsum phase drift
        s0 = voc.init_states(1)
        one_shot, *_ = voc.forward_stream(
            lf0, voi, mcep, bap, lat, energy, dec_spk, *s0, feat_pad[:, :, seq_len : seq_len + 1]
        )
        torch.testing.assert_close(one_shot, full, atol=1e-5, rtol=1e-5)

        # Multi-chunk streaming parity (tiny tolerance for float32 cumsum phase drift at large T)
        stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.init_states(1)
        chunk = 8 if seq_len < 128 else 32
        outs = []
        i = 0
        while i < seq_len:
            c = min(chunk, seq_len - i)
            audio, stem_buf, conv_buf, phase_state, ola_tail, noise_pos = voc.forward_stream(
                lf0[:, i : i + c],
                voi[:, i : i + c],
                mcep[:, i : i + c, :],
                bap[:, i : i + c, :],
                lat[:, i : i + c, :],
                energy[:, i : i + c],
                dec_spk,
                stem_buf,
                conv_buf,
                phase_state,
                ola_tail,
                noise_pos,
                feat_pad[:, :, i + c : i + c + 1],
            )
            outs.append(audio)
            i += c
        streamed = torch.cat(outs, dim=1)
        tol = 1e-5 if seq_len <= 8 else 2e-2
        torch.testing.assert_close(streamed, full, atol=tol, rtol=tol)

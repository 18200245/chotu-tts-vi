"""Held-out evaluation metrics shared by the training stages."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _mel_matrix(n_mels: int = 80, n_fft: int = 1024, sr: int = 24000) -> torch.Tensor:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(
            np.minimum((freqs - lo) / (ce - lo + 1e-8), (hi - freqs) / (hi - ce + 1e-8)),
            0,
            None,
        )
    return torch.from_numpy(fb)


_MEL = _mel_matrix()


def log_mel(x: torch.Tensor, n_fft: int = 1024, hop: int = 256) -> torch.Tensor:
    mel = _MEL.to(x.device)
    win = torch.hann_window(n_fft, device=x.device)
    spec = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    power = (spec.abs() ** 2).transpose(1, 2)  # [B, T, F]
    return torch.log(power @ mel.T + 1e-6)  # [B, T, n_mels]


def mel_similarity(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Cosine similarity of mean-normalized log-mel spectrograms (1 = identical)."""
    a, b = log_mel(fake), log_mel(real)
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=-1).mean()


def audio_metrics(
    fake: torch.Tensor,
    real: torch.Tensor,
    sr: int,
    perceptual=None,
) -> dict[str, float]:
    """Mel similarity vs GT, plus WSS similarity and UTMOS when available."""
    out = {"mel_sim": float(mel_similarity(fake, real))}
    if perceptual is not None:
        res = perceptual(fake, real, sr)
        if "wss" in res:
            out["wss_sim"] = float(1.0 - res["wss"])
        if "utmos" in res:
            out["utmos"] = float(-res["utmos"])
    return out


def duration_eval(predictor, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    from training.losses import duration_metrics

    _, log_dur = predictor.encode_phonemes(
        batch["ids"], batch["spk"], p_mask=batch["p_mask"]
    )
    return duration_metrics(log_dur, batch["durs"].long(), batch["p_mask"])

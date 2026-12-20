"""80 Hz acoustic feature extraction for Chotu-TTS v0.3 (repo-only).

Ported from the v0.3.4 data-prep DSP:
  - 24 kHz mono, n_fft=1024, hop=300 (80 Hz frames), sqrt raised-cosine analysis window
  - F0-adaptive power smoothing -> 48-band mel-cepstrum (mcep)
  - 5-band aperiodicity (bap)
  - autocorrelation F0 + voicing, interpolated log-F0
  - 80 Hz log-RMS energy (z-scored over the dataset by the caller)
"""
from __future__ import annotations

import math

import numpy as np

FS = 24000
HOP_80HZ = 300
N_FFT = 1024
N_BINS = N_FFT // 2 + 1  # 513
OVERLAP = N_FFT - HOP_80HZ  # 724
PAD_LEFT = OVERLAP // 2  # 362
N_MCEP = 48
N_BAP = 5
BAP_EDGES_HZ = (0.0, 1000.0, 2500.0, 4500.0, 7500.0, FS / 2.0)


def _hz_to_mel(f_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f_hz / 700.0)


def make_cola_sqrt_window(win_len: int = N_FFT, hop: int = HOP_80HZ) -> np.ndarray:
    """Square-root raised-cosine window (taper length win_len - hop at each end)."""
    ov = win_len - hop
    w = np.ones(win_len, dtype=np.float64)
    n = np.arange(ov, dtype=np.float64)
    taper = 0.5 * (1.0 - np.cos(np.pi * (n + 0.5) / ov))
    w[:ov] = taper
    w[win_len - ov :] = 1.0 - taper
    return np.sqrt(np.clip(w, 0.0, 1.0)).astype(np.float32)


def make_mel_basis(
    n_bins: int = N_BINS, n_mcep: int = N_MCEP, fs: int = FS
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Phi [n_mcep, n_bins], W_ana [n_bins, n_mcep]) for invertible log-mel-cepstrum."""
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    u = _hz_to_mel(freqs) / _hz_to_mel(np.array(fs / 2.0, dtype=np.float64))
    m = np.arange(n_mcep, dtype=np.float64)[:, None]
    phi = np.cos(np.pi * m * u[None, :])

    du = np.gradient(u)
    w = np.maximum(du, 1e-6)
    w = w / np.sum(w)

    phi_w = phi * w[None, :]
    gram = phi_w @ phi.T + 1e-6 * np.eye(n_mcep, dtype=np.float64)
    w_ana = np.linalg.solve(gram, phi_w).T
    return phi.astype(np.float32), w_ana.astype(np.float32)


_W_COLA_SQRT = make_cola_sqrt_window(N_FFT, HOP_80HZ)
_WIN_RMS = float(np.sqrt(np.mean(_W_COLA_SQRT**2)))
_PHI_SYN, _W_ANA_48 = make_mel_basis(N_BINS, N_MCEP, FS)

_FREQS = np.linspace(0.0, FS / 2.0, N_BINS, dtype=np.float32)
_BAND_MASKS = [
    (_FREQS >= BAP_EDGES_HZ[b]) & (_FREQS < BAP_EDGES_HZ[b + 1] + (1.0 if b == N_BAP - 1 else 0.0))
    for b in range(N_BAP)
]


def estimate_f0_autocorr(
    frames: np.ndarray, fs: int = FS, fmin: float = 60.0, fmax: float = 450.0
) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_fft = frames.shape
    lag_min = max(1, int(fs / fmax))
    lag_max = min(n_fft // 2, int(fs / fmin))
    f0 = np.zeros(t_len, dtype=np.float32)
    voicing = np.zeros(t_len, dtype=np.float32)
    if t_len == 0:
        return f0, voicing

    x = frames - frames.mean(axis=1, keepdims=True)
    energy = np.einsum("ij,ij->i", x, x)
    active = energy >= 1e-7
    if not np.any(active):
        return f0, voicing

    xa = x[active]
    n_ac = 2 * n_fft
    spec = np.fft.rfft(xa, n=n_ac, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_ac, axis=1)[:, : lag_max + 1]
    ac_norm = ac / (ac[:, :1] + 1e-12)
    seg = ac_norm[:, lag_min : lag_max + 1]

    best_idx = np.argmax(seg, axis=1)
    best_val = seg[np.arange(len(seg)), best_idx]
    voiced_local = best_val > 0.35

    if np.any(voiced_local):
        active_idx = np.nonzero(active)[0]
        v_idx = np.nonzero(voiced_local)[0]
        bi = best_idx[v_idx]
        lag = (lag_min + bi).astype(np.float64)

        mid = (bi > 0) & (bi < seg.shape[1] - 1)
        if np.any(mid):
            vi_m = v_idx[mid]
            bi_m = bi[mid]
            y0 = seg[vi_m, bi_m - 1]
            y1 = seg[vi_m, bi_m]
            y2 = seg[vi_m, bi_m + 1]
            denom = y0 - 2.0 * y1 + y2
            ok = np.abs(denom) > 1e-9
            if np.any(ok):
                shift = 0.5 * (y0[ok] - y2[ok]) / denom[ok]
                mid_pos = np.nonzero(mid)[0][ok]
                lag[mid_pos] = lag[mid_pos] + shift

        f0_vals = np.clip(fs / np.maximum(lag, 1.0), fmin, fmax).astype(np.float32)
        target = active_idx[v_idx]
        f0[target] = f0_vals
        voicing[target] = 1.0
    return f0, voicing


def interpolate_log_f0(f0: np.ndarray, voicing: np.ndarray) -> np.ndarray:
    t_len = len(f0)
    voiced_idx = np.where((voicing > 0.5) & (f0 > 40.0))[0]
    if len(voiced_idx) == 0:
        return np.full(t_len, math.log(180.0), dtype=np.float32)
    log_v = np.log(np.clip(f0[voiced_idx], 50.0, 500.0))
    all_idx = np.arange(t_len, dtype=np.float64)
    return np.interp(all_idx, voiced_idx.astype(np.float64), log_v.astype(np.float64)).astype(np.float32)


def n_frames_80hz(n_samples: int) -> int:
    return max(1, int(math.ceil(n_samples / HOP_80HZ)))


def compute_log_energy_80hz(wav: np.ndarray, t80: int) -> np.ndarray:
    """Exact native 80 Hz (win=600, hop=300) log-RMS energy matching v0.3.3."""
    wav = np.asarray(wav, dtype=np.float32).ravel()
    need = t80 * HOP_80HZ + HOP_80HZ
    if len(wav) < need:
        wav = np.pad(wav, (0, need - len(wav)))
    frames = np.lib.stride_tricks.sliding_window_view(wav, 600)[::HOP_80HZ][:t80]
    rms = np.sqrt(np.mean(frames * frames, axis=-1) + 1e-8)
    return np.log(rms + 1e-4).astype(np.float32)


def extract_80hz_features(wav: np.ndarray, t80: int) -> dict[str, np.ndarray]:
    """Extract native 80 Hz mcep48, bap, log_f0, voicing from 24 kHz mono PCM."""
    x = np.asarray(wav, dtype=np.float32).ravel()
    target_len = t80 * HOP_80HZ + OVERLAP
    x_pad = np.zeros(target_len, dtype=np.float32)
    n_copy = min(len(x), target_len - PAD_LEFT)
    if n_copy > 0:
        x_pad[PAD_LEFT : PAD_LEFT + n_copy] = x[:n_copy]

    stride = x_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(t80, N_FFT), strides=(HOP_80HZ * stride, stride)
    )
    win_frames = frames * _W_COLA_SQRT[None, :]

    f0, voicing = estimate_f0_autocorr(win_frames, fs=FS)
    log_f0 = interpolate_log_f0(f0, voicing)

    spec = np.fft.rfft(win_frames, n=N_FFT, axis=1)
    power = (spec.real**2 + spec.imag**2) / (N_FFT * (_WIN_RMS**2) + 1e-12)

    df = FS / N_FFT
    log_env = np.empty((t80, N_BINS), dtype=np.float32)
    bap = np.ones((t80, N_BAP), dtype=np.float32)
    kernel_5 = np.ones(5, dtype=np.float32) / 5.0
    kernel_cache: dict[int, np.ndarray] = {5: kernel_5}

    for t in range(t80):
        pt = power[t]
        if voicing[t] > 0.5 and f0[t] > 45.0:
            w_bins = max(3, int(round(float(f0[t]) / df)))
            if w_bins % 2 == 0:
                w_bins += 1
            kernel = kernel_cache.get(w_bins)
            if kernel is None:
                kernel = np.ones(w_bins, dtype=np.float32) / float(w_bins)
                kernel_cache[w_bins] = kernel
            p_smooth = np.convolve(np.pad(pt, w_bins // 2, mode="edge"), kernel, mode="valid")
            log_env[t] = 0.5 * np.log(np.maximum(p_smooth, 1e-10))
            for b in range(N_BAP):
                seg = pt[_BAND_MASKS[b]]
                if seg.size < 3:
                    bap[t, b] = 0.1
                    continue
                med_ratio = float(np.median(seg)) / (float(np.mean(seg)) + 1e-12)
                bap[t, b] = float(np.clip((med_ratio - 0.05) / 0.65, 0.03, 0.95))
        else:
            p_smooth = np.convolve(np.pad(pt, 2, mode="edge"), kernel_5, mode="valid")
            log_env[t] = 0.5 * np.log(np.maximum(p_smooth, 1e-10))
            bap[t, :] = 1.0

    mcep = (log_env @ _W_ANA_48).astype(np.float32)
    return {
        "mcep": mcep,
        "bap": bap.astype(np.float32),
        "log_f0": log_f0.astype(np.float32),
        "voicing": voicing.astype(np.float32),
    }

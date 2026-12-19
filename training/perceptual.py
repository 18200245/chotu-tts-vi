"""Perceptual training losses: speaker similarity (WSS) and UTMOS.

- WSS: cosine similarity between WeSpeaker embeddings of generated and
  ground-truth audio. The ResNet34/TSTP backbone is ported from WeSpeaker
  (Apache-2.0, https://github.com/wenet-e2e/wespeaker) so the HF checkpoint
  `Wespeaker/wespeaker-voxceleb-resnet34-LM` loads in pure PyTorch and
  gradients flow back into the generated waveform.
- UTMOS: predicted MOS from `tarepan/SpeechMOS` (`utmos22_strong`).

Both models are frozen; only the waveform gets gradients. They are loaded
lazily so training without these losses needs no extra downloads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
UTMOS_REPO = "tarepan/SpeechMOS"
UTMOS_ENTRY = "utmos22_strong"
PEER_SR = 16000


def _resample(x: torch.Tensor, sr_from: int, sr_to: int) -> torch.Tensor:
    if sr_from == sr_to:
        return x
    out_len = max(1, int(round(x.shape[-1] * sr_to / sr_from)))
    y = F.interpolate(x.unsqueeze(1), size=out_len, mode="linear", align_corners=False)
    return y.squeeze(1)


def _mel_matrix(n_mels: int, n_fft: int, sr: int, device) -> torch.Tensor:
    def hz_to_mel(f):
        return 2595.0 * torch.log10(torch.tensor(1.0) + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = torch.linspace(float(hz_to_mel(torch.tensor(0.0))), float(hz_to_mel(torch.tensor(sr / 2))), n_mels + 2)
    hz = mel_to_hz(mels)
    fb = torch.zeros(n_mels, freqs.numel())
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = torch.clamp(
            torch.minimum((freqs - lo) / (ce - lo + 1e-8), (hi - freqs) / (hi - ce + 1e-8)), min=0.0
        )
    return fb.to(device)


def fbank80(x: torch.Tensor, sr: int = PEER_SR) -> torch.Tensor:
    """Kaldi-style 80-dim log-mel filterbank, [B, T] -> [B, T_frames, 80]."""
    x = _resample(x, sr, PEER_SR) if sr != PEER_SR else x
    frame_len, frame_shift, n_fft, n_mels = 400, 160, 512, 80
    win = torch.hamming_window(frame_len, device=x.device)
    spec = torch.stft(
        x,
        n_fft,
        hop_length=frame_shift,
        win_length=frame_len,
        window=win,
        center=True,
        return_complex=True,
        pad_mode="constant",
    )
    power = spec.abs() ** 2  # [B, F, T]
    mel = _mel_matrix(n_mels, n_fft, PEER_SR, x.device)  # [80, F]
    feat = torch.log(power.transpose(1, 2) @ mel.T + 1e-10)  # [B, T, 80]
    return feat - feat.mean(dim=1, keepdim=True)


class TSTP(nn.Module):
    """Temporal statistics pooling (mean + std), from WeSpeaker."""

    def __init__(self, in_dim: int = 0, **kwargs) -> None:
        super().__init__()
        self.in_dim = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1).flatten(start_dim=1)
        std = torch.sqrt(torch.var(x, dim=-1) + 1e-7).flatten(start_dim=1)
        return torch.cat((mean, std), 1)

    def get_out_dim(self) -> int:
        return self.in_dim * 2


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet34Embedding(nn.Module):
    """WeSpeaker ResNet34 + TSTP -> 256-d speaker embedding."""

    def __init__(self, m_channels: int = 32, feat_dim: int = 80, embed_dim: int = 256) -> None:
        super().__init__()
        self.in_planes = m_channels
        self.stats_dim = int(feat_dim / 8) * m_channels * 8
        self.conv1 = nn.Conv2d(1, m_channels, 3, 1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, 3, stride=1)
        self.layer2 = self._make_layer(m_channels * 2, 4, stride=2)
        self.layer3 = self._make_layer(m_channels * 4, 6, stride=2)
        self.layer4 = self._make_layer(m_channels * 8, 3, stride=2)
        self.pool = TSTP(in_dim=self.stats_dim)
        self.seg_1 = nn.Linear(self.pool.get_out_dim(), embed_dim)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] fbank -> [B, 1, F, T]
        x = x.permute(0, 2, 1).unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return self.seg_1(self.pool(out))


class SpeakerEmbedding(nn.Module):
    """Frozen WeSpeaker embedding backed by the HF checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        from huggingface_hub import hf_hub_download

        self.model = ResNet34Embedding()
        path = hf_hub_download(WESPEAKER_REPO, "avg_model")
        try:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:  # older checkpoints may hold non-tensor objects
            sd = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        # The arc-margin projection head is not needed for embeddings.
        unexpected = [k for k in unexpected if not k.startswith("projection")]
        if missing or unexpected:
            raise RuntimeError(
                f"WeSpeaker checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        return self.model(fbank80(wav, sr))


class UTMOSScorer(nn.Module):
    """Frozen UTMOS MOS predictor (differentiable w.r.t. the waveform)."""

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.hub.load(UTMOS_REPO, UTMOS_ENTRY, trust_repo=True)
        # cuDNN RNN backward requires training mode, so keep the model in
        # train() while its parameters stay frozen. BatchNorm layers go back
        # to eval() so running stats are not updated.
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        wav16 = _resample(wav, sr, PEER_SR)
        return self.model(wav16, PEER_SR)


def wss_loss(embedder: SpeakerEmbedding, fake: torch.Tensor, real: torch.Tensor, sr: int) -> torch.Tensor:
    """1 - cosine similarity between fake and real speaker embeddings."""
    ef = embedder(fake, sr)
    er = embedder(real, sr).detach()
    return 1.0 - F.cosine_similarity(ef, er, dim=-1).mean()


def utmos_loss(scorer: UTMOSScorer, fake: torch.Tensor, sr: int) -> torch.Tensor:
    """Negative mean MOS (maximize predicted naturalness)."""
    return -scorer(fake, sr).mean()


class PerceptualLosses:
    """Optional WSS + UTMOS losses. Models load lazily on construction."""

    def __init__(self, device: str | torch.device = "cpu", wss: bool = False, utmos: bool = False) -> None:
        self.device = device
        self.wss_model = SpeakerEmbedding().to(device) if wss else None
        self.utmos_model = UTMOSScorer().to(device) if utmos else None

    def __call__(
        self,
        fake: torch.Tensor,
        real: torch.Tensor,
        sr: int,
        use_wss: bool = True,
        use_utmos: bool = True,
    ) -> dict[str, torch.Tensor]:
        fake = fake.to(self.device)
        real = real.to(self.device)
        out: dict[str, torch.Tensor] = {}
        if self.wss_model is not None and use_wss:
            out["wss"] = wss_loss(self.wss_model, fake, real, sr)
        if self.utmos_model is not None and use_utmos:
            out["utmos"] = utmos_loss(self.utmos_model, fake, sr)
        return out

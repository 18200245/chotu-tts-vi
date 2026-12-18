from __future__ import annotations

import torch


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.clamp(min=0.0)
    if pred.dim() == 3:
        m = m.unsqueeze(-1)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp(min=1.0)


def masked_bce_logits(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    m = mask.clamp(min=0.0)
    if loss.dim() == 3:
        m = m.unsqueeze(-1)
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.clamp(min=0.0)
    if pred.dim() == 3:
        m = m.unsqueeze(-1)
    return (((pred - target) ** 2) * m).sum() / m.sum().clamp(min=1.0)


def delta_std_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """L1 + temporal delta + per-utterance std match (for lf0 / energy)."""
    m = mask.clamp(min=0.0)
    l1 = masked_l1(pred, target, m)

    dm = m[:, 1:] * m[:, :-1]
    l_delta = (
        torch.abs((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])) * dm
    ).sum() / dm.sum().clamp(min=1.0)

    m_sum = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_p = (pred * m).sum(dim=1, keepdim=True) / m_sum
    mean_g = (target * m).sum(dim=1, keepdim=True) / m_sum
    std_p = (((pred - mean_p) ** 2 * m).sum(dim=1) / m_sum.squeeze(1)).add(1e-6).sqrt()
    std_g = (((target - mean_g) ** 2 * m).sum(dim=1) / m_sum.squeeze(1)).add(1e-6).sqrt()
    l_std = torch.abs(std_p - std_g).mean()
    return l1 + 0.5 * l_delta + 0.5 * l_std


def duration_loss(log_dur: torch.Tensor, durs: torch.Tensor, p_mask: torch.Tensor) -> torch.Tensor:
    target = torch.log(durs.clamp(min=1).to(torch.float32))
    return masked_l1(log_dur, target, p_mask)

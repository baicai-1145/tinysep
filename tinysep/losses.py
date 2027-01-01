"""Loss functions for TinySep 1-to-4 speaker separation + explicit noise slot + 10ms VAD."""
from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F
from torch import nn

PERMS_4 = tuple(itertools.permutations(range(4)))


class MultiResSTFTLoss(nn.Module):
    """Multi-resolution STFT log-magnitude + spectral convergence loss."""

    def __init__(self, ffts: tuple[int, ...] = (256, 512, 1024)):
        super().__init__()
        self.ffts = ffts
        for n in ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n))

    def forward(self, est: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # est, tgt: [..., L]
        e = est.reshape(-1, est.shape[-1]).float()
        t = tgt.reshape(-1, tgt.shape[-1]).float()
        loss = e.new_zeros(())
        for n in self.ffts:
            w = getattr(self, f"win_{n}")
            se = torch.stft(e, n, n // 4, window=w, return_complex=True).abs()
            st = torch.stft(t, n, n // 4, window=w, return_complex=True).abs()
            sc = (st - se).norm(dim=(-2, -1)) / st.norm(dim=(-2, -1)).clamp_min(1e-4)
            mag = F.l1_loss(torch.log(se.clamp_min(1e-5)), torch.log(st.clamp_min(1e-5)))
            loss = loss + sc.mean() + mag
        return loss / len(self.ffts)


def pit_separation_loss(
    speech: torch.Tensor,
    noise: torch.Tensor,
    vad_logits: torch.Tensor,
    target: torch.Tensor,
    target_noise: torch.Tensor,
    active_mask: torch.Tensor,
    has_noise: torch.Tensor,
    vad_target: torch.Tensor,
    mix: torch.Tensor,
    mr_stft: MultiResSTFTLoss | None = None,
    stft_w: float = 0.45,
    empty_cap_db: float = -28.0,
    snr_tau: float = 5e-3,
) -> torch.Tensor:
    """Permutation-invariant 4-slot separation loss with thresholded SNR, soft-capped empty penalty,
    explicit noise slot loss, multi-resolution STFT loss, and 10ms frame VAD BCE loss.
    """
    B, S, L = speech.shape
    assert S == 4

    # Pairwise thresholded SNR matrix [B, 4_est, 4_tgt]
    e = speech.float()
    t = target.float()
    t2 = t.pow(2).sum(-1).unsqueeze(1)  # [B, 1, 4]
    err = (e.unsqueeze(2) - t.unsqueeze(1)).pow(2).sum(-1)  # [B, 4, 4]
    snr_mat = 10.0 * torch.log10((t2 + 1e-8) / (err + snr_tau * t2 + 1e-8))

    # Empty-slot energy relative to mixture, clamped so already-silent slots don't squash slot 3
    mix_p = mix.float().pow(2).sum(-1, keepdim=True).clamp_min(1e-8)  # [B, 1]
    est_p = e.pow(2).sum(-1)  # [B, 4]
    empty_db = (10.0 * torch.log10((est_p + 1e-9) / mix_p)).clamp_min(empty_cap_db).unsqueeze(2).expand(B, 4, 4)

    act = active_mask.float().unsqueeze(1)  # [B, 1, 4]
    cost = act * (-snr_mat) + (1.0 - act) * (0.035 * empty_db)

    perm_costs = torch.stack(
        [cost[:, p[0], 0] + cost[:, p[1], 1] + cost[:, p[2], 2] + cost[:, p[3], 3] for p in PERMS_4], dim=1
    )
    best_cost, best_idx = perm_costs.min(dim=1)
    n_act = active_mask.float().sum(dim=1).clamp_min(1.0)
    main_loss = (best_cost / n_act).mean()

    # Reorder predictions to match optimal permutation
    perms = torch.tensor(PERMS_4, device=speech.device)[best_idx]  # [B, 4]
    y_al = torch.gather(e, 1, perms.unsqueeze(-1).expand(-1, -1, L))
    vad_al = torch.gather(vad_logits.float(), 1, perms.unsqueeze(-1).expand(-1, -1, vad_logits.shape[-1]))

    stft_loss = speech.new_zeros(())
    if mr_stft is not None and stft_w > 0:
        mask_w = active_mask.float().unsqueeze(-1)
        stft_loss = mr_stft(y_al * mask_w, t * mask_w)

    # Explicit noise slot loss
    n_est = noise.float()
    n_tgt = target_noise.float()
    n_sig = n_tgt.pow(2).sum(-1)
    n_err = (n_est - n_tgt).pow(2).sum(-1)
    noisy_snr = -10.0 * torch.log10((n_sig + 1e-8) / (n_err + 0.01 * n_sig + 1e-8))
    clean_noise_db = (10.0 * torch.log10((n_est.pow(2).sum(-1) + 1e-9) / mix_p.squeeze(-1))).clamp_min(-30.0)
    hn = has_noise.float()
    noise_loss = (hn * noisy_snr + (1.0 - hn) * 0.06 * clean_noise_db).mean()

    # 10ms frame VAD loss
    T_min = min(vad_al.shape[-1], vad_target.shape[-1])
    vad_loss = F.binary_cross_entropy_with_logits(vad_al[..., :T_min], vad_target.float()[..., :T_min])

    return main_loss + stft_w * stft_loss + 0.15 * noise_loss + 0.5 * vad_loss

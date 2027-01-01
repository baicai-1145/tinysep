"""TinySepV10Refiner: 2-Stage Cross-Track Cascade Refiner on top of TinySepV7Max.

20.96M params | Apple M4 single-thread FP32: ~150 ms / 4s (26.6x RT).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tinysep.layers import (
    DilatedConvNeXt1D,
    RoPEAttentionBlock1D,
    apply_complex_masks,
    stft_feat,
)
from tinysep.models.v7_max import TinySepV7Max


class CrossTrackRefiner(nn.Module):
    """AMX-fast full-resolution 193-bin cross-track spectral refiner (zero BiGRUs)."""

    def __init__(self, total_slots: int = 5, active_bins: int = 193, c: int = 256, c2d: int = 12):
        super().__init__()
        self.total_slots = total_slots
        self.active_bins = active_bins
        in_ch = 3 + 3 * total_slots
        self.enc2d = nn.Sequential(
            nn.Conv2d(in_ch, c2d, kernel_size=(3, 5), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(c2d, c2d, kernel_size=(3, 5), padding=(1, 2), groups=c2d),
            nn.Conv2d(c2d, c2d, kernel_size=1),
            nn.SiLU(),
        )
        self.in_proj = nn.Conv1d(c2d * active_bins, c, 1)
        self.conv1 = DilatedConvNeXt1D(c, dilation=1, mult=2)
        self.conv2 = DilatedConvNeXt1D(c, dilation=4, mult=2)
        self.attn = RoPEAttentionBlock1D(c=c, n_heads=4, ffn_mult=1.5)
        self.out_proj = nn.Conv1d(c, 2 * total_slots * active_bins, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat_low: torch.Tensor, s: torch.Tensor, m1_low: torch.Tensor) -> torch.Tensor:
        B, _, T, F_ = m1_low.shape
        mr1, mi1 = m1_low.chunk(2, dim=1)
        mr1 = mr1 + (1.0 - mr1.sum(dim=1, keepdim=True)) / self.total_slots
        mi1 = mi1 - mi1.sum(dim=1, keepdim=True) / self.total_slots
        sr_low = s.real[:, None, :, :F_]
        si_low = s.imag[:, None, :, :F_]
        er = mr1 * sr_low - mi1 * si_low
        ei = mr1 * si_low + mi1 * sr_low
        est_logmag = torch.log1p(torch.sqrt(er * er + ei * ei + 1e-8))
        x2 = torch.cat([feat_low, mr1, mi1, est_logmag], dim=1)
        h = self.enc2d(x2)
        h = self.in_proj(h.permute(0, 1, 3, 2).reshape(B, -1, T))
        h = self.attn(self.conv2(self.conv1(h)))
        dm = self.out_proj(h).view(B, 2 * self.total_slots, F_, T).permute(0, 1, 3, 2)
        return m1_low + dm


class TinySepV10Refiner(nn.Module):
    def __init__(self, n_speakers: int = 4, ref_c: int = 256, ref_c2d: int = 12):
        super().__init__()
        self.stage1 = TinySepV7Max(n_speakers=n_speakers)
        self.stage2 = CrossTrackRefiner(total_slots=n_speakers + 1, active_bins=193, c=ref_c, c2d=ref_c2d)

    def load_stage1(self, sd: dict):
        self.stage1.load_state_dict(sd)

    def forward(self, x: torch.Tensor):
        m = self.stage1
        s, feat, scale = stft_feat(x.float(), m.n_fft, m.hop, m.w)
        T = s.shape[1]
        feat_low = feat[:, :, :, : m.active_bins]

        h = m.stem.encode(feat_low)
        h_skip = h
        for idx, st in enumerate(m.stages):
            for blk in st["convs"]:
                h = blk(h)
            ht = h.transpose(1, 2)
            ht = ht + st["proj"](st["gru"](st["norm"](ht))[0])
            h = ht.transpose(1, 2)
            if str(idx) in m.global_attns:
                h = m.global_attns[str(idx)](h)
        for blk in m.stage5_convs:
            h = blk(h)
        h = m.stage5_attn(h)
        h = h + h_skip

        out_low = m.stem.decode(h, T)
        out_low = m.refiner(out_low)
        out_low = m.harmonic_refiner(out_low)
        out_low = self.stage2(feat_low, s, out_low)

        if m.hi_bins > 0:
            hi = m.hi_head(h).view(len(x), 2 * m.total_slots, 4, T).permute(0, 1, 3, 2)
            hi = F.interpolate(hi, size=(T, m.hi_bins), mode="nearest")
            out = torch.cat([out_low, hi], dim=-1)
        else:
            out = out_low
        all_stems = apply_complex_masks(s, out, m.total_slots, m.n_fft, m.hop, m.w, x.shape[-1], scale)
        speech = all_stems[:, : m.n_speakers]
        noise = all_stems[:, m.n_speakers]
        vad_logits = m.vad_head(h)
        return speech, noise, vad_logits

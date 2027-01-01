"""TinySepV7Max: 1D ConvNeXt + BiGRU + RoPE Global Attention + Multi-Scale Harmonic 2D Mask Refiner.

18.78M params | Apple M4 single-thread FP32: ~169 ms / 4s (23.7x RT).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tinysep.layers import (
    DilatedConvNeXt1D,
    HarmonicStem6K,
    MaskRefiner2D,
    RoPEAttentionBlock1D,
    apply_complex_masks,
    stft_feat,
)


class HarmonicMaskRefiner2D(nn.Module):
    """Multi-scale frequency-dilated 2D refiner that captures harmonic combs (zero-init residual)."""

    def __init__(self, n_ch: int = 10, hid: int = 24):
        super().__init__()
        self.in_conv = nn.Conv2d(n_ch, hid, 1)
        self.dw_d2 = nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 4), dilation=(1, 2), groups=hid)
        self.dw_d4 = nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 8), dilation=(1, 4), groups=hid)
        self.fuse = nn.Conv2d(hid * 2, hid, 1)
        self.out_conv = nn.Conv2d(hid, n_ch, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_conv(m))
        h = torch.cat([F.silu(self.dw_d2(h)), F.silu(self.dw_d4(h))], dim=1)
        h = F.silu(self.fuse(h))
        return m + self.out_conv(h)


class TinySepV7Max(nn.Module):
    def __init__(
        self,
        n_speakers: int = 4,
        n_fft: int = 512,
        hop: int = 160,
        active_bins: int = 193,
        c: int = 384,
        gru_h: int = 256,
        n_stages: int = 4,
        attn_after: tuple[int, ...] = (1, 3),
    ):
        super().__init__()
        self.n_speakers = n_speakers
        self.total_slots = n_speakers + 1
        self.n_fft, self.hop, self.active_bins = n_fft, hop, active_bins
        self.f_bins = n_fft // 2 + 1
        self.hi_bins = self.f_bins - active_bins
        self.attn_after = set(attn_after)
        self.register_buffer("w", torch.hann_window(n_fft))

        self.stem = HarmonicStem6K(c, sources=self.total_slots, active_bins=active_bins, c2d=16)
        self.stages = nn.ModuleList()
        self.global_attns = nn.ModuleDict()
        for idx in range(n_stages):
            self.stages.append(
                nn.ModuleDict(
                    {
                        "convs": nn.ModuleList([DilatedConvNeXt1D(c, d, mult=2) for d in (1, 2, 4)]),
                        "norm": nn.LayerNorm(c),
                        "gru": nn.GRU(c, gru_h, batch_first=True, bidirectional=True),
                        "proj": nn.Linear(2 * gru_h, c),
                    }
                )
            )
            if idx in self.attn_after:
                blk = RoPEAttentionBlock1D(c=c, n_heads=6, ffn_mult=2.0)
                nn.init.zeros_(blk.proj.weight)
                nn.init.zeros_(blk.w3.weight)
                self.global_attns[str(idx)] = blk

        self.stage5_convs = nn.ModuleList([DilatedConvNeXt1D(c, d, mult=2) for d in (1, 4)])
        for blk in self.stage5_convs:
            nn.init.zeros_(blk.pw2.weight)
            nn.init.zeros_(blk.pw2.bias)
        self.stage5_attn = RoPEAttentionBlock1D(c=c, n_heads=6, ffn_mult=2.0)
        nn.init.zeros_(self.stage5_attn.proj.weight)
        nn.init.zeros_(self.stage5_attn.w3.weight)

        self.refiner = MaskRefiner2D(2 * self.total_slots, hid=20)
        self.harmonic_refiner = HarmonicMaskRefiner2D(2 * self.total_slots, hid=24)

        if self.hi_bins > 0:
            self.hi_head = nn.Conv1d(c, 2 * self.total_slots * 4, 1)
        self.vad_head = nn.Sequential(
            nn.Conv1d(c, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, n_speakers, 1),
        )

    def forward(self, x: torch.Tensor):
        s, feat, scale = stft_feat(x.float(), self.n_fft, self.hop, self.w)
        h = self.stem.encode(feat[:, :, :, : self.active_bins])
        h_skip = h
        for idx, st in enumerate(self.stages):
            for blk in st["convs"]:
                h = blk(h)
            ht = h.transpose(1, 2)
            ht = ht + st["proj"](st["gru"](st["norm"](ht))[0])
            h = ht.transpose(1, 2)
            if str(idx) in self.global_attns:
                h = self.global_attns[str(idx)](h)
        for blk in self.stage5_convs:
            h = blk(h)
        h = self.stage5_attn(h)
        h = h + h_skip

        out = self.stem.decode(h, s.shape[1])
        out = self.refiner(out)
        out = self.harmonic_refiner(out)
        if self.hi_bins > 0:
            hi = self.hi_head(h).view(len(x), 2 * self.total_slots, 4, s.shape[1]).permute(0, 1, 3, 2)
            hi = F.interpolate(hi, size=(s.shape[1], self.hi_bins), mode="nearest")
            out = torch.cat([out, hi], dim=-1)
        all_stems = apply_complex_masks(s, out, self.total_slots, self.n_fft, self.hop, self.w, x.shape[-1], scale)
        speech = all_stems[:, : self.n_speakers]
        noise = all_stems[:, self.n_speakers]
        vad_logits = self.vad_head(h)
        return speech, noise, vad_logits

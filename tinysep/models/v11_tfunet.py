"""TinySepV11Full & TinySepV11Refiner: 3-Level 2D Time-Frequency U-Net architectures (M4 >= 22x-26x RT).

Outputs:
  - speech:     [B, 4, L] separated clean speaker waveforms (1-to-4 active speakers)
  - noise:      [B, L]    explicit background noise residual (exact 5-slot mixture consistency)
  - vad_logits: [B, 4, T] 10ms frame-level per-speaker voice activity logits
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tinysep.layers import (
    AxialHarmonicBlock2D,
    DilatedConvNeXt1D,
    FreqGlobalAttn2D,
    RoPEAttentionBlock1D,
    apply_complex_masks,
    stft_feat,
)


class TinySepV11Full(nn.Module):
    """Flagship 3-level 2D T-F U-Net (F: 192->96->48) + 4x(ConvNeXt1D+BiGRU) + 2x RoPE bottleneck.

    16.33M params | Apple M4 single-thread FP32: ~153 ms / 4s (26.2x RT).
    """

    def __init__(
        self,
        n_speakers: int = 4,
        n_fft: int = 512,
        hop: int = 160,
        c0: int = 16,
        c1: int = 32,
        c2: int = 48,
        c_bot: int = 384,
        gru_h: int = 256,
        n_bot_stages: int = 4,
        attn_after: tuple[int, ...] = (1, 3),
    ):
        super().__init__()
        self.n_speakers = n_speakers
        self.total_slots = n_speakers + 1
        self.n_fft, self.hop = n_fft, hop
        self.f_bins = n_fft // 2 + 1
        self.hi_bins = self.f_bins - 192
        self.register_buffer("w", torch.hann_window(n_fft))

        self.enc0 = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=(3, 5), padding=(1, 2)),
            nn.SiLU(),
            AxialHarmonicBlock2D(c0, fk=9, tk=3),
        )
        self.down1 = nn.Conv2d(c0, c1, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.enc1 = nn.Sequential(
            nn.SiLU(),
            AxialHarmonicBlock2D(c1, fk=9, tk=5, t_dil=1),
            AxialHarmonicBlock2D(c1, fk=13, tk=5, t_dil=2),
        )
        self.down2 = nn.Conv2d(c1, c2, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.enc2 = nn.Sequential(
            nn.SiLU(),
            AxialHarmonicBlock2D(c2, fk=11, tk=5, t_dil=1),
            FreqGlobalAttn2D(c2, f_bins=48, n_heads=4),
        )

        self.to_bot = nn.Conv1d(c2 * 48, c_bot, 1)
        self.bot_stages = nn.ModuleList()
        self.bot_attns = nn.ModuleDict()
        attn_set = set(attn_after)
        for idx in range(n_bot_stages):
            self.bot_stages.append(
                nn.ModuleDict(
                    {
                        "convs": nn.ModuleList([DilatedConvNeXt1D(c_bot, d, mult=2) for d in (1, 2, 4)]),
                        "norm": nn.LayerNorm(c_bot),
                        "gru": nn.GRU(c_bot, gru_h, batch_first=True, bidirectional=True),
                        "proj": nn.Linear(2 * gru_h, c_bot),
                    }
                )
            )
            if idx in attn_set:
                self.bot_attns[str(idx)] = RoPEAttentionBlock1D(c=c_bot, n_heads=6, ffn_mult=1.5)
        self.from_bot = nn.Conv1d(c_bot, c2 * 48, 1)

        self.dec2 = nn.Sequential(
            FreqGlobalAttn2D(c2, f_bins=48, n_heads=4),
            AxialHarmonicBlock2D(c2, fk=11, tk=5, t_dil=1),
        )
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.dec1 = nn.Sequential(
            nn.SiLU(),
            AxialHarmonicBlock2D(c1, fk=9, tk=5, t_dil=1),
        )
        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.dec0 = nn.Sequential(
            nn.SiLU(),
            AxialHarmonicBlock2D(c0, fk=9, tk=3),
            nn.Conv2d(c0, 2 * self.total_slots, kernel_size=1),
        )
        self.hi_head = nn.Conv1d(c_bot, 2 * self.total_slots * 4, 1)
        self.vad_head = nn.Sequential(
            nn.Conv1d(c_bot, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, n_speakers, 1),
        )

    def wake_slot3(self) -> None:
        """Re-initialize slot 3 (4th speaker) from slot 2 + small noise to revive dormant gradients."""
        with torch.no_grad():
            for key, shape_w, shape_b in [
                ("dec0.2", (2, self.total_slots, -1, 1, 1), (2, self.total_slots)),
                ("hi_head", (2, self.total_slots, 4, -1, 1), (2, self.total_slots, 4)),
            ]:
                mod = self.dec0[2] if key == "dec0.2" else self.hi_head
                wv = mod.weight.view(*shape_w)
                bv = mod.bias.view(*shape_b)
                wv[:, 3].copy_(wv[:, 2] * 0.75 + torch.randn_like(wv[:, 2]) * 0.03)
                bv[:, 3].copy_(bv[:, 2] * 0.75)
            self.vad_head[2].weight[3].copy_(
                self.vad_head[2].weight[2] * 0.8 + torch.randn_like(self.vad_head[2].weight[2]) * 0.02
            )
            self.vad_head[2].bias[3].copy_(self.vad_head[2].bias[2])

    def forward(self, x: torch.Tensor):
        s, feat, scale = stft_feat(x.float(), self.n_fft, self.hop, self.w)
        B, T = x.shape[0], s.shape[1]

        e0 = self.enc0(feat[:, :, :, :192])
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))

        hb = self.to_bot(e2.permute(0, 1, 3, 2).reshape(B, -1, T))
        hb_skip = hb
        for idx, st in enumerate(self.bot_stages):
            for blk in st["convs"]:
                hb = blk(hb)
            ht = hb.transpose(1, 2)
            ht = ht + st["proj"](st["gru"](st["norm"](ht))[0])
            hb = ht.transpose(1, 2)
            if str(idx) in self.bot_attns:
                hb = self.bot_attns[str(idx)](hb)
        hb = hb + hb_skip

        d2 = e2 + self.from_bot(hb).view(B, -1, 48, T).permute(0, 1, 3, 2).contiguous()
        d2 = self.dec2(d2)
        d1 = self.dec1(self.up1(d2) + e1)
        out_low = self.dec0(self.up0(d1) + e0)

        hi = self.hi_head(hb).view(B, 2 * self.total_slots, 4, T).permute(0, 1, 3, 2)
        hi = F.interpolate(hi, size=(T, self.hi_bins), mode="nearest")
        out = torch.cat([out_low, hi], dim=-1)

        all_stems = apply_complex_masks(s, out, self.total_slots, self.n_fft, self.hop, self.w, x.shape[-1], scale)
        speech = all_stems[:, : self.n_speakers]
        noise = all_stems[:, self.n_speakers]
        vad_logits = self.vad_head(hb)
        return speech, noise, vad_logits


class CrossTrackUNetRefiner2D(nn.Module):
    """Zero-init 2D U-Net refiner inspecting all 5 Stage-1 complex estimates + mixture simultaneously."""

    def __init__(self, n_slots: int = 5, c1: int = 16, c2: int = 32):
        super().__init__()
        in_ch = n_slots * 4 + 3
        self.down1 = nn.Conv2d(in_ch, c1, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.b1 = nn.Sequential(nn.SiLU(), AxialHarmonicBlock2D(c1, fk=9, tk=5, t_dil=1))
        self.down2 = nn.Conv2d(c1, c2, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.b2 = nn.Sequential(
            nn.SiLU(),
            AxialHarmonicBlock2D(c2, fk=11, tk=5, t_dil=2),
            FreqGlobalAttn2D(c2, f_bins=48, n_heads=4),
        )
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.up0 = nn.ConvTranspose2d(c1, c1, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.out = nn.Sequential(nn.SiLU(), nn.Conv2d(c1, 2 * n_slots, kernel_size=1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h1 = self.b1(self.down1(z))
        h2 = self.b2(self.down2(h1))
        u1 = F.silu(self.up1(h2) + h1)
        return self.out(self.up0(u1))


class TinySepV11Refiner(nn.Module):
    """TinySepV11Full + zero-init CrossTrackUNetRefiner2D (16.36M params | M4 ~181 ms / 4s = 22.0x RT)."""

    def __init__(self, n_speakers: int = 4, ref_c1: int = 16, ref_c2: int = 32):
        super().__init__()
        self.stage1 = TinySepV11Full(n_speakers=n_speakers)
        self.n_speakers = n_speakers
        self.total_slots = n_speakers + 1
        self.refiner = CrossTrackUNetRefiner2D(n_slots=self.total_slots, c1=ref_c1, c2=ref_c2)

    def load_v11full(self, sd: dict):
        return self.stage1.load_state_dict(sd, strict=True)

    def forward(self, x: torch.Tensor):
        m = self.stage1
        s, feat, scale = stft_feat(x.float(), m.n_fft, m.hop, m.w)
        B, T = x.shape[0], s.shape[1]

        e0 = m.enc0(feat[:, :, :, :192])
        e1 = m.enc1(m.down1(e0))
        e2 = m.enc2(m.down2(e1))

        hb = m.to_bot(e2.permute(0, 1, 3, 2).reshape(B, -1, T))
        hb_skip = hb
        for idx, st in enumerate(m.bot_stages):
            for blk in st["convs"]:
                hb = blk(hb)
            ht = hb.transpose(1, 2)
            ht = ht + st["proj"](st["gru"](st["norm"](ht))[0])
            hb = ht.transpose(1, 2)
            if str(idx) in m.bot_attns:
                hb = m.bot_attns[str(idx)](hb)
        hb = hb + hb_skip

        d2 = e2 + m.from_bot(hb).view(B, -1, 48, T).permute(0, 1, 3, 2).contiguous()
        d2 = m.dec2(d2)
        d1 = m.dec1(m.up1(d2) + e1)
        out_low = m.dec0(m.up0(d1) + e0)

        S = self.total_slots
        s_low = s[:, :, :192]
        mr, mi = torch.tanh(out_low[:, :S]), torch.tanh(out_low[:, S:])
        sr, si = s_low.real.unsqueeze(1), s_low.imag.unsqueeze(1)
        est_r = mr * sr - mi * si
        est_i = mr * si + mi * sr
        est_r = est_r + (sr - est_r.sum(dim=1, keepdim=True)) / float(S)
        est_i = est_i + (si - est_i.sum(dim=1, keepdim=True)) / float(S)
        est_r_c = torch.sign(est_r) * torch.sqrt(est_r.abs() + 1e-6)
        est_i_c = torch.sign(est_i) * torch.sqrt(est_i.abs() + 1e-6)

        ref_in = torch.cat([est_r_c, est_i_c, out_low, feat[:, :, :, :192]], dim=1)
        out_low = out_low + self.refiner(ref_in)

        hi = m.hi_head(hb).view(B, 2 * S, 4, T).permute(0, 1, 3, 2)
        hi = F.interpolate(hi, size=(T, m.hi_bins), mode="nearest")
        out = torch.cat([out_low, hi], dim=-1)

        all_stems = apply_complex_masks(s, out, S, m.n_fft, m.hop, m.w, x.shape[-1], scale)
        speech = all_stems[:, : self.n_speakers]
        noise = all_stems[:, self.n_speakers]
        vad_logits = m.vad_head(hb)
        return speech, noise, vad_logits

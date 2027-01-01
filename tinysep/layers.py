"""Core building blocks shared across TinySep models.

All blocks are designed for fast single-thread CPU inference (>= 20x RT on Apple M4)
while preserving exact complex STFT mixture consistency.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def stft_feat(x: torch.Tensor, n_fft: int, hop: int, win: torch.Tensor):
    """Compute RMS-normalized complex STFT and power-compressed 3-channel T-F features."""
    scale = x.std(-1, keepdim=True).clamp_min(1e-4)
    s = torch.stft(x / scale, n_fft, hop, window=win, return_complex=True).transpose(1, 2)  # [B, T, F]
    amp = s.abs().clamp_min(1e-3)
    sq = amp.sqrt()
    feat = torch.stack([s.real / sq, s.imag / sq, sq], dim=1)  # [B, 3, T, F]
    return s, feat, scale


def apply_complex_masks(
    s: torch.Tensor,
    out: torch.Tensor,
    sources: int,
    n_fft: int,
    hop: int,
    win: torch.Tensor,
    orig_len: int,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Apply complex ratio masks with exact mixture consistency (sum of all slots == input mix)."""
    a, b = out.chunk(2, dim=1)
    masks = torch.complex(a, b)
    masks = masks + (1.0 - masks.sum(1, keepdim=True)) / sources
    d = (s[:, None] * masks).flatten(0, 1)
    y = torch.istft(d.transpose(1, 2), n_fft, hop, window=win, length=orig_len)
    return y.view(len(scale), sources, -1) * scale[:, None]


class DilatedConvNeXt1D(nn.Module):
    """1D depthwise-separable dilated ConvNeXt block for temporal context."""

    def __init__(self, c: int, dilation: int, mult: int = 2):
        super().__init__()
        self.dw = nn.Conv1d(c, c, 7, padding=3 * dilation, dilation=dilation, groups=c)
        self.gn = nn.GroupNorm(8, c)
        self.pw1 = nn.Conv1d(c, c * mult, 1)
        self.pw2 = nn.Conv1d(c * mult, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gn(self.dw(x))
        return x + self.pw2(F.gelu(self.pw1(h)))


def _rope_angles(t: int, dim: int, device: torch.device, dtype: torch.dtype):
    half = dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(t, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RoPEAttentionBlock1D(nn.Module):
    """Global 1D RoPE Multi-Head Self-Attention + SwiGLU FFN with QK-Norm."""

    def __init__(self, c: int = 384, n_heads: int = 6, ffn_mult: float = 2.0):
        super().__init__()
        assert c % n_heads == 0
        self.c = c
        self.n_heads = n_heads
        self.head_dim = c // n_heads
        self.norm1 = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(c, c, bias=False)

        self.norm2 = nn.LayerNorm(c)
        hidden = int(c * ffn_mult)
        self.w12 = nn.Linear(c, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        B, T, C = xt.shape
        h = self.norm1(xt)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = _rope_angles(T, self.head_dim, x.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        xt = xt + self.proj(out)

        g, u = self.w12(self.norm2(xt)).chunk(2, dim=-1)
        xt = xt + self.w3(F.silu(g) * u)
        return xt.transpose(1, 2)


class AxialHarmonicBlock2D(nn.Module):
    """Fast 2D depthwise-separable axial block: wide frequency kernel (harmonic comb) + time kernel."""

    def __init__(self, c: int, fk: int = 9, tk: int = 5, t_dil: int = 1):
        super().__init__()
        self.dw_f = nn.Conv2d(c, c, kernel_size=(1, fk), padding=(0, fk // 2), groups=c)
        self.dw_t = nn.Conv2d(
            c, c, kernel_size=(tk, 1), padding=((tk // 2) * t_dil, 0), dilation=(t_dil, 1), groups=c
        )
        self.norm = nn.GroupNorm(1, c)
        self.pw1 = nn.Conv2d(c, 2 * c, 1)
        self.pw2 = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw_f(x) + self.dw_t(x))
        g, u = self.pw1(h).chunk(2, dim=1)
        return x + self.pw2(F.silu(g) * u)


class FreqGlobalAttn2D(nn.Module):
    """Per-frame global self-attention across F=48 frequency bands (aligns pitch + all harmonics)."""

    def __init__(self, c: int = 48, f_bins: int = 48, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.hd = c // n_heads
        self.pos = nn.Parameter(torch.randn(1, 1, f_bins, c) * 0.02)
        self.norm = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.proj = nn.Linear(c, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, F_ = x.shape
        xt = x.permute(0, 2, 3, 1).contiguous()
        h = self.norm(xt + self.pos)
        qkv = self.qkv(h).view(B * T, F_, 3, self.n_heads, self.hd)
        q, k, v = qkv.unbind(2)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        out = out.transpose(1, 2).contiguous().view(B, T, F_, C)
        return (xt + self.proj(out)).permute(0, 3, 1, 2).contiguous()


class HarmonicStem6K(nn.Module):
    """2D local harmonic front-end on 0-6kHz (193 bins) -> 1D C-dim sequence."""

    def __init__(self, c: int, sources: int = 5, active_bins: int = 193, c2d: int = 16):
        super().__init__()
        self.active_bins = active_bins
        self.sources = sources
        self.c2d = c2d
        self.conv2d_in = nn.Sequential(
            nn.Conv2d(3, c2d, (3, 5), padding=(1, 2)),
            nn.GroupNorm(4, c2d),
            nn.SiLU(),
            nn.Conv2d(c2d, c2d, (3, 5), padding=(1, 2), groups=c2d),
            nn.Conv2d(c2d, 6, 1),
            nn.SiLU(),
        )
        self.in_proj = nn.Conv1d(6 * active_bins, c, 1)
        self.in_norm = nn.GroupNorm(8, c)
        self.out_norm = nn.GroupNorm(8, c)
        self.out_proj = nn.Conv1d(c, 2 * sources * active_bins, 1)

    def encode(self, feat_6k: torch.Tensor) -> torch.Tensor:
        h2 = self.conv2d_in(feat_6k)
        b, ch, t, f = h2.shape
        x = h2.permute(0, 1, 3, 2).reshape(b, ch * f, t)
        return F.silu(self.in_norm(self.in_proj(x)))

    def decode(self, h: torch.Tensor, t: int) -> torch.Tensor:
        b = h.shape[0]
        y = self.out_proj(F.silu(self.out_norm(h)))
        return y.view(b, 2 * self.sources, self.active_bins, t).permute(0, 1, 3, 2)


class MaskRefiner2D(nn.Module):
    """Lightweight 2D depthwise-separable T-F residual refiner on coarse complex masks."""

    def __init__(self, n_ch: int = 10, hid: int = 20):
        super().__init__()
        self.in_conv = nn.Conv2d(n_ch, hid, 1)
        self.dw1 = nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 2), groups=hid)
        self.pw1 = nn.Conv2d(hid, hid, 1)
        self.dw2 = nn.Conv2d(hid, hid, kernel_size=(3, 5), padding=(1, 2), groups=hid)
        self.out_conv = nn.Conv2d(hid, n_ch, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_conv(m))
        h = h + F.silu(self.pw1(self.dw1(h)))
        h = F.silu(self.dw2(h))
        return m + self.out_conv(h)

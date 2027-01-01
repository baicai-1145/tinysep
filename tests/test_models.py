"""Unit tests for TinySep models, exact mixture consistency, zero-init refiners, and inference API."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tinysep import (
    TinySepV7Max,
    TinySepV10Refiner,
    TinySepV11Full,
    TinySepV11Refiner,
    build_model,
    separate_audio,
)
from tinysep.losses import MultiResSTFTLoss, pit_separation_loss


@pytest.mark.parametrize("arch", ["v11full", "v11ref", "v10ref", "v7max"])
def test_forward_shapes_and_mixture_consistency(arch: str):
    model = build_model(arch).eval()
    x = torch.randn(1, 16000) * 0.05  # 1.0s @ 16 kHz
    with torch.inference_mode():
        speech, noise, vad = model(x)
    assert speech.shape == (1, 4, 16000)
    assert noise.shape == (1, 16000)
    assert vad.shape[:2] == (1, 4)
    # Exact 5-slot mixture consistency: sum(4 speech) + noise == input mix
    err = float((speech.sum(dim=1) + noise - x).abs().max())
    assert err < 1e-5, f"{arch} mixture consistency error too high: {err}"


def test_v11ref_zero_init_equivalence():
    base = TinySepV11Full().eval()
    ref = TinySepV11Refiner().eval()
    ref.load_v11full(base.state_dict())
    x = torch.randn(1, 16000) * 0.05
    with torch.inference_mode():
        sp0, ns0, v0 = base(x)
        sp1, ns1, v1 = ref(x)
    assert float((sp1 - sp0).abs().max()) < 1e-6
    assert float((ns1 - ns0).abs().max()) < 1e-6
    assert float((v1 - v0).abs().max()) < 1e-6


def test_v10ref_zero_init_equivalence():
    base = TinySepV7Max().eval()
    ref = TinySepV10Refiner().eval()
    ref.load_stage1(base.state_dict())
    x = torch.randn(1, 16000) * 0.05
    with torch.inference_mode():
        sp0, ns0, v0 = base(x)
        sp1, ns1, v1 = ref(x)
    assert float((sp1 - sp0).abs().max()) < 1e-6
    assert float((ns1 - ns0).abs().max()) < 1e-6
    assert float((v1 - v0).abs().max()) < 1e-6


def test_inference_api_and_vad_gate():
    model = TinySepV11Full().eval()
    wav = (np.random.randn(16000) * 0.05).astype(np.float32)
    res = separate_audio(wav, model, device="cpu", vad_gate=True)
    assert res.speech.shape == (4, 16000)
    assert res.noise.shape == (16000,)
    assert res.vad_probs.shape[0] == 4
    assert float(res.vad_probs.min()) >= 0.0
    assert float(res.vad_probs.max()) <= 1.0


def test_pit_loss_backward():
    B, L = 2, 16000
    speech = torch.randn(B, 4, L, requires_grad=True)
    noise = torch.randn(B, L, requires_grad=True)
    vad_logits = torch.randn(B, 4, 101, requires_grad=True)
    target = torch.randn(B, 4, L)
    target_noise = torch.randn(B, L)
    active = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.float32)
    has_noise = torch.tensor([1.0, 0.0])
    vad_tgt = torch.zeros(B, 4, 101)
    mix = target.sum(1) + target_noise * has_noise[:, None]
    loss = pit_separation_loss(
        speech, noise, vad_logits, target, target_noise, active, has_noise, vad_tgt, mix, mr_stft=MultiResSTFTLoss()
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert speech.grad is not None

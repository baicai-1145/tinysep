"""High-level inference API and CLI for TinySep."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from tinysep.models import build_model


@dataclass
class SeparationResult:
    speech: np.ndarray  # [4, L] float32 waveforms
    noise: np.ndarray  # [L] float32 noise residual
    vad_probs: np.ndarray  # [4, T] 10ms frame VAD probabilities in [0, 1]
    sample_rate: int = 16000


def apply_vad_gate(wav: np.ndarray, vad_probs: np.ndarray, thresh: float = 0.25, dilate_frames: int = 5) -> np.ndarray:
    """Zero out silent regions using dilated 10ms VAD probabilities (prevents ASR CMVN bleed amplification)."""
    mask = (vad_probs >= thresh).astype(np.float32)
    if dilate_frames > 1:
        pad = dilate_frames // 2
        padded = np.pad(mask, (pad, pad), mode="edge")
        mask = np.maximum.reduce([padded[i : i + len(mask)] for i in range(dilate_frames)])
    gate = F.interpolate(
        torch.from_numpy(mask)[None, None], size=len(wav), mode="linear", align_corners=False
    )[0, 0].numpy()
    return wav * gate


@torch.inference_mode()
def separate_audio(
    audio: np.ndarray,
    model: torch.nn.Module,
    device: str = "cpu",
    vad_gate: bool = False,
    vad_thresh: float = 0.25,
) -> SeparationResult:
    """Separate a 16 kHz mono float32 waveform into 4 speaker stems + 1 noise stem + 10ms VAD."""
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    x = torch.from_numpy(np.asarray(audio, dtype=np.float32))[None].to(device)
    sp, ns, vad_logits = model(x)
    speech = sp[0].cpu().numpy()
    noise = ns[0].cpu().numpy()
    vad_probs = torch.sigmoid(vad_logits[0]).cpu().numpy()
    if vad_gate:
        speech = np.stack([apply_vad_gate(speech[i], vad_probs[i], thresh=vad_thresh) for i in range(speech.shape[0])])
    return SeparationResult(speech=speech, noise=noise, vad_probs=vad_probs)


def separate_file(
    input_wav: str | Path,
    output_dir: str | Path,
    ckpt: str | Path,
    arch: str = "v11full",
    device: str = "cpu",
    vad_gate: bool = False,
    active_rms_db: float = -35.0,
) -> SeparationResult:
    """Load a checkpoint, separate a 16 kHz WAV file, and write active speaker + noise WAVs."""
    wav, sr = sf.read(str(input_wav), dtype="float32", always_2d=False)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz audio, got {sr} Hz. Please resample to 16 kHz first.")

    model = build_model(arch).to(device).eval()
    sd = torch.load(str(ckpt), map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)

    res = separate_audio(wav, model, device=device, vad_gate=vad_gate)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mix_rms = float(np.sqrt(np.mean(wav**2) + 1e-12))

    for i in range(res.speech.shape[0]):
        s_rms = float(np.sqrt(np.mean(res.speech[i] ** 2) + 1e-12))
        rel_db = 20.0 * np.log10(s_rms / mix_rms + 1e-12)
        tag = f"spk{i}" if rel_db >= active_rms_db else f"spk{i}_silent"
        sf.write(str(out_dir / f"{tag}.wav"), res.speech[i], 16000)
    sf.write(str(out_dir / "noise.wav"), res.noise, 16000)
    return res


def cli_main() -> None:
    ap = argparse.ArgumentParser(description="TinySep: Fast 1-to-4 speaker speech separation CLI")
    ap.add_argument("input", help="Input 16 kHz mono WAV file")
    ap.add_argument("-o", "--output-dir", default="tinysep_out", help="Directory to write separated stems")
    ap.add_argument("--ckpt", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--arch", default="v11full", choices=["v11full", "v11ref", "v10ref", "v7max"])
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (default: 1)")
    ap.add_argument("--vad-gate", action="store_true", help="Apply 10ms VAD gating to suppress silent-region bleed")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    res = separate_file(
        input_wav=args.input,
        output_dir=args.output_dir,
        ckpt=args.ckpt,
        arch=args.arch,
        device=args.device,
        vad_gate=args.vad_gate,
    )
    print(f"Separated {args.input} -> {args.output_dir} (4 speech stems + noise.wav, VAD shape={res.vad_probs.shape})")


if __name__ == "__main__":
    cli_main()

# TinySep

**Lightweight, CPU-fast, language-agnostic 1-to-4 speaker speech separation + explicit noise slot + 10ms frame VAD.**

[中文文档 (README.zh.md)](README.zh.md)

TinySep separates 16 kHz mono overlapped speech (1–4 concurrent speakers + background noise) into independent clean speaker stems, an explicit noise residual (with exact 5-slot mixture consistency), and per-speaker 10ms VAD probabilities — engineered from the ground up to run at **20×–27× real-time on a single Apple M4 CPU thread (FP32 PyTorch)** so modern mobile and laptop CPUs can run multi-speaker separation without a GPU.

---

## Highlights

- **Strict CPU Compute Red Line**: Every production architecture runs `≤ 200 ms` per `4.0 s` audio (`≥ 20× RT`) on Apple M4 **single-thread FP32** (`torch.set_num_threads(1)`).
- **3-Level 2D Time-Frequency U-Net (`TinySepV11Full`)**: Preserves fine harmonic comb resolution across `0–6 kHz` (`F: 192 → 96 → 48`) using fast axial depthwise convolutions (`1×9 / 1×13`) and `48×48` per-frame global frequency self-attention, coupled with a `4×(ConvNeXt1D + BiGRU) + 2× RoPE` bottleneck — zero slow frequency BLSTMs.
- **Exact Mixture Consistency**: Outputs 4 speech stems + 1 explicit noise slot whose sum mathematically equals the input mixture (`max error < 1e-6`).
- **Built-in 10ms Per-Speaker VAD**: Jointly predicts 10ms voice activity logits for all 4 speakers (`F1 ~ 0.91`), enabling VAD gating before downstream ASR (e.g., SenseVoice / Whisper) to prevent CMVN amplification of silent-region bleed.
- **Zero-Init Cascade Refiners**: `TinySepV11Refiner` and `TinySepV10Refiner` attach zero-initialized cross-track spectral refiners on top of Stage-1 models with exact `0.0` step-0 output difference for lossless warm-start training.

---

## Architectures & CPU Speed (Apple M4, 1-Thread FP32, 4.0s @ 16 kHz)

| Architecture | Key Design | Params | M4 1-Thread Latency | Real-Time Factor |
| :--- | :--- | :---: | :---: | :---: |
| `v11full` (**Flagship**) | 3-level 2D T-F U-Net + `FreqGlobalAttn2D` + 4×(ConvNeXt+BiGRU) + 2×RoPE | 16.33M | **152.8 ms** | **26.2× RT** |
| `v11ref` | `v11full` + zero-init 2D `CrossTrackUNetRefiner2D` | 16.36M | **181.5 ms** | **22.0× RT** |
| `v10ref` | `v7max` + AMX-fast 193-bin `CrossTrackRefiner` (zero BiGRU) | 20.96M | **150.3 ms** | **26.6× RT** |
| `v7max` | 1D 4×(ConvNeXt+BiGRU) + 3×RoPE + `HarmonicMaskRefiner2D` | 18.78M | **168.9 ms** | **23.7× RT** |

---

## Separation & End-to-End Chinese Overlapping ASR Benchmarks

Evaluated on strictly speaker-disjoint 9-language benchmarks (200h training pool from `baicai1145/tinysep-synthetic-500h`) and sealed unseen 100%-overlapped Chinese mixtures transcribed with local `funasr-mlx` (**SenseVoice FP16**):

### Separation SI-SDRi (dB)

| Model | M4 1T Speed | `dev2_eq` | `dev3_eq` (`has_zh`) | `test3_eq` | `53_sessions_12s` | `ts00498` (hard 3p) | `s1` / `VAD F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Slow Teacher (`TF-GridNet 5.82M`) | `0.2× RT` | — | `+7.72` | `+7.75` | `+6.94` | `+3.85` | — |
| `TinySepV7Max` (200h 4s+6s Soup) | `23.7× RT` | `+9.27` | `+6.88` (`+7.18`) | `+6.76` | **`+7.93`** | `+3.35` | `+46.0` / `0.915` |
| `TinySepV10Refiner` (200h) | `26.6× RT` | `+9.29` | **`+7.02`** (`+7.27`) | **`+6.84`** | `+7.88` | `+3.93` | `+46.4` / `0.917` |
| `TinySepV11Full` (200h, step 11k/24k*) | `26.2× RT` | **`+9.34`** | `+6.96` (**`+7.38`**) | **`+6.84`** | `+7.33` | **`+4.26`** | `+45.7` / `0.907` |

*\*`TinySepV11Full` full 24k-step + 6s Soup + `TinySepV11Refiner` training is actively in progress.*

### End-to-End Chinese Overlapping ASR (`funasr-mlx` SenseVoice FP16)

| System | `zh_2p` CER (Usable ≤15% / Exact 0%) | `zh_3p` CER (Usable ≤15% / Exact 0%) |
| :--- | :---: | :---: |
| Raw Overlapped Mixture | `70.86%` (`7/49`) | `91.27%` (`2/73`) |
| `TinySepV7Max` (1D) | `32.97%` (`18/49`) | `51.54%` (`13/73`) |
| `TinySepV10Refiner` (1D + Refiner) | `28.96%` (`22/49` / `9/49`) | `52.15%` (`14/73`) |
| **`TinySepV11Full` (2D T-F U-Net, step 11k)** | **`27.50%` (`27/49` / `11/49`)** | **`49.45%`* (`15/73` / `10/73`)** |

*\*With built-in 10ms VAD gating.*

---

## Installation

```bash
git clone https://github.com/baicai-1145/tinysep.git
cd tinysep
pip install -e .
```

## Quickstart

### CLI

```bash
tinysep input_16k_mono.wav -o separated_out \
  --arch v11full \
  --ckpt path/to/v11full.pt \
  --vad-gate
```

### Python API

```python
import soundfile as sf
import torch
from tinysep import build_model, separate_audio

torch.set_num_threads(1)
model = build_model("v11full").eval()
model.load_state_dict(torch.load("path/to/v11full.pt", map_location="cpu", weights_only=True))

wav, sr = sf.read("input_16k_mono.wav", dtype="float32")
assert sr == 16000
result = separate_audio(wav, model, device="cpu", vad_gate=True)

# result.speech:    [4, L] separated speaker waveforms
# result.noise:     [L]    background noise residual
# result.vad_probs: [4, T] 10ms frame VAD probabilities
```

### Benchmark CPU Real-Time Factor

```bash
python scripts/benchmark_cpu.py --threads 1 --seconds 4.0
```

### Run Tests

```bash
pytest -q
```

---

## Repository Structure

```text
tinysep/
├── tinysep/
│   ├── layers.py            # STFT/iSTFT, exact complex masks, ConvNeXt1D, RoPE, AxialHarmonic2D, FreqGlobalAttn2D
│   ├── models/
│   │   ├── v11_tfunet.py    # TinySepV11Full (2D T-F U-Net) & TinySepV11Refiner
│   │   ├── v7_max.py        # TinySepV7Max (1D + HarmonicMaskRefiner2D)
│   │   └── v10_refiner.py   # TinySepV10Refiner (V7Max + CrossTrackRefiner)
│   ├── losses.py            # PIT thresholded-SNR, MR-STFT, noise/empty/VAD losses
│   └── inference.py         # Python API, VAD gating, and `tinysep` CLI
├── scripts/
│   ├── benchmark_cpu.py     # Single-thread CPU RTF benchmark
│   └── eval_sensevoice_asr.py  # End-to-end funasr-mlx (SenseVoice) ASR evaluation
└── tests/
    └── test_models.py       # Shapes, mixture consistency, zero-init equivalence, loss backward
```

## Roadmap

- [ ] Release full 24k-step + 6s Model Soup checkpoints for `TinySepV11Full` & `TinySepV11Refiner`
- [ ] Scale training pool from 200h to 500h (`baicai1145/tinysep-synthetic-500h`) toward `11 dB` separation
- [ ] Export ONNX / MLX / CoreML deployment artifacts for iOS & macOS

## License

Apache License 2.0. See [LICENSE](LICENSE).

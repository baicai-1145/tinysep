# TinySep

**轻量级、CPU 高速、语言无关的 1–4 人实时重叠语音分离 + 显式噪声槽 + 10ms 帧级 VAD 模型。**

[English Documentation (README.md)](README.md)

TinySep 将 16 kHz 单声道多人重叠语音（1–4 名并发说话人 + 背景噪声）分离为独立的纯净人声轨、1 路显式噪声残差轨（满足严格 5 槽混合一致性），以及每路说话人的 10ms 帧级 VAD 概率。所有生产架构均严格遵守 **Apple M4 单核 FP32 推理 `≥ 20×` 实时（4 秒音频 `≤ 200 ms`）** 的算力红线，使主流手机与笔记本 CPU 无需 GPU 即可实时运行，直接服务于 SenseVoice / Whisper 等下游 ASR 系统。

---

## 核心特性

- **严格 CPU 算力红线**：所有主线模型在 Apple M4 单核 PyTorch FP32（`torch.set_num_threads(1)`）下均达到 **22×–27× 实时**。
- **3 级 2D 时频 U-Net（`TinySepV11Full`）**：在 `0–6 kHz`（`F: 192 → 96 → 48`）保留高分辨率谐波梳状结构，结合轴向深度可分离卷积（`1×9 / 1×13`）与 `48×48` 全局频率自注意力 + `4×(ConvNeXt1D + BiGRU) + 2× RoPE` 瓶颈，无慢速频率 BLSTM。
- **严格混合一致性**：4 路人声 + 1 路噪声在复数 STFT 域精确求和等于原始输入（最大重构误差 `< 1e-6`）。
- **内置 10ms 逐说话人 VAD**：联合输出 4 通道 10ms VAD（`F1 ≈ 0.91`），可在送入 SenseVoice 前做 VAD 门控，防止静音区串音残余被 CMVN 放大导致幻觉。
- **零初始化级联精修器**：`TinySepV11Refiner` 与 `TinySepV10Refiner` 支持从一阶段权重无损热启动（`step0_diff = 0.0`），专门消除跨说话人串音。

---

## 架构与单核 CPU 速度（Apple M4 单核 FP32，4.0s @ 16 kHz）

| 架构 | 核心设计 | 参数量 | M4 单核延迟 | 实时倍率 |
| :--- | :--- | :---: | :---: | :---: |
| `v11full` (**旗舰**) | 3 级 2D 时频 U-Net + `FreqGlobalAttn2D` + 4×(ConvNeXt+BiGRU) + 2×RoPE | 16.33M | **152.8 ms** | **26.2× RT** |
| `v11ref` | `v11full` + 零初始化 2D 跨通道残差精修 U-Net | 16.36M | **181.5 ms** | **22.0× RT** |
| `v10ref` | `v7max` + AMX 友好 193-bin 跨通道精修器（零 BiGRU） | 20.96M | **150.3 ms** | **26.6× RT** |
| `v7max` | 1D 4×(ConvNeXt+BiGRU) + 3×RoPE + 多尺度谐波 2D 精修 | 18.78M | **168.9 ms** | **23.7× RT** |

---

## 分离指标与端到端中文重叠 ASR 实测（`funasr-mlx` SenseVoice FP16）

### 分离 SI-SDRi（dB，严格说话人不相交评测集）

| 模型 | M4 单核速度 | `dev2_eq` | `dev3_eq` (`has_zh`) | `test3_eq` | `53_sessions_12s` | `ts00498` (困难3人) | `s1` / `VAD F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 慢教师 (`TF-GridNet 5.82M`) | `0.2× RT` | — | `+7.72` | `+7.75` | `+6.94` | `+3.85` | — |
| `TinySepV7Max` (200h Soup) | `23.7× RT` | `+9.27` | `+6.88` (`+7.18`) | `+6.76` | **`+7.93`** | `+3.35` | `+46.0` / `0.915` |
| `TinySepV10Refiner` (200h) | `26.6× RT` | `+9.29` | **`+7.02`** (`+7.27`) | **`+6.84`** | `+7.88` | `+3.93` | `+46.4` / `0.917` |
| `TinySepV11Full` (200h, step 11k/24k*) | `26.2× RT` | **`+9.34`** | `+6.96` (**`+7.38`**) | **`+6.84`** | `+7.33` | **`+4.26`** | `+45.7` / `0.907` |

### 端到端中文 100% 重叠语音 ASR 识别率（SenseVoice MLX FP16）

| 方案 | `zh_2p` CER（可用 ≤15% / 零错） | `zh_3p` CER（可用 ≤15% / 零错） |
| :--- | :---: | :---: |
| 原始重叠混音 | `70.86%`（7/49） | `91.27%`（2/73） |
| `TinySepV7Max` (1D) | `32.97%`（18/49） | `51.54%`（13/73） |
| `TinySepV10Refiner` (1D + 精修) | `28.96%`（22/49 / 9/49） | `52.15%`（14/73） |
| **`TinySepV11Full` (2D U-Net, step 11k)** | **`27.50%`（27/49 / 11/49）** | **`49.45%`*（15/73 / 10/73）** |

*\*启用内置 10ms VAD 门控。*

---

## 快速开始

```bash
git clone https://github.com/baicai-1145/tinysep.git
cd tinysep
pip install -e .
```

### 命令行推理

```bash
tinysep input_16k_mono.wav -o separated_out \
  --arch v11full \
  --ckpt path/to/v11full.pt \
  --vad-gate
```

### 单核 CPU 测速与单元测试

```bash
python scripts/benchmark_cpu.py --threads 1 --seconds 4.0
pytest -q
```

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。

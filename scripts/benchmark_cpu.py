"""Single-thread CPU latency & real-time factor (RTF) benchmark for TinySep models."""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from tinysep.models import ARCH_REGISTRY, build_model


def benchmark_arch(arch: str, seconds: float = 4.0, runs: int = 7, warmup: int = 2) -> None:
    model = build_model(arch).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(1, int(seconds * 16000)) * 0.05
    with torch.inference_mode():
        sp, ns, vad = model(x)
        err = float((sp.sum(1) + ns - x).abs().max())
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(ts)
    rt = (seconds * 1000.0) / med
    print(
        f"{arch:10s} | params={n_params:5.2f}M | {seconds:.0f}s={med:6.1f} ms ({rt:4.1f}x RT) "
        f"| min={min(ts):5.1f} ms | mix_err={err:.1e} | vad={tuple(vad.shape)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark TinySep models on CPU")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--arch", nargs="*", default=list(ARCH_REGISTRY.keys()))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print(f"TinySep CPU Benchmark (threads={args.threads}, audio={args.seconds:.1f}s @ 16kHz FP32)")
    for arch in args.arch:
        benchmark_arch(arch, seconds=args.seconds, runs=args.runs)


if __name__ == "__main__":
    main()

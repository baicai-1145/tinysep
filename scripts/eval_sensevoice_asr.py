"""End-to-end Chinese Overlapping Speech Separation + funasr-mlx (SenseVoice FP16) ASR Benchmark.

Evaluates any TinySep checkpoint on a directory of overlapped mixtures (`zh_2p`, `zh_3p`)
and reports SI-SDRi + SenseVoice MLX FP16 CER (raw and VAD-gated).
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from tinysep import build_model, separate_audio
from tinysep.inference import apply_vad_gate

TAG_RE = re.compile(r"<\|[^|]*\|>")
PUNCT_RE = re.compile(r"[\s\.,!?;:'\"，。！？；：、（）()【】\[\]《》<>—\-…·]+")


def clean_text(text: str) -> str:
    return PUNCT_RE.sub("", TAG_RE.sub("", text or "")).strip().lower()


def edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ai == b[j - 1] else 1))
            prev = cur
    return dp[m]


def load_sp_vocab(bpe_path: Path) -> list[str]:
    """Zero-dependency protobuf reader for SentencePiece .model piece strings."""
    data = bpe_path.read_bytes()
    n, i, pieces = len(data), 0, []

    def read_varint(buf: bytes, pos: int):
        val = shift = 0
        while True:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, pos
            shift += 7

    while i < n:
        tag, i = read_varint(data, i)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, i = read_varint(data, i)
            sub = data[i : i + ln]
            i += ln
            if field == 1:
                j, piece = 0, ""
                while j < len(sub):
                    stag, j = read_varint(sub, j)
                    sf_num, sw = stag >> 3, stag & 7
                    if sw == 2:
                        sln, j = read_varint(sub, j)
                        if sf_num == 1:
                            piece = sub[j : j + sln].decode("utf-8", errors="replace")
                        j += sln
                    elif sw == 0:
                        _, j = read_varint(sub, j)
                    elif sw == 5:
                        j += 4
                    elif sw == 1:
                        j += 8
                    else:
                        break
                pieces.append(piece)
        elif wire == 0:
            _, i = read_varint(data, i)
        elif wire == 5:
            i += 4
        elif wire == 1:
            i += 8
        else:
            break
    return pieces


def sisdr(est: np.ndarray, ref: np.ndarray) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = (np.dot(est, ref) / (np.dot(ref, ref) + 1e-8)) * ref
    noise = est - proj
    return float(10.0 * np.log10((np.dot(proj, proj) + 1e-8) / (np.dot(noise, noise) + 1e-8)))


def best_pit_align(est4: np.ndarray, refs: list[np.ndarray], vad4: np.ndarray):
    k = len(refs)
    best_p, best_score = None, -1e9
    for p in itertools.permutations(range(est4.shape[0]), k):
        sc = sum(sisdr(est4[p[j]], refs[j]) for j in range(k))
        if sc > best_score:
            best_score, best_p = sc, p
    return [est4[best_p[j]] for j in range(k)], [vad4[best_p[j]] for j in range(k)]


def main() -> None:
    import mlx.core as mx
    from funasr_mlx.frontend import FbankConfig, WavFrontend
    from funasr_mlx.pipeline import load_model, read_config

    ap = argparse.ArgumentParser(description="Evaluate TinySep + funasr-mlx (SenseVoice) Chinese ASR CER")
    ap.add_argument("--arch", required=True, choices=["v11full", "v11ref", "v10ref", "v7max"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-root", required=True, help="Directory containing zh_2p/ and zh_3p/")
    ap.add_argument("--sensevoice-dir", required=True, help="Path to SenseVoice MLX weights directory")
    ap.add_argument("--bpe-model", required=True, help="Path to chn_jpn_yue_eng_ko_spectok.bpe.model")
    ap.add_argument("--cmvn", required=True, help="Path to am.mvn")
    ap.add_argument("--vad-gate", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)
    net = build_model(args.arch).eval()
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True), strict=True)

    sv_dir = Path(args.sensevoice_dir)
    cfg = read_config(sv_dir / "config.json")
    loaded = load_model(sv_dir, family="sensevoice", config=cfg)
    sv_model = loaded[0] if isinstance(loaded, tuple) else loaded
    opts = dict(cfg.get("frontend_conf") or {})
    opts.pop("cmvn_file", None)
    opts.setdefault("lfr_m", 7)
    opts.setdefault("lfr_n", 6)
    frontend = WavFrontend(FbankConfig.from_dict(opts), cmvn=Path(args.cmvn))
    vocab = load_sp_vocab(Path(args.bpe_model))

    def transcribe(wav: np.ndarray) -> str:
        feats = frontend(np.asarray(wav, dtype=np.float32))
        if feats.shape[0] == 0:
            return ""
        lengths = mx.array([feats.shape[0]], dtype=mx.int32)
        tids = sv_model.greedy_decode(feats[None], lengths)[0]
        if hasattr(tids, "tolist"):
            tids = tids.tolist()
        raw = "".join(vocab[int(t)] for t in tids if 0 < int(t) < len(vocab)).replace("▁", " ")
        return clean_text(raw)

    eval_root = Path(args.eval_root)
    report = {"arch": args.arch, "ckpt": args.ckpt}
    for name, k in [("zh_2p", 2), ("zh_3p", 3)]:
        gdir = eval_root / name
        if not (gdir / "meta.json").exists():
            continue
        meta = json.loads((gdir / "meta.json").read_text())
        ref_chars = sep_errs = vad_errs = good = exact = total = 0
        sisdris = []
        for item in meta:
            idx = item["id"]
            mix, _ = sf.read(str(gdir / f"{idx:03d}_mix.wav"), dtype="float32")
            refs = [sf.read(str(gdir / f"{idx:03d}_ref{j}.wav"), dtype="float32")[0] for j in range(k)]
            res = separate_audio(mix, net, device="cpu")
            al, al_vad = best_pit_align(res.speech, refs, res.vad_probs)
            for j in range(k):
                sisdris.append(sisdr(al[j], refs[j]) - sisdr(mix, refs[j]))
                ref_txt = transcribe(refs[j])
                if len(ref_txt) < 2:
                    continue
                e = edit_distance(ref_txt, transcribe(al[j]))
                ref_chars += len(ref_txt)
                sep_errs += e
                total += 1
                if e == 0:
                    exact += 1
                if e / len(ref_txt) <= 0.15:
                    good += 1
                if args.vad_gate:
                    vad_errs += edit_distance(ref_txt, transcribe(apply_vad_gate(al[j], al_vad[j])))
        entry = {
            "utts": total,
            "sisdri_db": round(float(np.mean(sisdris)), 2),
            "sep_cer_pct": round(sep_errs / max(ref_chars, 1) * 100, 2),
            "usable_le15pct": f"{good}/{total}",
            "exact": f"{exact}/{total}",
        }
        if args.vad_gate:
            entry["vad_gated_cer_pct"] = round(vad_errs / max(ref_chars, 1) * 100, 2)
        report[name] = entry
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

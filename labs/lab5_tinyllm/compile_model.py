"""The "compiler": turn a trained float model into what the accelerator needs.

    1. quantize every linear layer to W4 (group-wise scales)       -> common/quant.py
    2. lay the weights out as beats, in the order the DMA streams   -> weights.hex   (the "bitstream data")
    3. record where each layer lives and how to launch it           -> manifest.json (the "program")

A production FPGA LLM compiler does the same three jobs, plus tiling for wide/tall matrices,
spreading weights across HBM channels, and scheduling instructions to overlap transfers.

    python compile_model.py          # writes build/weights.hex and build/manifest.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from common.quant import weight_beats  # noqa: E402
from tinyllm import QuantizedModel, linear_names, load  # noqa: E402

P = 16          # lanes: must match the RTL parameter
G = 32          # quantization group size
BUILD = HERE / "build"


def compile_model(weights_path: str | None = None, out_dir: Path = BUILD) -> dict:
    cfg, vocab, params = load(weights_path) if weights_path else load()
    qm = QuantizedModel(params, cfg, G=G)
    out_dir.mkdir(exist_ok=True)

    manifest = {"P": P, "G": G, "layers": {}}
    beat_w_hex = (16 + 4 * P) // 4                       # hex digits per beat line
    addr = 0
    with open(out_dir / "weights.hex", "w") as f:
        for name in linear_names(cfg):
            q, m, S = qm.layers[name]
            N, K = q.shape
            beats = weight_beats(q, m, P, G)
            for w, scale in beats:
                f.write(f"{(scale << (4 * P)) | w:0{beat_w_hex}x}\n")   # {scale, weights}
            manifest["layers"][name] = dict(base=addr, beats=len(beats), rows=N, K=K,
                                            kb=K // P, gb=G // P, S=S)
            addr += len(beats)
    manifest["total_beats"] = addr
    manifest["weight_bytes"] = addr * 4 * P // 8         # int4 payload streamed per decode step
    manifest["stream_bytes"] = addr * (16 + 4 * P) // 8  # incl. the 16-bit scale field on every beat
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    man = compile_model()
    print(f"{len(man['layers'])} layers, {man['total_beats']} beats per token: "
          f"{man['weight_bytes'] / 1024:.1f} KiB of int4 weights "
          f"({man['stream_bytes'] / 1024:.1f} KiB on the wire incl. scale fields)")
    for name, L in man["layers"].items():
        print(f"  {name:14s} base={L['base']:5d} beats={L['beats']:5d}  {L['rows']:3d} x {L['K']:3d}")
    print("wrote", os.path.relpath(BUILD / "weights.hex"), "and", os.path.relpath(BUILD / "manifest.json"))

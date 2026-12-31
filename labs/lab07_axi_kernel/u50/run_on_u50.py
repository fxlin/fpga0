"""Run Lab 7's W4A8 GEMV kernel (HLS or RTL .xclbin) on a real Alveo U50 via XRT/pyxrt.

Prerequisite: gemv_w4a8_kernel.xclbin (HLS) or gemv_w4a8_kernel_rtl.xclbin (RTL) built with
build_u50_xclbin.sh / build_u50_rtl_xclbin.sh, and `python3 common/tinyllm/compile_model.py` run once.

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab07_axi_kernel/u50/run_on_u50.py \
        --xclbin /data00/scratch/ido/u50_llm/gemv_w4a8_kernel.xclbin \
        --prompt "ROMEO:" --n-new 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/xilinx/xrt/python")  # -I ignores PYTHONPATH

import numpy as np  # noqa: E402
import pyxrt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TINYLLM = ROOT / "common" / "tinyllm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TINYLLM))

from common.quant import act_words, dequant_output, gemv_w4a8_golden, quantize_act_int8  # noqa: E402
from tinyllm import GoldenW4A8Backend, QuantizedModel, TinyLLM, generate, load  # noqa: E402

WMEM_WORDS = 8192
MAX_K_BEATS = 16
MAX_ROWS = 512


class U50GemvLinear:
    def __init__(self, krnl, bo_wmem, bo_act, bo_y, man: dict, qm: QuantizedModel, verify: bool = True):
        self.krnl = krnl
        self.bo_wmem = bo_wmem
        self.bo_act = bo_act
        self.bo_y = bo_y
        self.man = man
        self.qm = qm
        self.verify = verify
        self.calls = 0
        self.mismatches = 0
        self.t_kernel_s = 0.0
        self.t_sync_h2d_s = 0.0
        self.t_sync_d2h_s = 0.0

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        L = self.man["layers"][name]
        q, m, S = self.qm.layers[name]
        xq, sx = quantize_act_int8(x)

        words = act_words(xq, self.man["P"])
        act_buf = bytearray(len(words) * 16)
        for i, w in enumerate(words):
            act_buf[16 * i:16 * (i + 1)] = int(w).to_bytes(16, "little")

        t0 = time.perf_counter()
        self.bo_act.write(bytes(act_buf), 0)
        self.bo_act.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(act_buf), 0)
        t1 = time.perf_counter()

        run = self.krnl(
            self.bo_wmem,
            self.bo_act,
            self.bo_y,
            int(L["base"]),
            int(L["beats"]),
            int(L["rows"]),
            int(L["kb"]),
            int(L["gb"]),
        )
        state = run.wait()
        t2 = time.perf_counter()
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"kernel call {name} ended in state {state}")

        out_bytes = L["rows"] * 8
        self.bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, out_bytes, 0)
        y_int = np.frombuffer(self.bo_y.read(out_bytes, 0), dtype=np.int64).copy()
        t3 = time.perf_counter()

        self.t_sync_h2d_s += t1 - t0
        self.t_kernel_s += t2 - t1
        self.t_sync_d2h_s += t3 - t2
        self.calls += 1

        if self.verify and not np.array_equal(y_int, gemv_w4a8_golden(q, m, xq, self.qm.G)):
            self.mismatches += 1
        return dequant_output(y_int, S, sx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", default="/data00/scratch/ido/u50_llm/gemv_w4a8_kernel.xclbin")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--n-new", type=int, default=60)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    prompt = args.prompt.replace("\\n", "\n") + "\n"

    man = json.loads((TINYLLM / "build" / "manifest.json").read_text())
    cfg, vocab, params = load()
    qm = QuantizedModel(params, cfg, G=man["G"])

    # Pack weights.hex (80-bit beats) into 128-bit little-endian mem_word_t array in HBM2
    lines = (TINYLLM / "build" / "weights.hex").read_text().split()
    assert len(lines) <= WMEM_WORDS
    wbuf = bytearray(WMEM_WORDS * 16)
    for i, line in enumerate(lines):
        wbuf[16 * i:16 * (i + 1)] = int(line, 16).to_bytes(16, "little")

    dev = pyxrt.device(args.device)
    xclbin = pyxrt.xclbin(args.xclbin)
    uuid = dev.load_xclbin(xclbin)
    print(f"loaded {args.xclbin} (uuid={uuid.to_string()})")

    krnl = pyxrt.kernel(dev, uuid, "gemv_w4a8_kernel", pyxrt.kernel.shared)
    bo_wmem = pyxrt.bo(dev, len(wbuf), pyxrt.bo.normal, krnl.group_id(0))
    bo_act = pyxrt.bo(dev, MAX_K_BEATS * 16, pyxrt.bo.normal, krnl.group_id(1))
    bo_y = pyxrt.bo(dev, MAX_ROWS * 8, pyxrt.bo.normal, krnl.group_id(2))

    t0 = time.perf_counter()
    bo_wmem.write(bytes(wbuf), 0)
    bo_wmem.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(wbuf), 0)
    wload_s = time.perf_counter() - t0
    print(f"loaded {len(lines)} weight beats ({len(wbuf) // 1024} KiB padded) into HBM2 in {wload_s * 1e3:.2f} ms")

    backend = U50GemvLinear(krnl, bo_wmem, bo_act, bo_y, man, qm, verify=not args.no_verify)
    t0 = time.perf_counter()
    text = generate(TinyLLM(cfg, params, backend), vocab, prompt, args.n_new)
    wall_s = time.perf_counter() - t0
    n_tok = len(prompt) + args.n_new
    golden = generate(TinyLLM(cfg, params, GoldenW4A8Backend(qm)), vocab, prompt, args.n_new)

    print(f"U50    : {text!r}")
    print(f"golden : {golden!r}")
    print(f"{backend.calls} GEMV calls, {backend.mismatches} mismatches vs golden")
    print(f"kernel wait / token  : {backend.t_kernel_s / n_tok * 1e3:.3f} ms "
          f"({backend.t_kernel_s / backend.calls * 1e6:.1f} us/call)")
    print(f"H2D act sync / token : {backend.t_sync_h2d_s / n_tok * 1e3:.3f} ms")
    print(f"D2H out sync / token : {backend.t_sync_d2h_s / n_tok * 1e3:.3f} ms")
    print(f"wall time / token    : {wall_s / n_tok * 1e3:.3f} ms  (incl. Python + verify={not args.no_verify})")
    sys.exit(0 if text == golden and backend.mismatches == 0 else 1)


if __name__ == "__main__":
    main()

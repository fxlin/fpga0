"""Run the tiny LLM on the real FPGA in an AWS F2 instance.

Prerequisites (see the Lab 9 README): AFI built from cl_llm and loaded into slot 0, aws-fpga SDK
installed (`source sdk_setup.sh`), and `python3 ../lab5_gemv_coprocessor/compile_model.py` run once.

    sudo -E python3 host/run_on_f2.py --prompt "ROMEO:" --n-new 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from accel_driver import LAB5, AccelLinear, LlmAccel  # noqa: E402
from f2_bar import F2Bar  # noqa: E402
from tinyllm import GoldenW4A8Backend, QuantizedModel, TinyLLM, generate, load  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--n-new", type=int, default=60)
    ap.add_argument("--no-verify", action="store_true", help="skip the per-GEMV golden check")
    args = ap.parse_args()
    prompt = args.prompt.replace("\\n", "\n") + "\n"

    man = json.loads((LAB5 / "build" / "manifest.json").read_text())
    cfg, vocab, params = load()
    qm = QuantizedModel(params, cfg, G=man["G"])

    bar = F2Bar(slot=args.slot)
    accel = LlmAccel(bar, man)
    accel.check()
    secs = accel.load_weights(LAB5 / "build" / "weights.hex")
    print(f"loaded {man['total_beats']} weight beats in {secs:.2f} s")

    backend = AccelLinear(accel, qm, verify=not args.no_verify)
    t0 = time.time()
    text = generate(TinyLLM(cfg, params, backend), vocab, prompt, args.n_new)
    wall = time.time() - t0
    n_tok = len(prompt) + args.n_new
    golden = generate(TinyLLM(cfg, params, GoldenW4A8Backend(qm)), vocab, prompt, args.n_new)

    print(f"FPGA   : {text!r}")
    print(f"golden : {golden!r}")
    print(f"{accel.calls} GEMV calls, {backend.mismatches} mismatches vs golden")
    print(f"engine time / token  : {accel.engine_cycles / n_tok:,.0f} cycles "
          f"= {accel.engine_cycles / n_tok / 250e6 * 1e6:.1f} us at 250 MHz")
    print(f"wall time / token    : {wall / n_tok * 1e3:.2f} ms  (dominated by PCIe register round trips)")
    bar.close()
    sys.exit(0 if text == golden and backend.mismatches == 0 else 1)


if __name__ == "__main__":
    main()

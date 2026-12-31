"""Lab 6: synthesize the GEMV engine and place-and-route it, using only open-source tools.

  Part A  Yosys -> AMD UltraScale+ primitives  : how many LUTs / flip-flops / DSPs does P lanes cost?
  Part B  Yosys + nextpnr -> Lattice ECP5-85K  : real placement, routing and timing (Fmax).
                                                 Compares REG_PROD=0 vs 1 (Lab 3's pipeline register).

Tools: pip install yowasp-yosys yowasp-nextpnr-ecp5   (WebAssembly builds; run on macOS/Linux/Windows)
       or the native yosys / nextpnr-ecp5 from OSS CAD Suite / Homebrew (set YOSYS=yosys etc.)

    python run_synth.py            # everything (~5 min)
    python run_synth.py --quick    # P=16 only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
YOSYS = os.getenv("YOSYS", "yowasp-yosys")
NEXTPNR = os.getenv("NEXTPNR_ECP5", "yowasp-nextpnr-ecp5")
ENGINE = "../../labs/lab03_gemv/rtl/gemv_w4a8.sv"   # paths relative to HERE


def sh(cmd: list[str], log: Path) -> None:
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}), see {log}: {' '.join(cmd)}")


def yosys_xilinx(P: int, nodsp: bool = False) -> dict:
    tag = f"P{P}" + ("_nodsp" if nodsp else "")
    script = BUILD / f"xcup_{tag}.ys"
    script.write_text(f"""
read_verilog -sv {ENGINE}
chparam -set P {P} -set MAX_K_BEATS 16 gemv_w4a8
synth_xilinx -family xcup -top gemv_w4a8 -flatten {'-nodsp' if nodsp else ''}
tee -q -o build/xcup_{tag}_stat.json stat -json
""")
    sh([YOSYS, "-q", f"build/{script.name}"], BUILD / f"xcup_{tag}.log")
    cells = json.loads((BUILD / f"xcup_{tag}_stat.json").read_text())["modules"]["\\gemv_w4a8"]["num_cells_by_type"]
    pick = lambda pred: sum(n for c, n in cells.items() if pred(c))  # noqa: E731
    return dict(
        P=P, nodsp=nodsp,
        LUT=pick(lambda c: c.startswith("LUT")),
        LUTRAM=pick(lambda c: c.startswith("RAM") or c.startswith("SRL")),
        FF=pick(lambda c: c.startswith("FD")),
        CARRY=pick(lambda c: c.startswith("CARRY")),
        DSP=pick(lambda c: c.startswith("DSP")),
    )


def ecp5_fmax(P: int, reg_prod: int) -> tuple[float, str]:
    tag = f"P{P}_rp{reg_prod}"
    script = BUILD / f"ecp5_{tag}.ys"
    script.write_text(f"""
read_verilog -sv {ENGINE} rtl/timing_harness.sv
chparam -set P {P} -set REG_PROD {reg_prod} timing_harness
synth_ecp5 -top timing_harness -json build/ecp5_{tag}.json
""")
    sh([YOSYS, "-q", f"build/{script.name}"], BUILD / f"ecp5_{tag}_yosys.log")
    log = BUILD / f"ecp5_{tag}_pnr.log"
    sh([NEXTPNR, "--85k", "--package", "CABGA381", "--json", f"build/ecp5_{tag}.json",
        "--freq", "200", "--seed", "1", "--timing-allow-fail"], log)
    text = log.read_text()
    fmax = float(re.findall(r"Max frequency for clock .*?: ([\d.]+) MHz", text)[-1])
    # first source and last sink of the critical path, for the README discussion
    crit = re.search(r"Critical path report for clock.*?Source (\S+).*?Sink (\S+)", text, re.S)
    return fmax, (crit.group(1) if crit else "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    BUILD.mkdir(exist_ok=True)
    lanes = [16] if args.quick else [8, 16, 32, 64]
    lines = ["## Part A: Yosys synthesis for AMD UltraScale+ (xcup), resource estimate", "",
             "| P (lanes) | DSP48E2 | LUT | LUTRAM/SRL | FF | CARRY |", "|---|---|---|---|---|---|"]
    for P in lanes:
        t = time.time()
        r = yosys_xilinx(P)
        lines.append(f"| {P} | {r['DSP']} | {r['LUT']} | {r['LUTRAM']} | {r['FF']} | {r['CARRY']} |")
        print(lines[-1], f"({time.time() - t:.0f}s)")
    r = yosys_xilinx(16, nodsp=True)
    lines += ["", f"P=16 with `-nodsp` (multipliers built from LUTs): DSP48E2={r['DSP']}, LUT={r['LUT']}, "
              f"FF={r['FF']}, CARRY={r['CARRY']}", ""]
    print(lines[-2])
    lines += ["## Part B: nextpnr place-and-route on Lattice ECP5-85K, P=16", "",
              "| REG_PROD | Fmax (MHz) | critical path starts at |", "|---|---|---|"]
    for rp in (0, 1):
        t = time.time()
        fmax, src = ecp5_fmax(16, rp)
        lines.append(f"| {rp} | {fmax:.1f} | `{src}` |")
        print(lines[-1], f"({time.time() - t:.0f}s)")
    (BUILD / "results.md").write_text("\n".join(lines) + "\n")
    print("wrote", BUILD / "results.md")


if __name__ == "__main__":
    main()

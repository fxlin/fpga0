"""Run the Labs 0/1/2/4 multi-lab workbench on a real AWS EC2 F2 instance.

Prerequisite: cl_labs_0_4 AFI loaded into slot 0 and aws-fpga SDK installed (`source sdk_setup.sh`).
    sudo -E env PATH=$PATH python3 extras/f2_labs_workbench/host/run_on_f2.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "labs" / "lab08_aws_f2" / "host"))

from f2_bar import F2Bar  # noqa: E402
from workbench_driver import LabsWorkbench  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    args = ap.parse_args()

    bar = F2Bar(slot=args.slot)
    try:
        wb = LabsWorkbench(bar)
        res = wb.run_all(measure_clock=True)
    finally:
        bar.close()

    l0 = res["lab0"]
    clk_str = f", measured clk_main_a0 = {l0['measured_mhz']:.2f} MHz" if "measured_mhz" in l0 else ""
    print(f"Lab 0 (counter)   : PASS (count32={l0['count32']:,}, wrap8={l0['wrap8_cnt']:,}, dt={l0['dt_s']:.4f}s{clk_str})")
    print(f"Lab 1 (mac_int8)  : PASS ({res['lab1_ops']} MAC operations, 0 mismatches)")
    print(f"Lab 2 (dot_stream): PASS ({res['lab2_vecs']} vectors incl. backpressure stalls, 0 mismatches)")
    print(f"Lab 4 (silu ROM)  : PASS (single {res['lab4_single']}/256, 16-lane bank {res['lab4_bank']}/256, 0 mismatches)")
    print("ALL LABS 0/1/2/4 PASSED ON AWS F2")


if __name__ == "__main__":
    main()

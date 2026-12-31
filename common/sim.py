"""Tiny wrapper around cocotb's Python runner so every lab is run the same way:

    python labs/lab01_mac/test_mac.py          # build + simulate one lab
    pytest labs/                              # run every lab

Set SIM=icarus to use Icarus Verilog instead of Verilator, WAVES=1 to dump an FST waveform.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(lab_dir: str | Path, toplevel: str, sources: list[str], test_module: str,
        parameters: dict | None = None, extra_env: dict | None = None, build_tag: str = "") -> None:
    from cocotb_tools.runner import get_runner

    lab_dir = Path(lab_dir).resolve()
    sim = os.getenv("SIM", "verilator")
    waves = os.getenv("WAVES", "0") == "1"
    build_args = []
    if sim == "verilator":
        # -Wall: show every lint warning. Lint warnings are free bug reports; read them.
        build_args = ["-Wall", "-Wno-DECLFILENAME", "-Wno-UNUSEDPARAM"]
        if sys.platform == "darwin":
            # Homebrew's Verilator bottle leaves the C++ standard to the compiler's default, and
            # Apple clang <= 16 defaults to C++98; Verilator's runtime needs C++14 or newer.
            build_args += ["-CFLAGS", "-std=gnu++20"]
        if waves:
            build_args += ["--trace-fst", "--trace-structs"]
    build_dir = lab_dir / "sim_build" / (sim + (f"_{build_tag}" if build_tag else ""))

    # make `common` importable from the test module that cocotb loads
    env = {"PYTHONPATH": os.pathsep.join([str(ROOT), str(lab_dir), os.environ.get("PYTHONPATH", "")])}
    env.update(extra_env or {})
    os.environ["PYTHONPATH"] = env["PYTHONPATH"]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    runner = get_runner(sim)
    runner.build(
        sources=[lab_dir / s if not Path(s).is_absolute() else Path(s) for s in sources],
        hdl_toplevel=toplevel,
        parameters=parameters or {},
        build_args=build_args,
        build_dir=build_dir,
        waves=waves,
        always=True,
        timescale=("1ns", "1ps"),
    )
    results = runner.test(
        hdl_toplevel=toplevel,
        test_module=test_module,
        test_dir=lab_dir,
        build_dir=build_dir,
        waves=waves,
        extra_env=env,
    )
    # results is the path to a JUnit XML file; fail loudly if any test failed
    from cocotb_tools.runner import get_results
    total, failed = get_results(results)
    if failed:
        raise AssertionError(f"{failed} of {total} cocotb tests FAILED")

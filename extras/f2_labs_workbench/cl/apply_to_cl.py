"""Turn a fresh CL made from AWS's CL_TEMPLATE into the multi-lab F2 workbench (Labs 0, 1, 2, 4).

    cd $AWS_FPGA_REPO_DIR/hdk/cl/examples
    ./create_new_cl.py --new_cl_name cl_labs_0_4
    export CL_DIR=$PWD/cl_labs_0_4
    python3 <this repo>/extras/f2_labs_workbench/cl/apply_to_cl.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent
ROOT = WB.parent.parent
LABS = ROOT / "labs"

FILES = [
    LABS / "lab00_counter" / "rtl" / "counter.sv",
    LABS / "lab01_mac" / "rtl" / "mac_int8.sv",
    LABS / "lab02_dot" / "rtl" / "dot_stream.sv",
    LABS / "lab04_silu" / "rtl" / "silu_lut.sv",
    WB / "rtl" / "labs_workbench_axil.sv",
    HERE / "cl_labs_0_4_hookup.svh",
]

BLOCK = re.compile(r"[ \t]*always_comb\s+begin\b(?P<body>.*?)\bend\b[ \t]*\n", re.S)
ASSIGN = re.compile(r"(\w+)\s*(?:\[[^\]]*\])?\s*=")


def patch_top(top: Path) -> None:
    src = top.read_text()
    if "cl_labs_0_4_hookup.svh" in src:
        print(f"{top.name}: already patched")
        return
    spans = []
    for m in BLOCK.finditer(src):
        lhs = ASSIGN.findall(m.group("body"))
        if lhs and all(name.startswith("cl_ocl_") for name in lhs):
            start = m.start()
            prev = src.rfind("\n", 0, start - 1) + 1
            if src[prev:start].strip().startswith("//"):
                start = prev
            spans.append((start, m.end()))
    if not spans:
        sys.exit(f"ERROR: no OCL tie-off blocks found in {top}; was it made from CL_TEMPLATE?")
    out, last = [], 0
    for i, (a, b) in enumerate(spans):
        out.append(src[last:a])
        if i == 0:
            out.append(
                '  // ---- Multi-lab workbench (Labs 0, 1, 2, 4) on OCL AXI-Lite\n'
                '  `include "cl_labs_0_4_hookup.svh"\n'
            )
        last = b
    out.append(src[last:])
    top.write_text("".join(out))
    print(f"{top.name}: removed {len(spans)} OCL tie-off block(s), included cl_labs_0_4_hookup.svh")


def ensure_rom() -> Path:
    lab4 = LABS / "lab04_silu"
    rom = lab4 / "silu_rom.hex"
    if not rom.exists():
        subprocess.run([sys.executable, str(lab4 / "gen_silu_rom.py")], check=True)
    return rom


def patch_encrypt_tcl(cl_dir: Path) -> None:
    enc = cl_dir / "build" / "scripts" / "encrypt.tcl"
    if not enc.exists():
        print(f"note: {enc} not found (skipping encrypt.tcl patch)")
        return
    src = enc.read_text()
    marker = "# ---- f2_labs_workbench: copy silu_rom.hex"
    if marker in src:
        print("encrypt.tcl: already patched")
        return
    if "src_post_enc_dir" in src:
        snippet = (
            f"\n{marker}\n"
            "file copy -force ${CL_DIR}/build/scripts/silu_rom.hex ${src_post_enc_dir}/silu_rom.hex\n"
        )
        enc.write_text(src + snippet)
        print("encrypt.tcl: appended copy of silu_rom.hex -> ${src_post_enc_dir}")
    elif "TARGET_DIR" in src:
        snippet = (
            f"\n{marker}\n"
            "file copy -force ${CL_DIR}/build/scripts/silu_rom.hex $TARGET_DIR/silu_rom.hex\n"
        )
        enc.write_text(src + snippet)
        print("encrypt.tcl: appended copy of silu_rom.hex -> $TARGET_DIR")
    else:
        print("WARNING: encrypt.tcl defines neither src_post_enc_dir nor TARGET_DIR; inspect manually!")


def patch_synth_tcl(cl_dir: Path) -> None:
    synth = cl_dir / "build" / "scripts" / f"synth_{cl_dir.name}.tcl"
    if not synth.exists():
        print(f"note: {synth} not found (skipping synth tcl patch)")
        return
    src = synth.read_text()
    marker = "# ---- f2_labs_workbench: read_mem silu_rom.hex"
    if marker in src:
        print(f"{synth.name}: already patched")
        return
    target = "read_verilog -sv [glob ${src_post_enc_dir}/*.{s,}v]"
    snippet = f"\n{marker}\nread_mem ${{src_post_enc_dir}}/silu_rom.hex\n"
    if target in src:
        synth.write_text(src.replace(target, target + snippet, 1))
        print(f"{synth.name}: added read_mem silu_rom.hex")
    else:
        print(f"WARNING: expected anchor not found in {synth.name}; inspect manually!")


def main() -> None:
    cl_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CL_DIR", "")).resolve()
    name = cl_dir.name
    top = cl_dir / "design" / f"{name}.sv"
    if not top.exists():
        sys.exit(f"ERROR: {top} not found. Set CL_DIR to a CL created with create_new_cl.py")

    rom = ensure_rom()
    for f in FILES:
        shutil.copy(f, cl_dir / "design" / f.name)
        print(f"copied {f.name} -> design/")

    # Do NOT place silu_rom.hex in design/ because generate_sim_file_list.py feeds every file in
    # design/ to xvlog! Keep it in build/scripts/ (encrypt.tcl copies it to src_post_encryption/)
    # and in verif/scripts/ + the xsim run directory so $readmemh resolves at simulation time.
    rom_in_design = cl_dir / "design" / "silu_rom.hex"
    if rom_in_design.exists():
        rom_in_design.unlink()
    for dst in (
        cl_dir / "verif" / "scripts",
        cl_dir / "build" / "scripts",
        cl_dir / "verif" / "sim" / "xsim" / "cl_labs_0_4_smoke_test_sv",
    ):
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(rom, dst / "silu_rom.hex")
        print(f"copied silu_rom.hex -> {dst.relative_to(cl_dir)}/")

    patch_top(top)
    patch_encrypt_tcl(cl_dir)
    patch_synth_tcl(cl_dir)

    tests = cl_dir / "verif" / "tests"
    if tests.exists():
        shutil.copy(HERE / "cl_labs_0_4_smoke_test.sv", tests / "cl_labs_0_4_smoke_test.sv")
        mk = cl_dir / "verif" / "scripts" / "Makefile.tests"
        if mk.exists() and "cl_labs_0_4_smoke_test" not in mk.read_text():
            with open(mk, "a") as f:
                f.write("\ncl_labs_0_4_smoke_test: TEST=cl_labs_0_4_smoke_test\ncl_labs_0_4_smoke_test: all\n")
        print("added verif/tests/cl_labs_0_4_smoke_test.sv (make cl_labs_0_4_smoke_test)")


if __name__ == "__main__":
    main()

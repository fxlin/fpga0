"""Turn a fresh CL made from AWS's CL_TEMPLATE into the Lab 9 LLM accelerator CL.

    cd $AWS_FPGA_REPO_DIR/hdk/cl/examples
    ./create_new_cl.py --new_cl_name cl_llm
    export CL_DIR=$PWD/cl_llm
    python3 <this repo>/extras/f2_axil_bram/cl/apply_to_cl.py          # uses $CL_DIR

What it does (and nothing else):
  1. copies gemv_w4a8.sv, llm_accel_axil.sv and cl_llm_hookup.svh into $CL_DIR/design/
  2. in $CL_DIR/design/<cl_name>.sv, deletes the always_comb blocks that tie the OCL outputs
     (cl_ocl_*) to 0, and puts `include "cl_llm_hookup.svh"` in their place
  3. copies the smoke test into $CL_DIR/verif/tests/ and registers it in Makefile.tests
AWS's own files are edited in place, not redistributed; run it again on a fresh CL if needed.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[1]
FILES = [ROOT / "labs" / "lab03_gemv" / "rtl" / "gemv_w4a8.sv", LAB / "rtl" / "llm_accel_axil.sv",
         HERE / "cl_llm_hookup.svh"]

BLOCK = re.compile(r"[ \t]*always_comb\s+begin\b(?P<body>.*?)\bend\b[ \t]*\n", re.S)
ASSIGN = re.compile(r"(\w+)\s*(?:\[[^\]]*\])?\s*=")


def patch_top(top: Path) -> None:
    src = top.read_text()
    if "cl_llm_hookup.svh" in src:
        print(f"{top.name}: already patched")
        return
    spans = []
    for m in BLOCK.finditer(src):
        lhs = ASSIGN.findall(m.group("body"))
        if lhs and all(name.startswith("cl_ocl_") for name in lhs):
            start = m.start()
            # also remove the template's comment line directly above the block, if any
            prev = src.rfind("\n", 0, start - 1) + 1
            if src[prev:start].strip().startswith("//"):
                start = prev
            spans.append((start, m.end()))
    if len(spans) == 0:
        sys.exit(f"ERROR: no OCL tie-off blocks found in {top}; was it made from CL_TEMPLATE?")
    out, last = [], 0
    for i, (a, b) in enumerate(spans):
        out.append(src[last:a])
        if i == 0:
            out.append('  // ---- Lab 9: LLM accelerator on the OCL AXI-Lite interface (replaces the OCL tie-offs)\n'
                       '  `include "cl_llm_hookup.svh"\n')
        last = b
    out.append(src[last:])
    top.write_text("".join(out))
    print(f"{top.name}: removed {len(spans)} OCL tie-off block(s), included cl_llm_hookup.svh")


def main() -> None:
    cl_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CL_DIR", "")).resolve()
    name = cl_dir.name
    top = cl_dir / "design" / f"{name}.sv"
    if not top.exists():
        sys.exit(f"ERROR: {top} not found. Set CL_DIR to a CL created with create_new_cl.py")
    for f in FILES:
        shutil.copy(f, cl_dir / "design" / f.name)
        print(f"copied {f.name} -> design/")
    patch_top(top)

    tests = cl_dir / "verif" / "tests"
    if tests.exists():
        shutil.copy(HERE / "cl_llm_smoke_test.sv", tests / "cl_llm_smoke_test.sv")
        mk = cl_dir / "verif" / "scripts" / "Makefile.tests"
        if mk.exists() and "cl_llm_smoke_test" not in mk.read_text():
            with open(mk, "a") as f:
                f.write("\ncl_llm_smoke_test: TEST=cl_llm_smoke_test\ncl_llm_smoke_test: all\n")
        print("added verif/tests/cl_llm_smoke_test.sv (make TEST=cl_llm_smoke_test)")


if __name__ == "__main__":
    main()

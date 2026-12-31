# f2_labs_workbench · Labs 0, 1, 2, and 4 on AWS EC2 F2

Packs the **unmodified** RTL modules from Labs 0, 1, 2, and 4 behind one 32-bit AXI4-Lite slave
(`labs_workbench_axil.sv`) wired to the AWS F2 shell's OCL interface (PCIe AppPF BAR0). Bundling
all four labs into a single Custom Logic avoids paying the ~15–25 min AFI generation wait four
separate times.

## Modules instantiated

| Lab | Module (unmodified) | Instance(s) | What is tested on real F2 hardware |
|---|---|---|---|
| 0 | `labs/lab00_counter/rtl/counter.sv` | `WIDTH=32`, `WIDTH=8` | single-cycle step, free-run, 8-bit wrap counter, live `clk_main_a0` frequency measurement |
| 1 | `labs/lab01_mac/rtl/mac_int8.sv` | `u_mac` | signed corner cases (`-128*-128`, `-7*13+5*-3`), `clear`, 128 randomized MACs |
| 2 | `labs/lab02_dot/rtl/dot_stream.sv` | `P=8` | multi-beat streaming dot products + live `out_ready` backpressure stall/resume |
| 4 | `labs/lab04_silu/rtl/silu_lut.sv` | `silu_lut` + `silu_bank` (`P=16`) | all 256 Q3.4→Q7.8 entries through both the single ROM and all 16 replicated lanes |

## Register map (byte offsets)

See header of [`rtl/labs_workbench_axil.sv`](rtl/labs_workbench_axil.sv):
- `0x000` `ID` (`"LABS"` = `0x4C414253`), `0x004` `CAPS` (`0x00100820`), `0x008` `SCRATCH` (RW)
- `0x100`..`0x10C` Lab 0 (`CTRL`, `COUNT32`, `COUNT8`, `WRAP8_CNT`)
- `0x200`..`0x208` Lab 1 (`PUSH`, `ACC`, `RST`)
- `0x300`..`0x318` Lab 2 (`A0`, `A1`, `B0`, `B1`, `PUSH`, `STATUS`, `OUT` pops result)
- `0x400`..`0x43C` Lab 4 (`SINGLE_X`, `SINGLE_Y`, `STATUS`, `BANK_X0..3`, `BANK_Y0..7`)

## Commands

```bash
# Local verification
./run_sim.sh                                       # Verilator (or SIM=xsim with Vivado)
pytest test_workbench_driver.py                    # cocotb + Verilator host-driver check
./run_impl.sh                                      # Vivado OOC synth + P&R (default U55C)

# AWS F2 CL integration (inside $AWS_FPGA_REPO_DIR/hdk/cl/examples)
./create_new_cl.py --new_cl_name cl_labs_0_4
export CL_DIR=$PWD/cl_labs_0_4
python3 ~/fpga-llm-101/extras/f2_labs_workbench/cl/apply_to_cl.py
cd $CL_DIR/verif/scripts && make cl_labs_0_4_smoke_test
cd $CL_DIR/build/scripts && ./aws_build_dcp_from_cl.py -c cl_labs_0_4 --mode small_shell

# On f2.6xlarge (after source ~/aws-fpga/sdk_setup.sh)
sudo fpga-load-local-image -S 0 -I agfi-0b7f90b2ffb3eb6cd
sudo -E env PATH=$PATH python3 extras/f2_labs_workbench/host/run_on_f2.py
```

Note on `$readmemh("silu_rom.hex")` in AWS HDK v2.4: `apply_to_cl.py` deliberately keeps
`silu_rom.hex` **out** of `design/` (because `generate_sim_file_list.py` feeds every file in
`design/` to `xvlog`). Instead it places `silu_rom.hex` in `build/scripts/`, patches `encrypt.tcl`
to copy it into `${src_post_enc_dir}/`, adds `read_mem ${src_post_enc_dir}/silu_rom.hex` to
`synth_<cl>.tcl`, and copies it to `verif/scripts/` and the `xsim` run directory.

## Verified results (2026-12-24)

| Environment | Result |
|---|---|
| Mac (Verilator 5.054 + cocotb) | `tb_workbench.sv` `TEST PASSED` (0 warnings in RTL); `test_workbench_driver.py` passed |
| `akita-fpga-va` (Vivado 2025.2 `xsim`) | `TEST PASSED` (730 ms CPU) |
| `akita-fpga-va` (KU5P OOC @ 4.0 ns) | **WNS +1.394 ns** (Fmax 384 MHz), 1,091 LUT, 750 FF, 0 DSP, 9 RAMB18E2 (4.5 RAMB36); unencrypted DCP `INIT_00`/`INIT_01` confirmed exact SiLU table |
| AWS `r8a.4xlarge` (HDK `xsim` BFM) | `cl_labs_0_4_smoke_test` **TEST PASSED** (incl. `silu(+1.0)=0xbb`, `silu(-1.0)=0xffffffbb`) |
| AWS `r8a.4xlarge` (VU47P `small_shell` DCP) | **582 s** wall, **10.8 MiB** tarball, post-route slack **+0.711 ns** @ 250 MHz, 9 RAMB18E2, 0 DSP, 0 `.VIOLATED` |
| AWS `f2.6xlarge` (`us-west-2c`, `agfi-0b7f90b2ffb3eb6cd`) | Loaded in **6.386 s**; **ALL LABS 0/1/2/4 PASSED**, 0 mismatches, measured **`clk_main_a0 = 250.00 MHz`** |

Measured F2 stdout:
```
Lab 0 (counter)   : PASS (count32=50,026,681, wrap8=195,416, dt=0.2001s, measured clk_main_a0 = 250.00 MHz)
Lab 1 (mac_int8)  : PASS (133 MAC operations, 0 mismatches)
Lab 2 (dot_stream): PASS (26 vectors incl. backpressure stalls, 0 mismatches)
Lab 4 (silu ROM)  : PASS (single 256/256, 16-lane bank 256/256, 0 mismatches)
ALL LABS 0/1/2/4 PASSED ON AWS F2
```

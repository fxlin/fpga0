# impl_bench · how fast does this machine run Vivado?

A compile-time benchmark for sizing build machines (cloud instances, mostly): `gemv_bank.sv`
instantiates **N copies of the Lab 3 GEMV engine**, each fed by its own LFSR and folded into a
systolic XOR chain, so synthesis can't constant-fold and trimming can't delete anything. One
knob (`N`) scales the design; the measurements are Vivado's **wall time** and **peak memory**,
not the circuit (which computes nothing useful).

```bash
chmod +x run_sweep.sh
./run_sweep.sh                                     # default U55C; N = 16, 64, 256
PART=xcvu47p-fsvh2892-2-e ./run_sweep.sh           # F2 device (AWS AMI)
PART=xcku5p-ffvb676-2-e N_LIST="8 32" ./run_sweep.sh   # small/KU5P-sized sweep
```

Each engine is ≈ 700 LUT + 1 DSP at P=16 (Lab 3's measured footprint), so N=256 ≈ 185k LUT,
about 14% of a VU47P and larger than a KU5P (217k LUT) can comfortably hold with the harness —
keep `N_LIST` ≤ 64-ish on the KU5P.

Why this instead of a public suite: [fpga-tool-perf](https://github.com/chipsalliance/fpga-tool-perf)
times real designs but small ones; big public Vivado designs (Corundum, Vortex) give one data
point each. A replication sweep of the course's own engine measures the thing the course
actually buys instances for, and the `RESULT` infrastructure (common/run_impl.sh +
impl_ooc.tcl) already produces the table.

What to expect (the reason this exists — observed 2026-12-12 during the Lab 9 CL build on a
16-vCPU `r8a.4xlarge`): Vivado runs one core at ~100% through most of synthesis and P&R, so
**wall time tracks single-core clock, not core count, and peak memory decides the minimum
instance size**. See the note in
[PLAYBOOK-aws-setup](../../docs/PLAYBOOK-aws-setup.md#9-launch-the-development-instance) ("don't buy cores,
buy clock speed").

Results land in `build/results.md`. Measured numbers, when a sweep has been run on a machine
worth recording, go here:

**r8a.4xlarge** (EPYC 9R45 4.5 GHz, 16 vCPU, 123 GiB; FPGA Developer AMI 1.19.2, Vivado 2025.2,
VU47P, 4.0 ns target; 2026-12-12). One core at ~100% throughout, as predicted:

| generics | wall_s | peak_mb | WNS | Fmax | LUT | FF | DSP |
|---|---|---|---|---|---|---|---|
| N=16,P=16 | 166 | 6,369 | 0.690ns | 302MHz | 11,927 | 9,985 | 16 |
| N=64,P=16 | 320 | 6,736 | 0.596ns | 294MHz | 47,667 | 39,937 | 64 |
| N=256,P=16 | 1,222 | 8,639 | 0.357ns | 274MHz | 190,674 | 159,745 | 256 |

Read: ~140 s fixed overhead, then wall time grows superlinearly (3.2 s/engine over N=16→64,
4.7 s/engine over 64→256) while peak memory barely moves (6.4 → 8.6 GB at 14% of the device) —
at these sizes even a 32 GiB instance is memory-safe, and the clock-speed rule from `docs/PLAYBOOK-aws-setup.md`
stands. Fmax erodes slowly with fill (302 → 274 MHz), the critical path staying inside the
engines as intended.

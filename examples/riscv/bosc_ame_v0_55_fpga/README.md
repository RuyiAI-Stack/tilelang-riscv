# BOSC AME v0.55 FPGA GEMM

This example targets the BOSC AME v0.55 FPGA platform. It builds bare-metal
NR firmware for INT8 `C += A @ B.T`, with A/B shaped `16×64` and INT32 C shaped
`16×16`. The launcher runs four numerical checks on the board.

The directory name records the platform, AME version, and execution environment:
`bosc_ame_v0_55_fpga`. This example was previously named `bosc`.

For the BOSC Ztt v0.6 gem5 platform, see
[the Ztt v0.6 gem5 example](../bosc_ztt_v0_6_gem5/README.md).
These examples use different instruction encodings, lowering passes, and runtimes;
build each for its matching target. The tensor shapes and data types above
specify the workload tested by this example.

## Toolchain and Runtime

The FPGA path uses Buddy's BOSCAME pipeline:

```text
TileLang → Linalg → kernel contract → BOSCAME plan → AME operations
         → lower-bosc-ame → LLVM IR → buddy-llc (+xboscame)
         → FPGA assembly adaptation → NR firmware ELF/bin
```

`BOSC_BUDDY_SOURCE` must point to a Buddy checkout providing
`examples/BOSCAMEFPGA/tools` and `runtime/boscame/nr`. Its NR runtime must support
UART v1. The build uses `--bosc-ame-plan`, `--bosc-ame-emit`, and
`--lower-bosc-ame`; LLVM generates AME instructions with `+xboscame`.
Buddy's upstream directory names, environment variables, and the generated
`bosc_gemm.elf` / `bosc_gemm.bin` filenames retain their existing names.

## Build and Run on the FPGA

Activate a TileLang environment with MLIR enabled and prepare matching Buddy/LLVM
builds. Run from the repository root, replacing `/path/to/...` with your actual
paths:

```bash
export BOSC_BUDDY_SOURCE=/path/to/buddy-mlir
export TILELANG_RISCV_LLVM_ROOT=/path/to/llvm-build
export TILELANG_RISCV_BUDDY_ROOT=/path/to/buddy-build
source examples/riscv/bosc_ame_v0_55_fpga/env.sh
python examples/riscv/bosc_ame_v0_55_fpga/build.py --output /path/to/output
```

`--output` must name a new or empty directory. If omitted, output is written to
`examples/riscv/bosc_ame_v0_55_fpga/build/<timestamp>/`. Copy the generated
`bosc_gemm.bin` to your configured FPGA client, then run:

```bash
fpga-run /path/to/bosc_gemm.bin --timeout 600
```

A successful board run reports `errors=0`, task state `completed`, and application
exit code `0`. Generating ELF/bin and checking their ISA do not execute the
firmware on the FPGA; board execution is a separate validation step.

To change the operator, edit [kernel.py](kernel.py) and [launch.c](launch.c),
keeping the shapes, ABI, and reference computation in sync. [build.py](build.py)
handles compilation, linking, and ISA checks. The build produces only ELF/bin
files.

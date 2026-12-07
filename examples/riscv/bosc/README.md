# BOSC GEMM

This example builds firmware for INT8 `C += A @ B.T` (A/B: 16×64, C: 16×16),
with four sets of numerical checks that run on the board.

Activate a TileLang environment with MLIR enabled and prepare matching Buddy/LLVM
builds. The NR runtime must support UART v1. Run from the repository root,
replacing `/path/to/...` with your actual paths:

```bash
export BOSC_BUDDY_SOURCE=/path/to/buddy-mlir
export TILELANG_RISCV_LLVM_ROOT=/path/to/llvm-build
export TILELANG_RISCV_BUDDY_ROOT=/path/to/buddy-build
source examples/riscv/bosc/env.sh
python examples/riscv/bosc/build.py --output /path/to/output
```

`--output` must name a new or empty directory. If omitted, output is written to
`examples/riscv/bosc/build/<timestamp>/`. Copy the generated `bosc_gemm.bin` to
your configured FPGA client, then run:

```bash
fpga-run /path/to/bosc_gemm.bin --timeout 600
```

A successful run reports `errors=0`, task state `completed`, and application exit
code `0`.

To change the operator, edit [kernel.py](kernel.py) and [launch.c](launch.c),
keeping the shapes, ABI, and reference computation in sync. [build.py](build.py)
handles compilation, linking, and ISA checks. The build produces only ELF/bin
files.

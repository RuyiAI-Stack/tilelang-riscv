# BOSC v0.55 FPGA GEMM

Build and test INT8 `C += A @ B.T` on the BOSC v0.55 FPGA platform.
Run the build commands from the repository root.

## Build

Requires TileLang with MLIR support, matching Buddy/LLVM builds with BOSCAME
support, and Buddy's `runtime/boscame/nr` with UART v1 support.
Replace the paths below with your installation paths:

```bash
export BOSC_BUDDY_SOURCE=/path/to/buddy-mlir
export TILELANG_RISCV_LLVM_ROOT=/path/to/llvm-build
export TILELANG_RISCV_BUDDY_ROOT=/path/to/buddy-build
source examples/riscv/bosc_ame_v0_55_fpga/env.sh
python examples/riscv/bosc_ame_v0_55_fpga/build.py --output /path/to/output
```

The output directory must be new or empty. It receives `bosc_gemm.elf` and
`bosc_gemm.bin`. Omit `--output` to use this example's `build/<timestamp>/` directory.

## Test on the FPGA

Copy `bosc_gemm.bin` to your configured FPGA client, then run:

```bash
fpga-run /path/to/bosc_gemm.bin --timeout 600
```

Success requires `errors=0`, task state `completed`, and application exit code `0`.

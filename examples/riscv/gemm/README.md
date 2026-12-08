# Host GEMM

This directory demonstrates GEMM through TileLang's general host adapter.
`gemm.py` computes `C = A @ B` for `128×128` FP16 inputs and output, with FP32
accumulation and `8×8×8` tiles. It compiles a host shared library, calls it from
Python, and prints the resulting tensor.

## Execution Scope

`target="riscv"` selects this project's MLIR backend. The host adapter obtains
the compiler target from `TILELANG_HOST_TRIPLE`, if set, or `clang -dumpmachine`.
The generated library must be executable by the current Python process.

This example contains no K3-specific launcher, explicit IME conversion, or
archived K3 run reports. Running the host example on x86 does not validate it on
K3. The script prints output; it does not perform an independent numerical
comparison or collect benchmark timings.

Keep these execution paths distinct:

| Path | Compilation and execution | Validation scope |
| --- | --- | --- |
| This host GEMM example | General MLIR lowering, host shared library, Python call | The output printed by this exact program on the current host |
| K3 RVV experiments | Explicit RISC-V/RVV build configuration and native execution on K3 | Separate hardware, numerical, and timing records for those kernels |
| K3 IME experiments | Explicit IME lowering and packing, followed by native execution on K3 | Separate generated-instruction, numerical, and timing records for those kernels |

K3 experiment results belong to their own kernels and build configurations.
They do not establish that this `gemm.py` has been validated on K3 or that the
default host path automatically selects IME.

## Run on the Current Host

Activate a TileLang environment with MLIR enabled and prepare matching
Buddy/LLVM builds. Run from the repository root, replacing `/path/to/...` with
your actual paths:

```bash
export TILELANG_RISCV_LLVM_ROOT=/path/to/llvm-build
export TILELANG_RISCV_BUDDY_ROOT=/path/to/buddy-build
export PATH="$TILELANG_RISCV_BUDDY_ROOT/bin:$TILELANG_RISCV_LLVM_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$TILELANG_RISCV_LLVM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python examples/riscv/gemm/gemm.py
```

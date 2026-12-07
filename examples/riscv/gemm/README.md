# GEMM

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

The program compiles and runs GEMM on the host, then prints the computed result.

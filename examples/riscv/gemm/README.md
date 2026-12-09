# GEMM on SG2044 RVV and K3 IME

128×128 GEMM: FP32 on SG2044 RVV; FP16 inputs and FP32 accumulation/output on K3 IME.
Run the build commands from the repository root.

## Build

Requires GNU Make 4.3+, TileLang built with `TILELANG_RISCV_MLIR_MODE=ON`,
matching Buddy/LLVM tools with K3 IME support, and RISC-V Linux GCC with static libc.

```bash
cp examples/riscv/gemm/config.mk.example examples/riscv/gemm/config.mk
```

Edit `PYTHON`, `LLVM_ROOT`, `BUDDY_ROOT`, and `GCC` in `config.mk` for your installation.
`GCC` defaults to `riscv64-linux-gnu-gcc`; use `gcc` for native board builds.

```bash
make -C examples/riscv/gemm print-config
make -C examples/riscv/gemm sg2044
make -C examples/riscv/gemm k3
```

Each build checks the generated RVV or IME instructions and writes its ELF to
`examples/riscv/gemm/build/<platform>/gemm.elf`.

## Test on SG2044

Copy `build/sg2044/gemm.elf` from this example directory to SG2044, then run there:

```bash
./gemm.elf --cpu 0
```

Expected result:

```text
SG2044 RVV GEMM: PASS (M=128, N=128, K=128, cases=5, calls=10, errors=0)
```

## Test on K3

Copy `build/k3/gemm.elf` from this example directory to K3, then run there:

```bash
./gemm.elf --cpu 8
```

The runner registers the current AI thread through `/proc/set_ai_thread`, binds
CPU 8, and checks `vlenb=128`. The firmware must use FP16 mode (`MCPM.BF16=0`).
Expected result:

```text
K3 IME GEMM: PASS (M=128, N=128, K=128, cases=5, calls=10, errors=0)
```

A successful test exits with code 0. K3 hardware validation passed; SG2044 hardware
validation is pending.

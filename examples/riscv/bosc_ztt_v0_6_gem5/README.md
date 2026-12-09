# BOSC Ztt v0.6 gem5 GEMM

Build and test INT32 4×4 `C += A @ B` through scalar and Ztt paths in AME_gem5.
Run the commands from the repository root.

## Configure

Requires GNU Make 4.3+, TileLang with MLIR support, matching Buddy/LLVM builds
with `+xame,+xame-gem5` support, and a built AME_gem5 with its runtime toolchain.

```bash
cp examples/riscv/bosc_ztt_v0_6_gem5/config.mk.example \
  examples/riscv/bosc_ztt_v0_6_gem5/config.mk
```

Edit `PYTHON`, `LLVM_ROOT`, `BUDDY_ROOT`, and `AME_ROOT` in `config.mk` for your
installation. Set `RUNTIME_CLANG` and `LD_LLD` too if they are outside
`AME_ROOT/toolchain/install/bin/`.

```bash
make -C examples/riscv/bosc_ztt_v0_6_gem5 print-config
```

## Build and Test

```bash
make -C examples/riscv/bosc_ztt_v0_6_gem5 build
make -C examples/riscv/bosc_ztt_v0_6_gem5 test
```

To test one path:

```bash
make -C examples/riscv/bosc_ztt_v0_6_gem5 test-scalar
make -C examples/riscv/bosc_ztt_v0_6_gem5 test-ztt
```

Expected results:

```text
TileLang Linalg scalar: PASS (cases=5, calls=10, errors=0)
TileLang Linalg to Ztt: PASS (cases=5, calls=10, errors=0)
```

Success requires exit code 0. The Ztt test also checks that gem5 executed matrix
instructions. ELFs, logs, and reports are in `build/scalar/` and `build/ztt/`
under this example directory. Override the default 120-second timeout with
`GEM5_TIMEOUT=300` if needed.

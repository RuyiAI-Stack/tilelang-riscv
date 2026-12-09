# GEMM on SG2044 RVV and K3 IME

This example builds two standalone Linux executables from the tiled GEMM in
[gemm.py](gemm.py). Both compute `C = A @ B` for `128×128` matrices with `8×8×8`
tiles and FP32 accumulation/output.

| Make target | Platform | A/B storage | Matrix computation | Runtime setup |
| --- | --- | --- | --- | --- |
| `sg2044` | SG2044 | FP32 | LLVM auto-vectorization for `rv64gcv` | Bind a CPU and require `vlenb=16` |
| `k3` | K3 A100 | FP16 | Buddy IME lowering to `smt.vfwmadot`, with FP32 accumulation | Register the current AI thread, bind an A100 CPU, require `vlenb=128` |

The SG2044 route uses FP32 inputs to match its RVV compilation configuration.
The K3 route uses the native FP16-input IME operation. The checker supplies the
same exactly representable input values to both. These functional examples
use different input storage types and do not provide comparative timings.

## Configure the Tools

Use GNU Make 4.3 or newer, a Python environment containing this TileLang checkout
built with `TILELANG_RISCV_MLIR_MODE=ON`, matching Buddy/LLVM tools, and a RISC-V
Linux GCC with static libc and libm. Buddy must provide
`--lower-linalg-to-ime='target=k3 a100-fp16=true'` and
`--lower-ime='target=k3'`; its LLVM must recognize `spacemit-a100`.

All defaults are visible at the top of the [Makefile](Makefile):

| Variable | Default | Purpose |
| --- | --- | --- |
| `PYTHON` | `python` | Export the TileLang operator |
| `LLVM_ROOT` | `../buddy-mlir/llvm/build` | Clang and `llvm-objdump` |
| `BUDDY_ROOT` | `../buddy-mlir/build-24` | `buddy-opt`, `buddy-translate`, `buddy-llc` |
| `GCC` | `riscv64-linux-gnu-gcc` | Compile the scalar Linux launcher and checker; link static ELFs |
| `BUILD_DIR` | This directory's `build/` | Intermediate artifacts and executables |
| `SG2044_CPU` / `K3_CPU` | `0` / `8` | CPU selected by the corresponding `run-*` target |

The tool roots are resolved alongside the TileLang repository. The environment
variables `TILELANG_RISCV_LLVM_ROOT` and `TILELANG_RISCV_BUDDY_ROOT` can override
them. Copy [config.mk.example](config.mk.example) to `config.mk` for persistent
local configuration, or pass variables directly to Make:

```bash
make -C examples/riscv/gemm print-config
make -C examples/riscv/gemm build \
  PYTHON=/path/to/env/bin/python \
  LLVM_ROOT=/path/to/llvm-build \
  BUDDY_ROOT=/path/to/buddy-build \
  GCC=/path/to/riscv64-linux-gnu-gcc
```

Local `config.mk`, `build/`, and Python caches are ignored by Git. A native build
on a board can use `GCC=gcc`; the Python, Buddy, and LLVM tools must also be
available on that machine. The `run-*` targets build as needed, then execute the
ELF on the current machine. They do not connect to a remote board.

## Build and Inspect

Run from the repository root:

```bash
make -C examples/riscv/gemm sg2044   # SG2044 ELF and RVV instruction check
make -C examples/riscv/gemm k3       # K3 ELF and IME instruction check
make -C examples/riscv/gemm build    # Both routes
make -C examples/riscv/gemm -Bn k3   # Show the full K3 compilation commands
```

Python only defines and exports the operator. Make invokes every external tool:

```text
gemm.py --platform sg2044
  → FP32 Linalg → scalar loops → LLVM IR
  → Clang -march=rv64gcv -O3 -fvectorize → RVV object

gemm.py --platform k3
  → FP16/FP32 Linalg → lower-linalg-to-ime (target=k3, a100-fp16=true)
  → lower-ime (target=k3) → LLVM IR
  → buddy-llc -mcpu=spacemit-a100 → IME object

each kernel object + scalar platform.c + runner.c → static Linux gemm.elf
```

The K3 build requires an `ime.vfwmadot` operation after IME conversion and
rejects a remaining `linalg.matmul`. Its disassembly must contain
`smt.vfwmadot` or its `0x9ec4482b` encoding: Buddy's A100 memref bridge emits a
fixed-register dot through `.word`, which some disassemblers leave undecoded.
The check inspects the object, so an assembly comment alone cannot satisfy it.
The SG2044 disassembly must contain floating-point RVV arithmetic
and exclude IME/AME instructions. A build passes only after its instruction
checks pass. `-mcpu=spacemit-a100` alone does not perform the Linalg-to-IME
conversion.

Each platform preserves `kernel.tir`, `kernel.mlir`, `kernel.linalg.mlir`,
`kernel.llvm.mlir`, `kernel.ll`, `kernel.s`, `kernel.o`, `kernel.disasm.txt`,
`kernel_config.h`, and `gemm.elf` under `build/sg2044/` or `build/k3/`.
The K3 route also preserves `kernel.ime.mlir`. `build/config.txt` records the
tool paths and flags; changing configuration causes the build to regenerate
the affected artifacts.

## Execute on SG2044

Copy `build/sg2044/gemm.elf` to SG2044 and run it there:

```bash
./gemm.elf --cpu 0
```

With the source and tools installed on SG2044, use:

```bash
make -C examples/riscv/gemm run-sg2044 GCC=gcc SG2044_CPU=0
```

## Execute on K3 A100

Copy `build/k3/gemm.elf` to K3 and run it there:

```bash
./gemm.elf --cpu 8
```

With the source and tools installed on K3, use:

```bash
make -C examples/riscv/gemm run-k3 GCC=gcc K3_CPU=8
```

[platform.c](platform.c) writes `0` to `/proc/set_ai_thread` from the current
thread, then sets CPU affinity and checks `vlenb=128` before calling the kernel.
The launcher and checker are compiled for scalar `rv64gc`, so generated A100
code is entered only after platform setup. The CPU numbering and proc interface
match the tested Buddy K3 firmware; adapt them for other firmware. The FP16 IME
operation requires the platform's FP16 mode (`MCPM.BF16=0`), as described by
Buddy's `examples/IMEDialect/A100.md`.

`SG2044_CPU` and `K3_CPU` affect Make's run targets. A copied executable accepts
the CPU through `--cpu`; its defaults are 0 for SG2044 and 8 for K3. Platform
setup failures exit before executing the generated kernel.

## Numerical Checks and Validation Scope

[runner.c](runner.c) checks every output against an independent FP64 scalar
reference. Five cases cover zeros, left identity, signed inputs, cancellation,
and right identity. Each case calls GEMM twice with freshly poisoned C buffers
to check overwrite semantics. Input preservation, output finiteness, and guards
before and after all three matrices are checked after every call.

Successful board output ends with the corresponding line:

```text
SG2044 RVV GEMM: PASS (M=128, N=128, K=128, cases=5, calls=10, errors=0)
K3 IME GEMM: PASS (M=128, N=128, K=128, cases=5, calls=10, errors=0)
```

Both static ELFs and their instruction checks have passed on the development
host. Scalar host controls have also passed for both input storage types.

On December 8, 2026, the K3 executable built from commit `a3d2467a` passed on a
physical K3 A100 board running Linux `6.18.3-generic`. The launcher registered
the current AI thread and selected CPU 8 with `vlenb=128`. The copied ELF's
SHA256 matched the development-host artifact:

```text
6c544b743062eb7c59e80eea343de496365eaa01ba45c9a8f2ad2524e47063f1
```

Running `timeout 120 ./gemm.elf --cpu 8` produced:

```text
Platform: K3 IME, cpu=8, vlenb=128
K3 IME GEMM: PASS (M=128, N=128, K=128, cases=5, calls=10, errors=0)
EXIT_STATUS=0
```

This executes the generated IME kernel, including its `smt.vfwmadot` encoding;
there is no scalar kernel fallback in this executable. All output, repeated-call,
input-preservation, and guard checks passed. The SG2044 executable still requires
validation on an SG2044 board.

The inputs are finite FP16 normal values or zero, also exactly representable in
FP32. This checker does not cover arbitrary FP16 subnormals, NaN/Inf inputs,
dynamic shapes, or multithreaded GEMM. There is no performance timing claim.

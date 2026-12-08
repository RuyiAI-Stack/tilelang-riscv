# BOSC Ztt v0.6 gem5 GEMM

This example targets the BOSC Ztt v0.6 platform simulated by AME_gem5.
Starting from the same [kernel.py](kernel.py), compare two complete compilation
paths: ordinary RISC-V and Ztt v0.6. The operator is a static INT32 `4×4` matmul
accumulation, `C += A @ B`.

The directory name records the platform, Ztt version, and execution environment:
`bosc_ztt_v0_6_gem5`. This example was previously named `ame_gem5`.
The upstream simulator repository remains named `AME_gem5`.

For the BOSC v0.55 FPGA platform, see
[the BOSCAME FPGA example](../bosc_ame_v0_55_fpga/README.md).
These examples use different instruction encodings, lowering passes, and runtimes;
build each for its matching target. The INT32 `4×4` operator is the workload
tested here, and execution checks run in gem5.

```mermaid
flowchart TD
    T["kernel.py: TileLang T.gemm"] --> E["export.py: tilelang.lower(target=riscv)"]
    E --> IR["kernel.tir / kernel.mlir"]
    IR --> L["buddy-opt: canonicalize / cse / C wrappers → linalg.mlir"]
    L --> S["buddy-opt: convert-linalg-to-loops → scalar/kernel.llvm.mlir"]
    L --> Z["buddy-opt: lower-linalg-to-ame (target=gem5) → ztt/kernel.ame.mlir"]
    Z --> ZL["buddy-opt: lower-ame + LLVM lowering → ztt/kernel.llvm.mlir"]
    S --> LLVM["buddy-translate → kernel.ll"]
    ZL --> LLVM
    LLVM --> LLC["buddy-llc → kernel.s / kernel.o"]
    LLC --> ELF["Clang + LLD: runner + runtime + kernel → matmul.elf"]
    ELF --> G["AME_gem5 MinorCPU: numerical and matrix instruction execution checks"]
```

The [Makefile](Makefile) defines all default tool paths, pass ordering, target
arguments, link inputs, and gem5 commands. Python defines the TileLang operator
and calls its export API; [export.py](export.py) does not invoke external compiler
tools.

## Buddy Dialect and ISA Mapping

In the validated Buddy revision `da7d180e`,
`midend/include/Dialect/AME/AME.td` explicitly defines the `ame` dialect for
provisional Ztt v0.6. Its `--lower-ame` pass emits `llvm.riscv.ztt.*` intrinsics.
`examples/AMEDialect` contains the corresponding examples; its `makefile`
provides a 4×4 AME_gem5 profile using `+xame,+xame-gem5`.

Buddy maintains separate dialects with AME in their names:

| Buddy dialect directory under `midend/include/Dialect/` | MLIR namespace | Target in this revision |
| --- | --- | --- |
| `AME` | `ame.*` | Provisional Ztt v0.6; used by this example |
| `BOSCAME` | `bosc_ame.*` | BOSCAME FPGA path, including the separate NR firmware example |
| `XTAME` | `xt_ame.*` | XuanTie matrix extension |
| `XSAIAME` | `xsai_ame.*` | XSAI Zames and Zmasync extensions |

The Ztt mapping here applies to Buddy's specific `AME` dialect. The term AME
alone does not identify which of these instruction sets is being used.

## Prerequisites and Tool Paths

You need GNU Make ≥ 4.3, a TileLang Python environment with MLIR enabled, updated
Buddy and LLVM builds, and a working AME_gem5 build with its matching Clang/LLD.
Run from the TileLang repository root. Replace `tilelang-env` with the name
of your MLIR-enabled TileLang environment:

```bash
conda activate tilelang-env
make -C examples/riscv/bosc_ztt_v0_6_gem5 print-config
```

`PYTHON` defaults to `python` in the current environment. Default tool roots are
in directories alongside the TileLang repository:

| Variable | Default | Role |
| --- | --- | --- |
| `LLVM_ROOT` | `../buddy-mlir/llvm/build` | Disassembly with `llvm-objdump` |
| `BUDDY_ROOT` | `../buddy-mlir/build-24` | `buddy-opt`, `buddy-translate`, `buddy-llc` |
| `AME_ROOT` | `../AME_gem5` | gem5, startup code, bare-metal runtime |
| `RUNTIME_CLANG` / `LD_LLD` | The respective tools in `AME_ROOT/toolchain/install/bin/` | Compile the C checker and link the ELF |

You can also supply the roots with `TILELANG_RISCV_LLVM_ROOT`,
`TILELANG_RISCV_BUDDY_ROOT`, and `AME_GEM5_ROOT`. Command-line variables override
the configuration:

```bash
make -C examples/riscv/bosc_ztt_v0_6_gem5 test \
  PYTHON=/path/to/env/bin/python \
  LLVM_ROOT=/path/to/llvm-build \
  BUDDY_ROOT=/path/to/buddy-build \
  AME_ROOT=/path/to/AME_gem5
```

For persistent local settings, copy `config.mk.example` to `config.mk` and edit
it. Git ignores `config.mk`. You can override individual tools too, for example
`LLC=/path/to/buddy-llc`.

Buddy must include upstream #1072 (`0b5b5da5`, 2026-11-30). The validated
combination is Buddy `da7d180e` with LLVM `163d6a753b58`. After updating Buddy,
you can reuse an existing LLVM build if its revision matches the LLVM submodule
in Buddy, rebuilding only the Buddy tools:

```bash
cmake --build /path/to/buddy-mlir/build-24 \
  --target buddy-opt buddy-translate buddy-llc --parallel 8
```

LLVM must support `+xame,+xame-gem5`. This example does not download or build the
toolchain automatically.

## Inspecting and Running Each Stage

```bash
make -C examples/riscv/bosc_ztt_v0_6_gem5 export   # kernel.py → kernel.tir + kernel.mlir
make -C examples/riscv/bosc_ztt_v0_6_gem5 linalg   # → canonicalized linalg.mlir
make -C examples/riscv/bosc_ztt_v0_6_gem5 ame      # Linalg → AME dialect
make -C examples/riscv/bosc_ztt_v0_6_gem5 scalar   # Linalg → ordinary RISC-V ELF
make -C examples/riscv/bosc_ztt_v0_6_gem5 ztt      # Linalg → Ztt ELF
make -C examples/riscv/bosc_ztt_v0_6_gem5 test     # Run and check both ELFs
```

`make build` builds both branches. `make test-scalar` and `make test-ztt` run
individual branches. Commands are shown by default. Use `make -n ztt` to preview
pending commands, or `make -Bn ztt` to show the full build commands even when
artifacts already exist.

Both paths start from the same `build/linalg.mlir` and retain the same memref C
ABI. The Ztt path uses upstream Buddy passes to generate AME operations and LLVM
intrinsics automatically.

## Intermediate Artifacts and Suggested Reading Order

Start with `kernel.py`, `export.py`, and the tool variables at the top of the
Makefile, then follow its file dependencies.

| Artifact | How it is generated and what it contains |
| --- | --- |
| `build/kernel.tir` | TIR for the TileLang operator |
| `build/kernel.mlir` | Original structured MLIR exported by the TileLang RISC-V backend |
| `build/linalg.mlir` | Canonicalized common input with `linalg.matmul` and a C wrapper request |
| `build/config.txt` | Actual tool paths and compiler arguments; configuration changes trigger a rebuild |
| `build/ztt/kernel.ame.mlir` | `ame.*` operations and scalar fallback generated by `--lower-linalg-to-ame='target=gem5'` |
| `build/{scalar,ztt}/kernel.llvm.mlir` | Lowered LLVM dialect; in the Ztt branch, `--lower-ame` converts `ame.*` to `llvm.riscv.ztt.*` intrinsics |
| `build/{scalar,ztt}/kernel.ll` | LLVM IR |
| `build/{scalar,ztt}/kernel.s` / `kernel.o` / `kernel.disasm.txt` | Target assembly, object file, and disassembly |
| `build/{scalar,ztt}/matmul.elf` | Executable linking the checker, AME_gem5 bare-metal runtime, and kernel |
| `build/{scalar,ztt}/result.txt` / `gem5.log` / `m5out/` | Validation report, log, configuration, and statistics for the current run |

The ordinary branch uses `+m,+a,+f,+d,+c`; the Ztt branch also uses
`+xame,+xame-gem5`. LLVM handles Ztt instruction selection, register allocation,
and encoding. The Buddy pass converts matrix operations into configuration,
loads, accumulator initialization, multiply-accumulate, and stores.
The upstream pass manages `ame.acquire` / `ame.release` inside the generated
kernel and takes the scalar fallback if acquisition fails. Both versions of
`runner.c` call the kernel directly through the same C wrapper.

## Validation Scope and Current Limitations

Successful output:

```text
TileLang Linalg scalar: PASS (cases=5, calls=10, errors=0)
TileLang Linalg to Ztt: PASS (cases=5, calls=10, errors=0)
```

`runner.c` checks all 16 output elements against an independent C reference.
Five input sets cover zeros, consecutive integers multiplied by all ones,
positive and negative values, nonzero initial C, and an identity matrix. Each
case calls the kernel twice to check accumulation semantics, preservation of
A/B, and guards before and after A/B/C. The Ztt path checks the disassembly for
AME acquisition, configuration, memory, multiply-accumulate, and release
instructions. It also requires the gem5 `committedInstType::Matrix` count to be
greater than 0, so a correct result produced only by the scalar fallback fails
the test.

The `test-*` targets always rerun gem5 and remove the previous numerical report
first. A simulator error, timeout, numerical mismatch, or missing PASS fails
make. Configure the timeout with `GEM5_TIMEOUT`; the default is 120 seconds. The
checker and runtime use `-O0`, while the kernel uses `llc -O2`. These are
functional checks.

This example validates static INT32 `4×4` matmul. The upstream pass also supports
matching bufferized i32 matmuls, including dynamic sizes and tails, and some i32
`linalg.generic` operations. Later passes handle unmatched Linalg. For gem5, use
`target=gem5` (4×4 tiles) together with `+xame-gem5` in `buddy-llc`.

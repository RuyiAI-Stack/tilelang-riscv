"""Export TileLang TIR and Linalg MLIR; Make controls all subsequent steps."""

import sys
from pathlib import Path

import tilelang
from kernel import matmul

output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=True)
artifact = tilelang.lower(matmul, target="riscv")
if "Placeholder MLIR" in artifact.kernel_source:
    raise RuntimeError("TileLang needs TILELANG_RISCV_MLIR_MODE=ON")
(output / "kernel.tir").write_text(matmul.script() + "\n")
(output / "kernel.mlir").write_text(artifact.kernel_source)

"""Shared tiled GEMM definition and MLIR export for SG2044 RVV and K3 IME."""

import tilelang
import tilelang.language as T

M = N = K = 128
BLOCK = 8


@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32, out_dtype=T.float32):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("sg2044", "k3"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dtype = "float16" if args.platform == "k3" else "float32"
    kernel = matmul.get_tir(M, N, K, BLOCK, BLOCK, BLOCK, dtype=dtype)
    artifact = tilelang.lower(kernel, target="riscv")
    if "Placeholder MLIR" in artifact.kernel_source:
        raise RuntimeError("Build TileLang with TILELANG_RISCV_MLIR_MODE=ON")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "kernel.tir").write_text(kernel.script() + "\n")
    (args.output / "kernel.mlir").write_text(artifact.kernel_source)
    (args.output / "kernel_config.h").write_text(
        f"#pragma once\n#define GEMM_M {M}\n#define GEMM_N {N}\n#define GEMM_K {K}\n#define GEMM_K3 {int(args.platform == 'k3')}\n"
    )


if __name__ == "__main__":
    main()

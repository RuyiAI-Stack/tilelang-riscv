"""One workgroup computes INT32 4x4 C += A @ B."""

import tilelang.language as T


@T.prim_func
def matmul(A: T.Tensor((4, 4), T.int32), B: T.Tensor((4, 4), T.int32), C: T.Tensor((4, 4), T.int32)):
    with T.Kernel(1, threads=1):
        T.gemm(A, B, C)

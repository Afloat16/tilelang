"""Tests for T.gemm on CPU target (GemmScalar path).

Verifies that T.gemm works correctly with target="c" for various
matrix sizes, block sizes, and transpose combinations.
"""

import pytest
import torch
import tilelang
import tilelang.testing
from tilelang import tvm as tvm
import tilelang.cpu.language as T


def matmul(M, N, K, block_M, block_N, block_K, trans_A=False, trans_B=False, dtype=T.float32, accum_dtype=T.float32):
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_local_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_local_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, dtype),
        B: T.Tensor(B_shape, dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M)) as (bx, by):
            A_local = T.alloc_local(A_local_shape, dtype)
            B_local = T.alloc_local(B_local_shape, dtype)
            C_local = T.alloc_local((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.serial(T.ceildiv(K, block_K)):
                if trans_A:
                    T.copy(A[ko * block_K, by * block_M], A_local)
                else:
                    T.copy(A[by * block_M, ko * block_K], A_local)
                if trans_B:
                    T.copy(B[bx * block_N, ko * block_K], B_local)
                else:
                    T.copy(B[ko * block_K, bx * block_N], B_local)
                T.gemm(A_local, B_local, C_local, trans_A, trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def ref_matmul(A, B, trans_A, trans_B):
    if trans_A:
        A = A.T
    if trans_B:
        B = B.T
    return torch.matmul(A.float(), B.float()).to(A.dtype)


def run_gemm_compile(M, N, K, block_M, block_N, block_K, trans_A=False, trans_B=False, dtype=T.float32):
    func = matmul(M, N, K, block_M, block_N, block_K, trans_A, trans_B, dtype=dtype)
    with tvm.target.Target("c"):
        kernel = tilelang.compile(func, out_idx=[2], target="c", target_host="c", execution_backend="cython")

    torch_dtype = torch.__getattribute__(dtype)
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A = torch.randn(A_shape, dtype=torch_dtype)
    B = torch.randn(B_shape, dtype=torch_dtype)

    C = kernel(A, B)
    C_ref = ref_matmul(A, B, trans_A, trans_B)

    tilelang.testing.torch_assert_close(C, C_ref, atol=1e-2, rtol=1e-2)


# --- Compile + correctness tests ---


@pytest.mark.parametrize(
    "M,N,K,block_M,block_N,block_K",
    [
        (128, 128, 128, 64, 64, 64),
        (256, 256, 256, 64, 64, 64),
        (256, 512, 128, 64, 64, 64),
        (512, 512, 512, 128, 128, 128),
    ],
)
def test_gemm_f32_nn(M, N, K, block_M, block_N, block_K):
    run_gemm_compile(M, N, K, block_M, block_N, block_K)


def test_gemm_f32_tn():
    run_gemm_compile(128, 128, 128, 64, 64, 64, trans_A=True)


def test_gemm_f32_nt():
    run_gemm_compile(128, 128, 128, 64, 64, 64, trans_B=True)


def test_gemm_f32_tt():
    run_gemm_compile(128, 128, 128, 64, 64, 64, trans_A=True, trans_B=True)


def test_gemm_clear_accum_only_clears_output_region():
    @T.prim_func
    def main(
        A: T.Tensor((2, 2), T.float32),
        B: T.Tensor((2, 2), T.float32),
        C: T.Tensor((4, 4), T.float32),
    ):
        with T.Kernel(1):
            T.gemm(A, B, C[1:3, 1:3], clear_accum=True)

    kernel = tilelang.compile(main, target="c", target_host="c", execution_backend="cython")
    a = torch.ones((2, 2), dtype=torch.float32)
    b = torch.ones((2, 2), dtype=torch.float32)
    c = torch.full((4, 4), 7, dtype=torch.float32)
    expected = torch.full((4, 4), 7, dtype=torch.float32)
    expected[1:3, 1:3] = 2

    kernel(a, b, c)

    torch.testing.assert_close(c, expected)


@pytest.mark.parametrize("trans_a,trans_b,clear", [(a, b, c) for a in [False, True] for b in [False, True] for c in [False, True]])
def test_gemm_large_tiles_preserve_accumulation_order_and_region(trans_a, trans_b, clear):
    m, n, k = 3, 129, 128
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    @T.prim_func
    def main(A: T.Tensor(a_shape, T.float32), B: T.Tensor(b_shape, T.float32), C: T.Tensor((m + 2, n + 4), T.float32)):
        with T.Kernel(1):
            A_local = T.alloc_local(a_shape, T.float32)
            B_local = T.alloc_local(b_shape, T.float32)
            C_local = T.alloc_local((m + 2, n + 4), T.float32)
            T.copy(A, A_local)
            T.copy(B, B_local)
            T.copy(C, C_local)
            T.gemm(A_local, B_local, C_local[1 : m + 1, 2 : n + 2], trans_a, trans_b, clear_accum=clear)
            T.copy(C_local, C)

    a = torch.arange(1, m + 1, dtype=torch.float32)[:, None].expand(m, k).clone()
    b = torch.zeros(k, n, dtype=torch.float32)
    # Reassociating the reduction would retain the small term between the two
    # large terms. Each output must retain the original ascending-k order.
    b[0, ::2], b[1, ::2], b[2, ::2], b[-1, ::2] = 1e8, 1.0, -1e8, 3.0
    b[0, 1::2], b[1, 1::2], b[2, 1::2], b[-1, 1::2] = 2.0, 5.0, -1.0, 3.0
    output = torch.full((m + 2, n + 4), 7.0)
    expected = output.clone()
    accumulator = torch.full((m, n), 0.0 if clear else 7.0)
    for index in range(k):
        accumulator += a[:, index, None] * b[index, None, :]
    expected[1 : m + 1, 2 : n + 2] = accumulator

    kernel = tilelang.compile(main, target="c", target_host="c", execution_backend="cython", compile_flags=["-O2"])
    kernel(a.T.contiguous() if trans_a else a, b.T.contiguous() if trans_b else b, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("alias_contract", ["same_local", "non_restrict", "no_noalias"])
def test_gemm_large_aliased_tiles_keep_original_order(alias_contract):
    @T.prim_func
    def main(A: T.Tensor((1, 128), T.float32), B: T.Tensor((128, 128), T.float32), C: T.Tensor((1, 128), T.float32)):
        with T.Kernel(1):
            if alias_contract == "same_local":
                A_local = T.alloc_local((1, 128), T.float32)
                B_local = T.alloc_local((128, 128), T.float32)
                T.copy(A, A_local)
                T.copy(B, B_local)
                T.gemm(A_local, B_local, A_local)
                T.copy(A_local, C)
            else:
                if alias_contract == "non_restrict":
                    T.annotate_restrict_buffers(A, C)
                T.gemm(A, B, C)

    if alias_contract == "no_noalias":
        main = main.with_attr("tirx.noalias", False)
    a = torch.arange(128, dtype=torch.float32).reshape(1, 128) / 128
    b = torch.full((128, 128), 0.001)
    expected = a.clone()
    # Preserve the existing scalar loop's defined ordering for overlapping
    # operands, even though this is not an out-of-place matrix product.
    for j in range(128):
        for k in range(128):
            expected[0, j] += expected[0, k] * b[k, j]
    kernel = tilelang.compile(main, target="c", target_host="c", execution_backend="cython", compile_flags=["-O2"])
    output = torch.empty_like(a) if alias_contract == "same_local" else a
    kernel(a, b, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_gemm_fixed_tiles_with_dynamic_global_shapes():
    m, n, k = T.dynamic("m, n, k")
    kernel = tilelang.compile(
        matmul(m, n, k, 4, 128, 128), out_idx=[2], target="c", target_host="c", execution_backend="cython", compile_flags=["-O2"]
    )
    a, b = torch.randn(3, 129), torch.randn(129, 131)
    torch.testing.assert_close(kernel(a, b), a @ b, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    tilelang.testing.main()

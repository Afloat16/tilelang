"""CPU regression tests for vectorized ``vec_type`` operations.

The CPU C codegen vectorizes ``T.Parallel`` loops into expressions such as
``*(float4*)(...) - *(float4*)(...)``. Before the ``vec_type`` arithmetic
operators were merged into ``common.h`` (#2768), the generated C++ failed to
compile on arm64 macOS with errors like::

    error: no match for 'operator-' (operand types are 'float4' and 'float4')

This test pins the fix: the generated source must reach a vector type, and
all four operators must compile, execute, and produce numerically correct
results.

Integer coverage includes bitwise operators and shifts, constant broadcasts,
and fixed-width signed and unsigned edge cases.
"""

import re

import numpy as np
import pytest
import torch

import tilelang
import tilelang.cpu.language as T
from tilelang import tvm

N = 256


@T.prim_func
def vec_arith(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    Add: T.Tensor((N,), "float32"),
    Sub: T.Tensor((N,), "float32"),
    Mul: T.Tensor((N,), "float32"),
    Div: T.Tensor((N,), "float32"),
):
    for i in T.Parallel(N):
        Add[i] = A[i] + B[i]
    for i in T.Parallel(N):
        Sub[i] = A[i] - B[i]
    for i in T.Parallel(N):
        Mul[i] = A[i] * B[i]
    for i in T.Parallel(N):
        Div[i] = A[i] / B[i]


def _lowered_source() -> str:
    with tvm.target.Target("c"):
        artifact = tilelang.lower(vec_arith)
    source = artifact.kernel_source
    assert source is not None, "CPU C codegen produced no kernel source"
    return source


def test_cpu_c_codegen_vectorizes_parallel_arith():
    source = _lowered_source()
    # The loop must have been vectorized to a float4 kernel expression.
    assert "float4" in source, source
    # All four binary operators must appear between vector operands.
    binary_ops = set(re.findall(r"= \(\*\(float4\*\)\([^)]*\)\) ([+\-*/]) \*\(float4\*\)", source))
    assert binary_ops == {"+", "-", "*", "/"}, (binary_ops, source)


def test_vec_type_arith_compiles_and_executes_on_cpu():
    source = _lowered_source()
    assert "float4" in source, source

    kernel = tilelang.compile(
        vec_arith,
        target="c",
        target_host="c",
        execution_backend="cython",
    )

    # Pin the input contract explicitly instead of relying on PyTorch's
    # process-wide default dtype/device, which other tests may change.
    a = torch.randn(N, dtype=torch.float32, device="cpu")
    # Keep divisors away from zero.
    b = torch.rand(N, dtype=torch.float32, device="cpu") + 1.0
    add = torch.empty(N, dtype=torch.float32, device="cpu")
    sub = torch.empty(N, dtype=torch.float32, device="cpu")
    mul = torch.empty(N, dtype=torch.float32, device="cpu")
    div = torch.empty(N, dtype=torch.float32, device="cpu")
    kernel(a, b, add, sub, mul, div)

    torch.testing.assert_close(add, a + b)
    torch.testing.assert_close(sub, a - b)
    torch.testing.assert_close(mul, a * b)
    torch.testing.assert_close(div, a / b)


# The CPU Cython wrapper does not currently accept uint32 buffers.
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "int64", "uint64"])
def test_vec_type_bitwise_compiles_and_executes_on_cpu(dtype):
    n = 32

    @T.prim_func
    def bitwise(
        A: T.Tensor((n,), dtype),
        B: T.Tensor((n,), dtype),
        Counts: T.Tensor((n,), dtype),
        C: T.Tensor((13, n), dtype),
    ):
        for i in T.Parallel(n):
            C[0, i] = A[i] & B[i]
            C[1, i] = A[i] | B[i]
            C[2, i] = A[i] ^ B[i]
            C[3, i] = A[i] & T.cast(85, dtype)
            C[4, i] = T.cast(85, dtype) | A[i]
            C[5, i] = A[i] ^ T.cast(85, dtype)
            C[6, i] = ~A[i]
            C[7, i] = A[i] << Counts[i]
            C[8, i] = A[i] >> Counts[i]
            C[9, i] = A[i] << T.cast(1, dtype)
            C[10, i] = A[i] >> T.cast(1, dtype)
            C[11, i] = T.cast(85, dtype) << Counts[i]
            C[12, i] = T.cast(85, dtype) >> Counts[i]

    kernel = tilelang.compile(bitwise, out_idx=3, target="c", target_host="c", execution_backend="cython")
    source = kernel.get_kernel_source()
    assert re.search(rf"\b{dtype}_t(?:2|4|8|16)\b", source), source

    np_dtype = np.dtype(dtype)
    bits = np_dtype.itemsize * 8
    rng = np.random.default_rng(0)
    a = np.frombuffer(rng.bytes(n * np_dtype.itemsize), dtype=dtype).copy()
    b = np.frombuffer(rng.bytes(n * np_dtype.itemsize), dtype=dtype).copy()
    # Set full-width edge patterns without out-of-range signed scalar casts.
    edges = np.array(
        [0, 1, 3, 85, (1 << (bits - 1)) - 1, 1 << (bits - 1), (1 << bits) - 1, (1 << bits) - 3],
        dtype=f"uint{bits}",
    ).view(dtype)
    a[: len(edges)] = edges
    counts = np.resize(np.array([0, 1, bits - 1], dtype=dtype), n)
    counts[: len(edges)] = np.array([0, 1, bits - 1, 1, 1, bits - 1, bits - 1, 1], dtype=dtype)
    mask = np_dtype.type(85)
    one = np_dtype.type(1)
    expected = np.stack(
        [
            a & b,
            a | b,
            a ^ b,
            a & mask,
            mask | a,
            a ^ mask,
            ~a,
            a << counts,
            a >> counts,
            a << one,
            a >> one,
            mask << counts,
            mask >> counts,
        ]
    )

    actual = kernel(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(counts))
    np.testing.assert_array_equal(actual.numpy(), expected)

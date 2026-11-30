"""CPU regression test for vectorized ``vec_type`` arithmetic.

The CPU C codegen vectorizes ``T.Parallel`` loops into expressions such as
``*(float4*)(...) - *(float4*)(...)``. Before the ``vec_type`` arithmetic
operators were merged into ``common.h`` (#2768), the generated C++ failed to
compile on arm64 macOS with errors like::

    error: no match for 'operator-' (operand types are 'float4' and 'float4')

This test pins the fix: the generated source must reach a vector type, and
all four operators must compile, execute, and produce numerically correct
results.
"""

import re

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


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("length", [256, 259])
def test_vec_type_min_max_and_activations(dtype, length):
    @T.prim_func
    def extrema(
        A: T.Tensor((length,), dtype),
        B: T.Tensor((length,), dtype),
        Min: T.Tensor((length,), dtype),
        Max: T.Tensor((length,), dtype),
        Relu: T.Tensor((length,), dtype),
        Clip: T.Tensor((length,), dtype),
    ):
        for i in T.Parallel(length):
            Min[i] = T.min(A[i], B[i])
        for i in T.Parallel(length):
            Max[i] = T.max(A[i], B[i])
        for i in T.Parallel(length):
            Relu[i] = T.max(A[i], T.cast(0, dtype))
        for i in T.Parallel(length):
            Clip[i] = T.min(T.max(A[i], T.cast(-1, dtype)), T.cast(1, dtype))

    kernel = tilelang.compile(extrema, target="c", target_host="c", execution_backend="cython")
    if length == 256:
        vector_type = {"float16": "half8", "float32": "float4", "float64": "double2", "int32": "int32_t4", "int64": "int64_t2"}[dtype]
        assert vector_type in kernel.get_kernel_source()

    torch_dtype = getattr(torch, dtype)
    a = (torch.arange(length, device="cpu") % 17 - 8).to(torch_dtype)
    b = (torch.arange(length, device="cpu") % 13 - 6).to(torch_dtype)
    if a.is_floating_point():
        a[:8] = torch.tensor([float("nan"), 1, float("inf"), -float("inf"), 0.0, -0.0, 0.0, -0.0], dtype=torch_dtype)
        b[:8] = torch.tensor([1, float("nan"), -float("inf"), float("inf"), -0.0, 0.0, 0.0, -0.0], dtype=torch_dtype)

    actual = [torch.empty_like(a) for _ in range(4)]
    kernel(a, b, *actual)
    # Preserve the existing scalar conditional's NaN and signed-zero choices.
    zero, lower, upper = torch.zeros_like(a), torch.full_like(a, -1), torch.ones_like(a)
    clipped_lower = torch.where(a > lower, a, lower)
    expected = [
        torch.where(a < b, a, b),
        torch.where(a > b, a, b),
        torch.where(a > zero, a, zero),
        torch.where(clipped_lower < upper, clipped_lower, upper),
    ]
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0, equal_nan=True)
        if a.is_floating_point():
            zero_mask = reference == 0
            torch.testing.assert_close(torch.signbit(result[zero_mask]), torch.signbit(reference[zero_mask]))

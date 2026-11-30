"""Execute CPU scalar and vector math through the native Cython backend."""

import math

import numpy as np
import pytest
import torch

import tilelang
import tilelang.cpu.language as T


OPS = (
    "exp",
    "exp2",
    "erf",
    "log",
    "log2",
    "log10",
    "log1p",
    "tanh",
    "tan",
    "trunc",
    "atan",
    "atanh",
    "cos",
    "acos",
    "cosh",
    "acosh",
    "sin",
    "asin",
    "sinh",
    "asinh",
    "sqrt",
    "floor",
    "ceil",
    "round",
    "nearbyint",
)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("length", [256, 259])
def test_cpu_unary_math(dtype, length):
    @T.prim_func
    def unary_math(A: T.Tensor((25, length), dtype), B: T.Tensor((25, length), dtype)):
        for i in T.Parallel(length):
            B[0, i] = T.exp(A[0, i])
        for i in T.Parallel(length):
            B[1, i] = T.exp2(A[1, i])
        for i in T.Parallel(length):
            B[2, i] = T.erf(A[2, i])
        for i in T.Parallel(length):
            B[3, i] = T.log(A[3, i])
        for i in T.Parallel(length):
            B[4, i] = T.log2(A[4, i])
        for i in T.Parallel(length):
            B[5, i] = T.log10(A[5, i])
        for i in T.Parallel(length):
            B[6, i] = T.log1p(A[6, i])
        for i in T.Parallel(length):
            B[7, i] = T.tanh(A[7, i])
        for i in T.Parallel(length):
            B[8, i] = T.tan(A[8, i])
        for i in T.Parallel(length):
            B[9, i] = T.trunc(A[9, i])
        for i in T.Parallel(length):
            B[10, i] = T.atan(A[10, i])
        for i in T.Parallel(length):
            B[11, i] = T.atanh(A[11, i])
        for i in T.Parallel(length):
            B[12, i] = T.cos(A[12, i])
        for i in T.Parallel(length):
            B[13, i] = T.acos(A[13, i])
        for i in T.Parallel(length):
            B[14, i] = T.cosh(A[14, i])
        for i in T.Parallel(length):
            B[15, i] = T.acosh(A[15, i])
        for i in T.Parallel(length):
            B[16, i] = T.sin(A[16, i])
        for i in T.Parallel(length):
            B[17, i] = T.asin(A[17, i])
        for i in T.Parallel(length):
            B[18, i] = T.sinh(A[18, i])
        for i in T.Parallel(length):
            B[19, i] = T.asinh(A[19, i])
        for i in T.Parallel(length):
            B[20, i] = T.sqrt(A[20, i])
        for i in T.Parallel(length):
            B[21, i] = T.floor(A[21, i])
        for i in T.Parallel(length):
            B[22, i] = T.ceil(A[22, i])
        for i in T.Parallel(length):
            B[23, i] = T.round(A[23, i])
        for i in T.Parallel(length):
            B[24, i] = T.nearbyint(A[24, i])

    kernel = tilelang.compile(unary_math, target="c", target_host="c", execution_backend="cython")
    if length == 256:
        vector_type = {"float16": "half8", "float32": "float4", "float64": "double2"}[dtype]
        assert vector_type in kernel.get_kernel_source()

    torch_dtype = getattr(torch, dtype)
    values = torch.linspace(-2, 2, length, dtype=torch_dtype, device="cpu").repeat(len(OPS), 1)
    for i, op in enumerate(OPS):
        if op in ("log", "log2", "log10", "sqrt"):
            values[i] = torch.linspace(0.125, 4, length, dtype=torch_dtype)
        elif op == "acosh":
            values[i] = torch.linspace(1, 5, length, dtype=torch_dtype)
        elif op in ("asin", "acos", "atanh", "log1p"):
            values[i] = torch.linspace(-0.9, 0.9, length, dtype=torch_dtype)
        values[i, :8] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 0.5, -0.5, 1.5], dtype=torch_dtype)

    output = torch.empty_like(values)
    kernel(values, output)
    refs = {
        "asin": np.arcsin,
        "acos": np.arccos,
        "atan": np.arctan,
        "asinh": np.arcsinh,
        "acosh": np.arccosh,
        "atanh": np.arctanh,
        "erf": np.vectorize(math.erf, otypes=[np.float64]),
        "round": lambda x: np.copysign(np.floor(np.abs(x) + 0.5), x),
        "nearbyint": np.rint,
    }
    # Compute independent references in float64, then round once to the output
    # dtype. This also covers NaNs, domain errors, infinities and signed zeros.
    tolerance = {"float16": 1e-3, "float32": 2e-6, "float64": 1e-12}[dtype]
    with np.errstate(all="ignore"):
        for i, op in enumerate(OPS):
            reference = refs.get(op, getattr(np, op, None))(values[i].double().numpy())
            expected = torch.from_numpy(reference).to(torch_dtype)
            torch.testing.assert_close(output[i], expected, rtol=tolerance, atol=tolerance, equal_nan=True)
            zeros = expected == 0
            torch.testing.assert_close(torch.signbit(output[i, zeros]), torch.signbit(expected[zeros]))

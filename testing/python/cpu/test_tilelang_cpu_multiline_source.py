"""Inline imported C source must retain its literal contents during parsing."""

import torch

import tilelang
import tilelang.cpu.language as T


def test_multiline_kernel_prelude_compiles_and_executes():
    @T.prim_func
    def add_offset(A: T.Tensor((4,), "int32"), B: T.Tensor((4,), "int32")):
        with T.Kernel(
            1,
            prelude="""
extern "C" int add_seventeen(int value) {
    return value + 17;
}
""",
        ):
            for i in T.serial(4):
                B[i] = T.call_extern("int32", "add_seventeen", A[i])

    kernel = tilelang.compile(add_offset, target="c", target_host="c", execution_backend="cython")
    values = torch.arange(4, dtype=torch.int32)
    output = torch.empty_like(values)
    kernel(values, output)
    torch.testing.assert_close(output, values + 17)


def test_multiline_import_source_compiles_and_executes():
    @T.prim_func
    def multiply(A: T.Tensor((4,), "int32"), B: T.Tensor((4,), "int32")):
        with T.Kernel(1):
            T.import_source(r"""
// The source literal can contain backslashes: \n
extern "C" int multiply_by_three(int value) {
    return value * 3;
}
""")
            for i in T.serial(4):
                B[i] = T.call_extern("int32", "multiply_by_three", A[i])

    kernel = tilelang.compile(multiply, target="c", target_host="c", execution_backend="cython")
    values = torch.arange(4, dtype=torch.int32)
    output = torch.empty_like(values)
    kernel(values, output)
    torch.testing.assert_close(output, values * 3)

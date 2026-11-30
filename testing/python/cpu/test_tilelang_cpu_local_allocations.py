"""CPU local storage must not exhaust the native thread's stack."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import tilelang
import tilelang.cpu.language as T
from tilelang import tvm
from tilelang.contrib.cc import get_cplus_compiler
from tilelang.env import TILELANG_TEMPLATE_PATH


def normalization(length):
    @T.prim_func
    def normalize(A: T.Tensor((length,), "float32"), B: T.Tensor((length,), "float32")):
        with T.Kernel(1):
            local = T.alloc_local((length,), "float32")
            total = T.alloc_local((1,), "float32")
            T.copy(A, local)
            T.reduce_sum(local, total, dim=0)
            for i in T.serial(length):
                B[i] = local[i] / total[0]

    return normalize


def run_normalization(length):
    kernel = tilelang.compile(normalization(length), target="c", target_host="c", execution_backend="cython")
    a = torch.arange(length, dtype=torch.int32).remainder(8).float()
    b = torch.empty_like(a)
    reference = a / a.sum()
    for _ in range(2):
        kernel(a, b)
        torch.testing.assert_close(b, reference, rtol=0, atol=0)
    return kernel


def test_small_local_arrays_remain_on_stack():
    kernel = run_normalization(1024)
    assert "CPUHeapBuffer" not in kernel.get_kernel_source()


def test_large_local_normalization_completes_in_native_subprocess():
    # Isolate the original native stack overflow so the regression reports a
    # failed test rather than terminating the entire test runner.
    repo = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--large-normalization"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert "large normalization passed" in result.stdout


def test_multiple_live_buffers_share_the_stack_budget():
    length = 8192

    @T.prim_func
    def combine(A: T.Tensor((length,), "float32"), B: T.Tensor((length,), "float32")):
        with T.Kernel(1):
            first = T.alloc_local((length,), "float32")
            second = T.alloc_local((length,), "float32")
            third = T.alloc_local((length,), "float32")
            T.copy(A, first)
            for i in T.serial(length):
                second[i] = A[i] * 2
                third[i] = A[i] * 3
            for i in T.serial(length):
                B[i] = first[i] + second[i] + third[i]

    kernel = tilelang.compile(combine, target="c", target_host="c", execution_backend="cython")
    assert "CPUHeapBuffer" in kernel.get_kernel_source()
    a = torch.arange(length, dtype=torch.float32).remainder(17)
    b = torch.empty_like(a)
    kernel(a, b)
    torch.testing.assert_close(b, a * 6, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "float64", "int32", "int64", "bool"])
def test_heap_local_storage_preserves_scalar_dtype(dtype):
    length = 65537

    @T.prim_func
    def copy_local(A: T.Tensor((length,), dtype), B: T.Tensor((length,), dtype)):
        with T.Kernel(1):
            local = T.alloc_local((length,), dtype)
            for i in T.serial(length):
                local[i] = A[i]
            for i in T.serial(length):
                B[i] = local[i]

    kernel = tilelang.compile(copy_local, target="c", target_host="c", execution_backend="cython")
    assert "CPUHeapBuffer" in kernel.get_kernel_source()
    a = torch.arange(length, dtype=torch.int32).remainder(7).to(getattr(torch, dtype))
    b = torch.empty_like(a)
    kernel(a, b)
    torch.testing.assert_close(b, a, rtol=0, atol=0)


def test_stack_budget_resets_for_each_generated_function():
    with tvm.target.Target("c"):
        lowered = tilelang.lower(normalization(8192), target="c", target_host="c")
    functions = list(lowered.device_mod.functions.values())
    assert len(functions) == 1
    first = functions[0].with_attr("global_symbol", "normalize_first")
    second = functions[0].with_attr("global_symbol", "normalize_second")
    module = tvm.IRModule({"normalize_first": first, "normalize_second": second})
    source = tvm.ffi.get_global_func("target.build.tilelang_c")(module, tvm.target.Target("c")).inspect_source()
    assert "CPUHeapBuffer" not in source


def test_heap_owner_alignment_and_unwinding(tmp_path):
    source = tmp_path / "heap_owner.cc"
    source.write_text(r"""
#include <tl_templates/cpp/common.h>
#include <cassert>
#include <cstdint>
#include <stdexcept>

struct Tracked {
  static int live, calls, fail;
  Tracked() {
    if (++calls == fail) throw std::runtime_error("construction");
    ++live;
  }
  ~Tracked() { --live; }
};
int Tracked::live = 0;
int Tracked::calls = 0;
int Tracked::fail = -1;

void early_return() {
  using Block = tl::CPUHeapBuffer<Tracked, 17, 128>;
  std::unique_ptr<Block> owner(new Block);
  assert(reinterpret_cast<std::uintptr_t>(owner->data) % 128 == 0);
  assert(Tracked::live == 17);
}

int main() {
  using Natural = tl::CPUHeapBuffer<double, 17, 1>;
  static_assert(alignof(Natural) >= alignof(double));
  std::unique_ptr<Natural> natural(new Natural);
  assert(reinterpret_cast<std::uintptr_t>(natural->data) % alignof(double) == 0);
  early_return();
  assert(Tracked::live == 0);
  try {
    using Block = tl::CPUHeapBuffer<Tracked, 17, 128>;
    std::unique_ptr<Block> owner(new Block);
    throw std::runtime_error("body");
  } catch (const std::runtime_error &) {}
  assert(Tracked::live == 0);
  Tracked::calls = 0;
  Tracked::fail = 5;
  try {
    using Block = tl::CPUHeapBuffer<Tracked, 17, 128>;
    std::unique_ptr<Block> owner(new Block);
    assert(false);
  } catch (const std::runtime_error &) {}
  assert(Tracked::live == 0);
}
""")
    executable = tmp_path / ("heap_owner.exe" if os.name == "nt" else "heap_owner")
    subprocess.run(
        [get_cplus_compiler(), "-std=c++17", "-I" + TILELANG_TEMPLATE_PATH, str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    if "--large-normalization" in sys.argv:
        if os.name != "nt":
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        run_normalization(3 * 1024 * 1024)
        print("large normalization passed")

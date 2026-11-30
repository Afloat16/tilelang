"""Measure actual TileLang CPU matrix kernels, including JIT and output allocation.

Run from a TileLang source checkout with the native libraries built. The
unmodified source uses --stage before; the patched source uses --stage after.
Both configurations go through tilelang.compile and the real Cython adapter.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time


def cpu_time():
    # Include the C++ compiler subprocess during the JIT phase.
    return time.process_time() + resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(
        resource.RUSAGE_CHILDREN
    ).ru_stime


def checksum(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["before", "after"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cpu", type=int, default=int(os.environ.get("BENCHMARK_CPU", "7")))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    root = args.root.resolve()
    sys.path.insert(0, str(root))

    import torch
    import tilelang

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tilelang.disable_cache()
    spec = importlib.util.spec_from_file_location("native_cpu_tgemm", root / "testing/python/cpu/test_tilelang_cpu_tgemm.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    flags = {"before": None, "after": ["-O2"]} if args.stage == "before" else {"before": ["-O0"], "after": None}
    result = {
        "stage": args.stage,
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "tilelang": tilelang.__version__,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "cache_enabled": tilelang.is_cache_enabled(),
        "compile_flags": flags,
        "measurement": "full public kernel invocation, including output allocation and Python/Cython dispatch",
        "warmups_each": 2,
        "order": ["before", "after", "after", "before"] * 2,
        "workloads": [],
    }

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    for size, block, repeats in [(128, 64, 12), (256, 64, 6), (512, 128, 2)]:
        torch.manual_seed(9127 + size)
        a = torch.randn((size, size), dtype=torch.float32)
        b = torch.randn((size, size), dtype=torch.float32)
        expected = a @ b
        workload = {"shape": [size, size, size], "blocks": [block] * 3, "repeats_per_sample": repeats, "compilation": {}, "samples": []}
        result["workloads"].append(workload)
        kernels = {}
        first_outputs = {}
        for label in ("before", "after"):
            wall = time.perf_counter()
            cpu = cpu_time()
            func = native.matmul(size, size, size, block, block, block)
            kernel = tilelang.compile(func, out_idx=[2], target="c", target_host="c", compile_flags=flags[label])
            compile_cpu = cpu_time() - cpu
            compile_wall = time.perf_counter() - wall
            wall = time.perf_counter()
            cpu = cpu_time()
            output = kernel(a, b)
            first_call_cpu = cpu_time() - cpu
            first_call_wall = time.perf_counter() - wall
            torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)
            kernels[label] = kernel
            first_outputs[label] = output
            workload["compilation"][label] = {
                "cpu_s_including_children": compile_cpu,
                "wall_s": compile_wall,
                "first_call_cpu_s": first_call_cpu,
                "first_call_wall_s": first_call_wall,
                "compile_plus_first_call_cpu_s": compile_cpu + first_call_cpu,
                "compile_plus_first_call_wall_s": compile_wall + first_call_wall,
                "execution_backend": kernel.execution_backend,
                "output_sha256": checksum(output),
                "max_abs_error_vs_torch": float((output - expected).abs().max()),
            }
            save()

        workload["before_after_bitwise_equal"] = torch.equal(first_outputs["before"], first_outputs["after"])
        workload["before_after_max_abs_error"] = float((first_outputs["before"] - first_outputs["after"]).abs().max())
        torch.testing.assert_close(first_outputs["before"], first_outputs["after"], atol=1e-2, rtol=1e-2)
        for label in ("before", "after"):
            for _ in range(result["warmups_each"]):
                kernels[label](a, b)

        for label in result["order"]:
            wall = time.perf_counter()
            cpu = cpu_time()
            for _ in range(repeats):
                output = kernels[label](a, b)
            elapsed_cpu = cpu_time() - cpu
            elapsed_wall = time.perf_counter() - wall
            torch.testing.assert_close(output, first_outputs[label], rtol=0, atol=0)
            workload["samples"].append({"variant": label, "total_cpu_s": elapsed_cpu, "total_wall_s": elapsed_wall, "cpu_s_per_call": elapsed_cpu / repeats, "wall_s_per_call": elapsed_wall / repeats})
            save()
        workload["median_cpu_s_per_call"] = {
            label: statistics.median(sample["cpu_s_per_call"] for sample in workload["samples"] if sample["variant"] == label)
            for label in ("before", "after")
        }
        workload["median_wall_s_per_call"] = {
            label: statistics.median(sample["wall_s_per_call"] for sample in workload["samples"] if sample["variant"] == label)
            for label in ("before", "after")
        }
        saved_cpu = workload["median_cpu_s_per_call"]["before"] - workload["median_cpu_s_per_call"]["after"]
        extra_jit_cpu = workload["compilation"]["after"]["cpu_s_including_children"] - workload["compilation"]["before"]["cpu_s_including_children"]
        workload["compile_cost_break_even_calls_cpu"] = max(0, extra_jit_cpu) / saved_cpu if saved_cpu > 0 else None
        save()
        print(json.dumps({"shape": workload["shape"], "median_cpu_s_per_call": workload["median_cpu_s_per_call"], "median_wall_s_per_call": workload["median_wall_s_per_call"], "compile_cost_break_even_calls_cpu": workload["compile_cost_break_even_calls_cpu"], "bitwise_equal": workload["before_after_bitwise_equal"]}), flush=True)


if __name__ == "__main__":
    main()

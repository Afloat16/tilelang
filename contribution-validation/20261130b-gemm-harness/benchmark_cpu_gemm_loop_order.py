"""Measure full public CPU GEMM calls with original and reordered scalar lowering."""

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
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + child.ru_utime + child.ru_stime


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checksum(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=7)
    parser.add_argument('--optimization', choices=['default', 'O2'], default='O2')
    parser.add_argument('--case-index', type=int, action='append')
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    import tilelang
    from tilelang.cpu.op.gemm.gemm_scalar import GemmScalar

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tilelang.disable_cache()
    native = load_module('native_cpu_tgemm', root / 'testing/python/cpu/test_tilelang_cpu_tgemm.py')
    original = load_module('original_cpu_gemm_lower', args.baseline.resolve()).GemmScalar.lower
    current = GemmScalar.lower
    variants = {'before': original, 'after': current}
    flags = ['-O2'] if args.optimization == 'O2' else None
    report = {
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'baseline_lower_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'current_lower_sha256': hashlib.sha256((root / 'tilelang/cpu/op/gemm/gemm_scalar.py').read_bytes()).hexdigest(),
        'platform': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__,
        'compiler': subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(), 'compile_flags': flags,
        'cache_enabled': tilelang.is_cache_enabled(), 'order': ['before', 'after', 'after', 'before'] * 2,
        'warmups_each': 10, 'measurement': 'full public kernel call with output allocation and Cython dispatch',
        'workloads': [],
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    # All transpose combinations, tiny and tail tiles, rectangular and larger GEMMs.
    cases = [
        (32, 32, 32, 32, False, False, 5000),
        (128, 128, 128, 64, False, False, 600),
        (128, 128, 128, 64, True, False, 600),
        (128, 128, 128, 64, False, True, 200),
        (128, 128, 128, 64, True, True, 200),
        (129, 193, 65, 64, False, False, 150),
        (256, 512, 128, 64, False, False, 80),
        (512, 512, 512, 128, False, False, 10),
        (256, 512, 256, 128, False, False, 30),
        (512, 512, 512, 128, True, False, 10),
        (257, 385, 129, 128, False, False, 20),
        (512, 512, 512, 128, False, True, 10),
        (1024, 1024, 512, 128, False, False, 3),
    ]
    for case_index, (m, n, k, block, trans_a, trans_b, repeats) in enumerate(cases):
        if args.case_index is not None and case_index not in args.case_index:
            continue
        if flags is None:
            repeats = max(1, repeats // 15)
        torch.manual_seed(1203 + m + n + k)
        a = torch.randn((k, m) if trans_a else (m, k), dtype=torch.float32)
        b = torch.randn((n, k) if trans_b else (k, n), dtype=torch.float32)
        expected = native.ref_matmul(a, b, trans_a, trans_b)
        workload = {'shape': [m, n, k], 'block': block, 'trans_a': trans_a, 'trans_b': trans_b,
                    'repeats_per_sample': repeats, 'compilation': {}, 'samples': []}
        report['workloads'].append(workload)
        kernels, references = {}, {}
        for label, lower in variants.items():
            GemmScalar.lower = lower
            wall, cpu = time.perf_counter(), cpu_time()
            function = native.matmul(m, n, k, block, block, block, trans_A=trans_a, trans_B=trans_b)
            kernel = tilelang.compile(function, out_idx=[2], target='c', target_host='c', execution_backend='cython', compile_flags=flags)
            compilation = {'cpu_s': cpu_time() - cpu, 'wall_s': time.perf_counter() - wall,
                           'kernel_source_sha256': hashlib.sha256(kernel.get_kernel_source().encode()).hexdigest()}
            source_path = args.output.with_name(f'{args.output.stem}-{m}-{n}-{k}-{int(trans_a)}{int(trans_b)}-{label}.cpp')
            source_path.write_text(kernel.get_kernel_source())
            kernels[label] = kernel
            references[label] = kernel(a, b)
            torch.testing.assert_close(references[label], expected, rtol=1e-2, atol=1e-2)
            compilation['output_sha256'] = checksum(references[label])
            workload['compilation'][label] = compilation
            save()
        GemmScalar.lower = current
        workload['bitwise_equal'] = torch.equal(references['before'], references['after'])
        torch.testing.assert_close(references['before'], references['after'], atol=0, rtol=0)
        for label in variants:
            for _ in range(report['warmups_each']):
                kernels[label](a, b)
        for label in report['order']:
            wall, cpu = time.perf_counter(), cpu_time()
            for _ in range(repeats):
                output = kernels[label](a, b)
            elapsed_cpu, elapsed_wall = cpu_time() - cpu, time.perf_counter() - wall
            torch.testing.assert_close(output, references[label], rtol=0, atol=0)
            workload['samples'].append({'variant': label, 'cpu_s_per_call': elapsed_cpu / repeats,
                                        'wall_s_per_call': elapsed_wall / repeats})
            save()
        workload['median_cpu_s'] = {label: statistics.median(s['cpu_s_per_call'] for s in workload['samples'] if s['variant'] == label) for label in variants}
        workload['median_wall_s'] = {label: statistics.median(s['wall_s_per_call'] for s in workload['samples'] if s['variant'] == label) for label in variants}
        workload['speedup'] = workload['median_cpu_s']['before'] / workload['median_cpu_s']['after']
        save()
        print(json.dumps({key: workload[key] for key in ['shape', 'trans_a', 'trans_b', 'median_cpu_s', 'median_wall_s', 'speedup', 'bitwise_equal']}), flush=True)


if __name__ == '__main__':
    main()

"""Fresh-process cold JIT and first invocation costs for CPU Cython kernels."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time


def cpu_time():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + child.ru_utime + child.ru_stime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path)
    parser.add_argument('--variant', choices=['before', 'after'])
    parser.add_argument('--size', type=int)
    parser.add_argument('--cpu', type=int, default=int(os.environ.get('BENCHMARK_CPU', '7')))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    root = args.root.resolve()
    if args.variant is None:
        report = {'order_each_size': ['before', 'after', 'after', 'before'],
                  'cpu_affinity': [args.cpu], 'samples': [],
                  'comparison': 'Each fresh process runs patched source: explicit -O0 reproduces the original compiler default; no flag uses the new -O2 default.'}
        for size in (128, 512):
            for variant in report['order_each_size']:
                wall = time.perf_counter()
                run = subprocess.run([sys.executable, __file__, '--root', str(root), '--variant', variant,
                                      '--size', str(size), '--cpu', str(args.cpu)], capture_output=True, text=True, check=True)
                total_wall = time.perf_counter() - wall
                line = next(line for line in run.stdout.splitlines() if line.startswith('CHILD_RESULT='))
                sample = json.loads(line.split('=', 1)[1])
                sample['cold_process_total_wall_s'] = total_wall
                report['samples'].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + '\n')
                print(json.dumps(sample), flush=True)
        report['medians'] = {str(size): {variant: {
            field: statistics.median(sample[field] for sample in report['samples'] if sample['size'] == size and sample['variant'] == variant)
            for field in ['compile_cpu_s', 'compile_wall_s', 'first_call_cpu_s', 'first_call_wall_s',
                          'compile_and_first_call_cpu_s', 'compile_and_first_call_wall_s', 'cold_process_total_wall_s']
        } for variant in ('before', 'after')} for size in (128, 512)}
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        return

    startup_wall, startup_cpu = time.perf_counter(), cpu_time()
    sys.path.insert(0, str(root))
    import torch
    import tilelang

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tilelang.disable_cache()
    spec = importlib.util.spec_from_file_location('native_cpu_tgemm', root / 'testing/python/cpu/test_tilelang_cpu_tgemm.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    torch.manual_seed(9127 + args.size)
    a = torch.randn((args.size, args.size), dtype=torch.float32)
    b = torch.randn((args.size, args.size), dtype=torch.float32)
    expected = a @ b
    startup = {'imports_and_input_cpu_s': cpu_time() - startup_cpu, 'imports_and_input_wall_s': time.perf_counter() - startup_wall}
    block = 64 if args.size == 128 else 128
    flags = ['-O0'] if args.variant == 'before' else None
    wall, cpu = time.perf_counter(), cpu_time()
    func = native.matmul(args.size, args.size, args.size, block, block, block)
    kernel = tilelang.compile(func, out_idx=[2], target='c', target_host='c', compile_flags=flags)
    compile_cpu, compile_wall = cpu_time() - cpu, time.perf_counter() - wall
    wall, cpu = time.perf_counter(), cpu_time()
    output = kernel(a, b)
    first_cpu, first_wall = cpu_time() - cpu, time.perf_counter() - wall
    torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)
    sample = {'size': args.size, 'variant': args.variant, 'compile_flags': flags,
              'backend': kernel.execution_backend, **startup,
              'compile_cpu_s': compile_cpu, 'compile_wall_s': compile_wall,
              'first_call_cpu_s': first_cpu, 'first_call_wall_s': first_wall,
              'compile_and_first_call_cpu_s': compile_cpu + first_cpu,
              'compile_and_first_call_wall_s': compile_wall + first_wall}
    print('CHILD_RESULT=' + json.dumps(sample), flush=True)


if __name__ == '__main__':
    main()

import argparse
import hashlib
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.root.resolve()))
import torch
import tilelang
import tilelang.cpu.language as T
from tilelang import tvm
from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter

cache_loads = []
original_from_database = CythonKernelAdapter.from_database.__func__


def record_cache_load(cls, *args, **kwargs):
    cache_loads.append(True)
    return original_from_database(cls, *args, **kwargs)


CythonKernelAdapter.from_database = classmethod(record_cache_load)


@T.prim_func
def kernel(A: T.Tensor((4,), 'float16'), B: T.Tensor((4,), 'float16'), alpha: T.float16):
    with T.Kernel(1):
        for i in T.grid(4):
            B[i] = A[i] * alpha


with tvm.target.Target('c'):
    compiled = tilelang.compile(kernel, out_idx=[1], target='c', target_host='c', execution_backend='cython')
report = {
    'source_sha256': hashlib.sha256((args.root / 'tilelang/jit/adapter/wrapper.py').read_bytes()).hexdigest(),
    'adapter_cache_loads': len(cache_loads),
    'device_source': compiled.get_kernel_source(),
    'host_source': compiled.adapter.get_host_source(),
    'cases': [],
}
a = torch.tensor([1.0, 2.0, -3.0, 0.5], dtype=torch.float16)
for alpha in [1.5, -2.25, 0.5]:
    actual = compiled(a, alpha)
    expected = a * torch.tensor(alpha, dtype=torch.float16)
    row = {'alpha': alpha, 'actual': actual.tolist(), 'expected': expected.tolist(), 'equal': torch.equal(actual, expected)}
    report['cases'].append(row)
    print(json.dumps(row), flush=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'adapter_cache_loads': len(cache_loads), 'output': str(args.output)}), flush=True)

"""Targeted public-API comparison for GEMM shape and alias contracts."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tilelang-gemm'))
os.sched_setaffinity(0, {3})
import torch
import tilelang
import tilelang.cpu.language as T
from tilelang.cpu.op.gemm.gemm_scalar import GemmScalar

torch.set_num_threads(1)
tilelang.disable_cache()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

baseline = load('baseline_scalar', ROOT / 'tile-gemm-baseline-lower.py').GemmScalar.lower
current = GemmScalar.lower
native = load('native_tgemm', ROOT / 'tilelang-gemm/testing/python/cpu/test_tilelang_cpu_tgemm.py')
report = {}
outputs = {}
for variant, lower in [('before', baseline), ('after', current)]:
    GemmScalar.lower = lower
    seen = []
    def observe(self, *args, **kwargs):
        seen.append({'M': self.M, 'N': self.N, 'K': self.K,
                     'types': [type(self.M).__name__, type(self.N).__name__, type(self.K).__name__],
                     'scopes': [self.A.scope(), self.B.scope(), self.C.scope()]})
        return lower(self, *args, **kwargs)
    GemmScalar.lower = observe
    m, n, k = T.dynamic('m, n, k')
    kernel = tilelang.compile(native.matmul(m, n, k, 4, 128, 128), target='c', target_host='c',
                              execution_backend='cython', out_idx=[2], compile_flags=['-O2'])
    torch.manual_seed(1203)
    a, b = torch.randn(3, 129), torch.randn(129, 131)
    output = kernel(a, b)
    torch.testing.assert_close(output, a @ b, rtol=1e-3, atol=1e-4)
    outputs[(variant, 'dynamic')] = output
    report[variant] = {'dynamic_tiles': seen, 'dynamic_output_sha256': hashlib.sha256(output.numpy().tobytes()).hexdigest()}
    def symbolic_factory():
        @T.prim_func
        def symbolic(A: T.Tensor((m, k), T.float32), B: T.Tensor((k, n), T.float32), C: T.Tensor((m, n), T.float32)):
            with T.Kernel(1):
                T.gemm(A, B, C)
        return symbolic
    try:
        tilelang.compile(symbolic_factory(), target='c', target_host='c', execution_backend='cython')
    except Exception as error:
        report[variant]['symbolic_error'] = str(error)
    else:
        raise AssertionError('Fully symbolic GEMM tile unexpectedly accepted')

    @T.prim_func
    def alias(A: T.Tensor((1, 128), T.float32), B: T.Tensor((128, 128), T.float32), C: T.Tensor((1, 128), T.float32)):
        with T.Kernel(1):
            T.annotate_restrict_buffers(A, C)
            T.gemm(A, B, C)
    kernel = tilelang.compile(alias, target='c', target_host='c', execution_backend='cython', compile_flags=['-O2'])
    a = torch.arange(128, dtype=torch.float32).reshape(1, 128) / 128
    b = torch.full((128, 128), 0.001)
    expected = a.clone() + a.clone() @ b
    kernel(a, b, a)
    outputs[(variant, 'alias')] = a
    report[variant]['alias_mathematical_error'] = (a - expected).abs().max().item()
    report[variant]['alias_source_sha256'] = hashlib.sha256(kernel.get_kernel_source().encode()).hexdigest()

GemmScalar.lower = current
report['dynamic_bitwise_equal'] = torch.equal(outputs[('before', 'dynamic')], outputs[('after', 'dynamic')])
report['alias_bitwise_equal'] = torch.equal(outputs[('before', 'alias')], outputs[('after', 'alias')])
report['alias_max_difference'] = (outputs[('before', 'alias')] - outputs[('after', 'alias')]).abs().max().item()
Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

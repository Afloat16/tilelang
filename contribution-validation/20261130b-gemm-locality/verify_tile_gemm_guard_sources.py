"""Verify the alias guard leaves all benchmarked generated C unchanged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tilelang-gemm'))
os.sched_setaffinity(0, {3})
import tilelang

tilelang.disable_cache()
spec = importlib.util.spec_from_file_location('native_tgemm', ROOT / 'tilelang-gemm/testing/python/cpu/test_tilelang_cpu_tgemm.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
report = []
for optimization in ['o2', 'default']:
    previous = json.loads((ROOT / f'tile-gemm-selected-{optimization}.json').read_text())
    for case in previous['workloads']:
        m, n, k = case['shape']
        block = case['block']
        kernel = tilelang.compile(native.matmul(m, n, k, block, block, block, case['trans_a'], case['trans_b']),
                                  out_idx=[2], target='c', target_host='c', execution_backend='cython',
                                  compile_flags=['-O2'] if optimization == 'o2' else None)
        digest = hashlib.sha256(kernel.get_kernel_source().encode()).hexdigest()
        expected = case['compilation']['after']['kernel_source_sha256']
        assert digest == expected, (optimization, case['shape'], case['trans_a'], case['trans_b'], digest, expected)
        report.append({'optimization': optimization, 'shape': case['shape'], 'trans_a': case['trans_a'],
                       'trans_b': case['trans_b'], 'generated_c_sha256': digest, 'matches_measured_revision': True})
        (ROOT / 'tile-gemm-guard-source-equivalence.json').write_text(json.dumps(report, indent=2) + '\n')
print(f'All {len(report)} generated kernels are byte-identical to the measured revision.')

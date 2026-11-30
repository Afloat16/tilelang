import json
import resource
import sys
from pathlib import Path

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, str(Path(__file__).parent / 'tilelang-half-baseline'))
import tilelang
import tilelang.cpu.language as T
import torch

length = int(sys.argv[1])


@T.prim_func
def normalize(A: T.Tensor((length,), 'float32'), B: T.Tensor((length,), 'float32')):
    with T.Kernel(1):
        local = T.alloc_local((length,), 'float32')
        total = T.alloc_local((1,), 'float32')
        T.copy(A, local)
        T.reduce_sum(local, total, dim=0)
        for i in T.serial(length):
            B[i] = local[i] / total[0]


kernel = tilelang.compile(normalize, target='c', target_host='c', execution_backend='cython')
print(json.dumps({'stage': 'compiled', 'length': length,
                  'stack_limit_bytes': resource.getrlimit(resource.RLIMIT_STACK)[0],
                  'source': kernel.get_kernel_source()}), flush=True)
a = torch.ones(length)
b = torch.empty_like(a)
kernel(a, b)
torch.testing.assert_close(b, a / a.sum(), rtol=1e-6, atol=0)
print(json.dumps({'stage': 'passed', 'first': b[0].item(), 'last': b[-1].item()}), flush=True)

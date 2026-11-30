import os

if os.environ.get('TILE_HEAP_BOOTSTRAPPING') != '1':
    os.environ['TILE_HEAP_BOOTSTRAPPING'] = '1'
    try:
        import ctypes
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / 'tilelang-heap'))
        import tilelang
        from tilelang import tvm
        plugin = ctypes.CDLL(str(root / 'tile-heap-codegen-plugin.so'), mode=ctypes.RTLD_LOCAL)
        tvm.ffi.register_global_func('target.build.tilelang_c', tvm.ffi.get_global_func('validation.build.tilelang_c_heap'), override=True)
    finally:
        os.environ.pop('TILE_HEAP_BOOTSTRAPPING', None)

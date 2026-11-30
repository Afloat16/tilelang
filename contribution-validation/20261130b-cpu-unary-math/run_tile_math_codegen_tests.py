import ctypes
import sys
from pathlib import Path

root = Path(__file__).parent / "tilelang-math"
sys.path.insert(0, str(root))
import tilelang
from tilelang import tvm

plugin = ctypes.CDLL(str(Path(__file__).parent / "tile-math-codegen-plugin.so"), mode=ctypes.RTLD_LOCAL)
tvm.ffi.register_global_func("target.build.tilelang_c", tvm.ffi.get_global_func("validation.build.tilelang_c_math"), override=True)
import pytest

raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(root / "testing/python/cpu/test_tilelang_cpu_math.py"), "--junitxml=" + str(Path(__file__).parent / "tile-math-codegen-tests.xml")]))

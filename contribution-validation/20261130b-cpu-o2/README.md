# CPU Cython default optimization evidence

Source commit: `9151c64c5dfb74516d6c1b0ed0f2124c9424de03`.
Independent parent: `20f39b93c48fd98b930fac68adfe2b2ccbebebe9`.

The serial CPU Cython adapter invoked the C++ compiler without an optimization
level. The source change adds `-O2` only when the caller supplied no `-O` flag.
Explicit optimization flags retain their order, including repeated levels.
GPU adapters and floating-point contraction settings are unchanged.

## Native regression and project gates

The new compiler probe is a real `tilelang.compile` CPU kernel that returns the
compiler's `__OPTIMIZE__`/`__OPTIMIZE_SIZE__` state. The original implementation
fails the default case (`0 != 1`), with 22 other toolchain tests passing. The
patched full CPU suite passes: **219 passed, 6 skipped**. Explicit `-O0`, `-Os`,
`-O0 -O2`, and `-O2 -O0` cases execute real compiled kernels.

The repository's `format.sh --files` and all applicable pre-commit hooks pass.
Exact-source CI checks out the source commit, verifies the native-library
provenance below, demonstrates the original failure, runs all CPU tests, and
runs the official formatter:
https://github.com/Afloat16/tilelang/actions/runs/46346344981

## Native-library provenance

The official release `v0.1.16` at
`640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1` differs from the parent only in
`.github/workflows/dist.yml`. All compiler, Python, CMake, and submodule sources
are identical. The TVM submodule is
`de131ae4dc0186e9046ff3619289212ee1556937`.

The CPU tests execute the current source checkout using the byte-identical
native libraries from the official release wheel, without installing the
wheel's Python source. Wheel URL, SHA-256, all 13 loaded library hashes, and
the exact changed-path proof are in `native-provenance.json` and
`release-base-diff.txt`.

## Full kernel measurements

The benchmark loads the existing `test_tilelang_cpu_tgemm.py::matmul` factory
and invokes the public `tilelang.compile` result. It includes output allocation
and Python/Cython dispatch. The default auto backend resolves to Cython.
Measurements use GCC 14.2.0, PyTorch 2.6.0+cpu, one fixed CPU (7), one intra-op
and inter-op thread, cache disabled, two warmups per variant and ABBAABBA order.
All timed outputs match their reference bitwise, and old/new outputs match
bitwise in every matrix size. Comparisons with PyTorch also pass.

| FP32 square GEMM | Original `-O0` CPU median | New default CPU median | Ratio |
| --- | ---: | ---: | ---: |
| 128 | 6.4995 ms | 0.3112 ms | 20.9x |
| 256 | 51.2992 ms | 2.2392 ms | 22.9x |
| 512 | 443.1909 ms | 34.9222 ms | 12.7x |

`benchmark-before.json` retains the initial comparison on the original source
(default versus explicit `-O2`). `benchmark-after.json` compares the committed
implementation's new default with explicit `-O0`. The after measurements were
taken before committing, so their recorded HEAD is the parent plus the source
diff, which is preserved as `source.patch`. No samples were discarded.

## Cold JIT cost

`cold-jit.json` uses a fresh process for each variant, ABBA order, two samples
per variant at sizes 128 and 512. CPU times include compiler child processes.
Imports/input initialization and whole-process wall times are also retained.

For 512, median JIT compilation CPU time increases from **0.8962 to 1.0605 s**
(18.3%). The faster first kernel call reduces compile-plus-first-call CPU time
from **1.3739 to 1.0978 s**. At 128 those totals are **0.9784 to 0.7989 s**.
The small cold sample count and shared host do not establish a universal
startup improvement; explicit `-O0` remains available when compile latency is
the priority. The hot-kernel results above are CPU-only, with no GPU claim.

## Reproduction

With a source checkout and native libraries available, run:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TILELANG_DISABLE_CACHE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python benchmark_cpu_cython_optimization.py --root /path/to/tilelang --stage after --cpu 0 --output after.json
python benchmark_cpu_cython_cold_jit.py --root /path/to/tilelang --cpu 0 --output cold.json
```

Choose an available CPU for the affinity argument. `--stage before` is intended
for the original parent checkout.

## Novelty and scope

The audit covered the author's complete nine-PR history (including closed PRs),
all 29 pre-existing fork branches and 2,234 upstream commits. The author had
eight open PRs when checked; no lower simultaneous-open cap was found in the
contribution instructions.

PR #3109 added optimization to the opt-in OpenMP path. This change covers the
current serial Cython default. Open PR #3634 proposes moving CPU execution to
TVM FFI; it does not fix the currently selected serial Cython compilation path.
The two source files in this patch do not depend on that migration.

# Large FP32 CPU GEMM tile locality

Source commit: `876849b1008948f15cd1cdf6c67375c9a762d87c`.
Independent parent: `20f39b93c48fd98b930fac68adfe2b2ccbebebe9`.

## Change and scope

For non-transposed FP32 B tiles with both N and K at least 128, using separate
local A/B/C allocations, the scalar CPU
GEMM lowering now traverses i-k-j instead of i-j-k. This walks B rows in memory
order and reuses each A value across a row. Every output still accumulates k
in ascending order. Other types, smaller tiles and transposed B keep their
original loop order. Global parameters and same-storage local operands also keep
the original order so opt-out noalias contracts are preserved. The selection avoids the small-tile regression found in
the unrestricted experiment; this is a measured CPU heuristic, not a claim
that one loop order is best for every compiler and processor.

The code is independent of the separately proposed default `-O2` change.
Both original and changed kernels use exactly the same flags in every pair.

## Real public-kernel measurements

The script loads the project's existing CPU GEMM factory, binds either the
exact parent `GemmScalar.lower` or the changed method, and compiles and calls
the real Cython CPU kernel. It includes tiled copies, output allocation and
Python/Cython dispatch. Source hashes, output hashes, compile costs, CPU times,
wall times and every sample are retained.

GCC 14.2.0, PyTorch 2.6.0+cpu, CPU 7, one intra-op/inter-op thread, cache off,
10 warmups per variant and ABBAABBA order. The unrelated native source build
was paused during the final measurements. All 13 workload pairs produce
bitwise-identical outputs. The eight unaffected cases produce byte-identical
generated C sources; their timing differences are measurement noise and are
not presented as gains.

### Explicit `-O2` on both variants

| M x N x K | Transpose A | Before CPU median | After CPU median | Ratio |
| --- | --- | ---: | ---: | ---: |
| 512 x 512 x 512 | No | 34.1649 ms | 22.3676 ms | 1.53x |
| 256 x 512 x 256 | No | 8.8955 ms | 6.1043 ms | 1.46x |
| 512 x 512 x 512 | Yes | 50.4084 ms | 20.8089 ms | 2.42x |
| 257 x 385 x 129 | No | 13.0290 ms | 9.1223 ms | 1.43x |
| 1024 x 1024 x 512 | No | 132.4316 ms | 84.9070 ms | 1.56x |

These cases use 128-sized tiles. Smaller 32/64 tiles and transposed B retain
the original C code. The rectangular tail case includes partial tiles.

### Existing upstream default (no optimization flag)

The same five changed workloads also improve in this run: respectively
499.228→442.225 ms, 118.681→107.078 ms, 485.050→436.762 ms,
186.260→170.216 ms and 1935.067→1837.585 ms. Those 5–13% differences are modest
on this shared machine; the explicit `-O2` sweep provides the stronger evidence.
All controls and raw observations are in `selected-default.json` and
`selected-o2.json`.

## Cold compilation cost

Eight fresh processes run ABBA comparisons at square sizes 512 and 1024 with
the same explicit `-O2` flags. These square workloads are distinct from the
1024 x 1024 x 512 hot case above. Median compilation CPU times are:

- 512: 1.0526→1.0497 s.
- 1024: 0.9053→0.9604 s, a 6.1% increase.

Median compile-plus-first-call CPU times are 1.0900→1.0729 s and
1.1929→1.1695 s. These small cold differences are not a general startup claim.
The first cold process includes an unusually long import/startup wall time;
it is retained in `cold-jit.json` and excluded from no samples. Compilation,
first-call, import and whole-process costs are reported separately.

## Correctness and project gates

- Complete native CPU suite: **226 passed, 6 skipped** (LLVM-only cases).
- Eight new cases check strict floating-point reduction order, both transpose
  flags, `clear_accum` on/off and writes to an offset output subregion. They
  compare every output element with the sequential-k reference exactly.
- Four additional cases cover same-local storage, non-restrict parameter aliases,
  `tirx.noalias=False`, and dynamic global shapes with fixed GEMM tiles.
- Official `format.sh --files`, all applicable pre-commit hooks and diff checks
  pass.
- Exact-source CI repeats native old/new kernel comparisons, the full CPU suite,
  the official formatter and native artifact provenance checks:
  https://github.com/Afloat16/tilelang/actions/runs/46351850457

This is a performance change: the original implementation is numerically
correct, and correctness is deliberately preserved. No artificial assertion
of a wrong baseline numerical answer is used.

## Shape and alias audit

The frontend already requires static tile dimensions: `_gemm_dense_slots`
rejects non-`IntImm` M/N/K. `GemmNode::InitFromDenseArgs` extracts those literals
into native `int m_, n_, k_` fields. A real dynamic M/N/K public kernel with
fixed local 4x128x128 tiles confirms Python integer dimensions and identical
original/changed output. A fully symbolic tile raises the same original error
before lowering on both variants.

An unrestricted interchange changed the original sequential behavior for aliased
operands. The final guard therefore accepts only separate local allocations.
Three native alias regressions failed the unguarded candidate and pass the final
source; those failures are not attributed to upstream. The paired public API
check reports bitwise-identical dynamic-shape and aliased-parameter outputs.

The performance measurements above were made with pre-guard source
`ef6033b29085a811d80ba12bbbbde4f3fcddd09f`. All 26 generated kernels (13 workloads,
each with default flags and explicit -O2) were recompiled after the guard and
have byte-identical generated C hashes. Their original full timing records are
retained without relabeling their source revision. The exact final source CI
also reruns the five changed real kernel comparisons.

Upstream advanced one commit during final checks, to
`1413cb19791c79313a14b7cd0c016f1a28fc488e`: #3326 touches only four Ascend backend
files. The independent exact parent remains 20f39b9 and has no overlap with this
change.

## Provenance and rejected experiments

The v0.1.16 native wheel is source-identical to the parent except for a CI
workflow file. The libraries are used with the current Python source checkout.
The exact wheel hash, 13 library hashes, TVM submodule SHA and tag/base
difference proof are retained alongside these results; CI verifies the proof.

The raw unrestricted loop-interchange results, explicit-parallel experiment and
vector-block experiment are retained under `experiments/`. Unrestricted
interchange regressed the smallest tile. The parallel-loop experiment was
rejected because an OpenMP inner region would be inappropriate; explicit
vector temporary blocks also performed poorly. None is part of the source
commit. The final source changes only the verified large-tile cases.

## Reproduction

```sh
git show 20f39b93c48fd98b930fac68adfe2b2ccbebebe9:tilelang/cpu/op/gemm/gemm_scalar.py > original-gemm-lower.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TILELANG_DISABLE_CACHE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python benchmark_cpu_gemm_loop_order.py --root /path/to/source --baseline original-gemm-lower.py --output optimized.json --cpu 0
python benchmark_cpu_gemm_loop_order.py --root /path/to/source --baseline original-gemm-lower.py --output default.json --cpu 0 --optimization default
python benchmark_cpu_gemm_cold_jit.py --root /path/to/source --baseline original-gemm-lower.py --output cold.json --cpu 0
```

Use an available CPU for affinity. The novelty audit covered all nine author
PRs, 29 pre-existing fork branches, all 2,234 upstream commits and related GEMM
PRs. #2917 fixes accumulation dtype, #3709 fixes output-region clearing, and
open #3637 adds an AMX backend; none contains this scalar loop-order strategy.

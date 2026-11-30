# Preserve multiline source literals in nested kernels

Source: `d85f89668eaafda10474184f94ba4ae0aa515e1c`.
Independent parent: `20f39b93c48fd98b930fac68adfe2b2ccbebebe9`.

## Production failure

The eager frontend removed the first line's indentation from every source line
before parsing a nested function. That also removed characters inside multiline
string literals. Inline `T.Kernel(prelude="""...""")` and
`T.import_source(r"""...""")` could lose C/C++ source characters or their closing
quotes, causing `SyntaxError: unterminated triple-quoted string literal` while
constructing an otherwise valid Python kernel.

The regression uses both public APIs with real C helpers, then compiles and
executes their CPU kernels through `tilelang.compile`. One kernel adds 17 to an
int32 tensor; the other multiplies by three. No compiler or runtime mock is used.
A separate eager-mutation test checks the literal's exact contents against the
plain Python function, including whitespace and a raw backslash sequence.

## Fix

Parse indented function source inside a temporary AST block, remove only that
container node, and adjust line numbers to the original source file. This
preserves string bytes and the original column offsets. Top-level functions
retain their direct parse path. All three source files are independent of the
CPU optimization change prepared in a separate branch.

## Validation

- Exact upstream frontend with the new tests: **4 failed, 13 passed**. The two
  native kernel failures expose truncated string syntax; the additional tests
  expose silent string-content corruption and lost column offsets.
- Patched full native CPU suite plus the existing eager AST/signature suite:
  **231 passed, 6 skipped**. The six skips require LLVM support, which the
  matching release artifact does not include.
- The existing signature suite covers keyword/variadic arguments, macro
  closures and rebinding, captured annotations, nested control flow and launch
  context behavior. The full CPU suite exercises the repaired frontend through
  actual compilation and execution across the CPU kernels.
- Official `format.sh --files`, all applicable pre-commit hooks, and diff checks
  pass.
- Exact-source CI checks out the source SHA and repeats the upstream failure
  proof, full CPU/signature tests and official formatter:
  https://github.com/Afloat16/tilelang/actions/runs/46346711872

The test environment uses Python 3.12.14, PyTorch 2.6.0+cpu, GCC 14.2.0, and
source-identical native libraries from the official v0.1.16 wheel. The release
tag differs from the parent only in `.github/workflows/dist.yml`; all native,
Python, CMake and submodule sources are identical. CI checks that difference and
the wheel SHA-256 before loading the libraries. All binary hashes and source
equivalence details are in `native-provenance.json`.

GPU execution is not claimed. An additional attempt to collect the broader
GPU-decorated span suite aborted while TVM's GPU feature detector queried the
release wheel's CUDA stub on this machine without a driver. That exploratory
log is retained as `gpu-span-collection-environment.log`; no GPU checks were
removed or marked successful. The CPU-compatible source-location regression
checks the actual AST line and column offsets directly.

## Reproduction

From the patched source checkout with native libraries installed:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TILELANG_DISABLE_CACHE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python -m pytest testing/python/cpu/ testing/python/language/test_tilelang_language_eager_ast_signature.py -q -rs
bash format.sh --files tilelang/language/eager/utils.py testing/python/language/test_tilelang_language_eager_ast_signature.py testing/python/cpu/test_tilelang_cpu_multiline_source.py
```

The validation workflow temporarily restores the exact parent `utils.py` to
demonstrate the failure and restores the fixed file before the passing suite.

## Novelty

The audit covered the author's complete nine-PR history including closed PRs,
all 29 pre-existing fork branches and 2,234 upstream commits, plus upstream
searches for multiline strings, dedenting, triple quotes and `get_ast`.
The relevant source history contains the frontend's original implementation
and relocation; no equivalent submitted change was found. The separate Windows
dedent change in #2093 concerns a different source-compilation path.

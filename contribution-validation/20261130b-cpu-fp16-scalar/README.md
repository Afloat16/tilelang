# CPU FP16 scalar arguments at the Cython boundary

Source: https://github.com/Afloat16/tilelang/commit/a644c9cee2550810280ec32bdb032f4af15c9bfa
Independent parent: 20f39b93c48fd98b930fac68adfe2b2ccbebebe9
Exact-source CI: https://github.com/Afloat16/tilelang/actions/runs/46358239834
Validation branch: validation/20261130b-cpu-fp16-scalar (1359ff9fc467788dd07390f82e7621dbea253ac4)

## Production failure

A public CPU T.prim_func takes FP16 A/B tensors and a T.float16 alpha parameter, computes B[i] = A[i] * alpha, and is compiled by tilelang.compile(target='c', target_host='c', execution_backend='cython'). At the exact parent, alpha values 1.5, -2.25 and 0.5 all produce signed zero outputs instead of the expected scaled values. This is recorded in tile-half-before.json, including generated native/device and host C++.

The Cython adapter already marshals a float16 scalar as ctypes.c_float. TLCPUSourceWrapper instead declares the external call parameter as the CPU half_float::half class. On the verified Linux x86-64 ABI that class and a C float use different argument-register classes, so the callee does not receive the scalar value. The trailing-parameter reproducer safely observes the corrupted numerical result.

## Scope and approach

Only FP16 scalar Var parameters in the CPU wrapper receive a float external C declaration. The wrapper explicitly constructs half(alpha) at the native kernel call. Tensor pointers keep their half element type; other scalar declarations and other backend wrappers are unchanged. This preserves the existing Cython float transport and performs half conversion at the correct CPU boundary.

Changing common Cython transport to raw half bits would require assuming compatible C++ half-class calling conventions across backends/platforms. The local CPU wrapper conversion instead uses an ordinary C float ABI and the existing CPU half constructor.

## Validation

Two regressions extend the existing CPU FP16 test file:
1. Trailing scalar transport, including signed values, halfway rounding, the smallest FP16 subnormal, negative zero, maximum finite FP16 and infinity/NaN. The numerical result is compared to Torch; negative-zero sign is preserved.
2. A mixed public signature with FP16 scalars before/after tensor pointers, an integer and an FP32 scalar, tested at dynamic lengths 17 and 53 with caller-provided outputs.

Original targeted file excluding the unsafe mixed-signature case: 1 failed, 4 passed, 1 deselected. The original mixed signature can misclassify pointer arguments; baseline validation uses the trailing-scalar numerical reproducer. Changed complete file: 6 passed.

Complete native CPU directory: 216 passed, 6 LLVM-only skips. Existing CPU FP16 tensor/constant cases stay covered. Official format.sh and all applicable pre-commit hooks pass.

Two fresh processes exercise disk caching with the changed source. The cold process compiles the actual CPU kernel (adapter_cache_loads=0); the second enters CythonKernelAdapter.from_database once (adapter_cache_loads=1). Both return exact expected values for all three scalar values. This instrumentation records an actual adapter load, not a mocked result. JSON includes generated C++ and exact wrapper-file hashes; both hashes match the committed source. Libraries compiled before the patch are not rewritten by this change.

Exact-source CI independently proves the original numerical failure, runs the complete CPU suite, checks cold/disk-cached native execution, runs format.sh and checks the source commit. All gates passed. CI job 141647251009 is preserved in tile-half-ci.log.

Local environment: Linux x86-64, GCC 14.2, Python 3.12.14, Torch 2.6.0+cpu, NumPy 2.5.5, apache-tvm-ffi 0.1.12, Cython 3.3.2. CPU-only correctness change; no GPU, Windows, LLVM execution or performance claim.

## Native library provenance

This source changes Python wrapper generation and Python tests, with no native compiler changes. Official v0.1.16 (640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1) and the parent differ only in .github/workflows/dist.yml; compiler/Python/CMake/submodule sources otherwise match. Native libraries come from the official wheel with SHA-256 26c190bbe2a65fd5702644e9ee18864ae1cef155f3333209f893b43e032895a5. TVM is pinned to de131ae4dc0186e9046ff3619289212ee1556937. The provenance JSON records all 13 library hashes, and CI independently checks the tree difference and wheel checksum before loading the current Python checkout and compiling actual native CPU kernels.

## Novelty

All 9 Afloat16 PRs in every state and all 38 pre-submission fork branches were checked. Three complete wrapper-file variants contain only two CPU sections; their sole CPU difference is the bool type spelling. Neither converts FP16 scalar values across the C boundary. The full 2234-commit upstream history was searched, and related PR patches were read.

#3351 adds narrow unsigned ctypes mappings. #3442 adds BF16 bit transport and packed-API checks across CUDA backends; #3443 removes an unsupported BF16 test. None changes the FP16 c_float transport or the CPU half-class wrapper. #3757/#3638 address dynamic symbol/stride identity and retain the original CPU FP16 type declaration.

Latest upstream main was 1413cb19791c79313a14b7cd0c016f1a28fc488e; its sole delta from the parent is #3326 in four Ascend files, with no overlap or contribution-rule changes. Current Afloat16 open PRs: 8; reserve 4 new source items including this one, totaling 12 within the user's ceiling of 20. No lower repository quota was found.

## Reproduce

Install the pinned dependencies/native libraries in the workflow. Run:
python -m pytest testing/python/cpu/test_tilelang_cpu_fp16_const.py -q
python -m pytest testing/python/cpu -q

For source-checkout reuse, TVM_IMPORT_PYTHON_PATH can point at the exact pinned TVM Python directory; TL_CUTLASS_PATH can point at the matching headers. Local format's first invocation found temporary submodule symlinks from this setup; the links were removed without changing their targets, and the final official formatter check passed on the clean staged source. This was a workspace setup condition, not a source-test failure.

For native before/after values, run verify_tile_fp16_scalar.py --root <checkout> --output <json>. For disk-cache reproduction run it twice in separate processes with TILELANG_DISABLE_CACHE=0 and the same initially empty TILELANG_CACHE_DIR. Exact commands and dependency setup are in tile-half-workflow.yml.

# CPU typed unary math validation

Source: 212b9270d8c22ad5e97a2d167e203f566accd707
Parent: 20f39b93c48fd98b930fac68adfe2b2ccbebebe9
Source branch: fix/cpu-vector-math-intrinsics-20261130b
CI: https://github.com/Afloat16/tilelang/actions/runs/46362669100
Validation branch/head: validation/20261130b-cpu-unary-math / 17ba4a074f2c829029a142caf9d0bba8408b287f

## Failure and change

Standard CPU intrinsic lowering leaves vector FP16/FP32/FP64 and scalar FP16 unary math calls unresolved. Ordinary public CPU kernels fail before native compilation with Unresolved call tirx.exp. FP32/FP64 scalar controls already work.

The patch handles the remaining typed unary calls in CPU C code generation, using typed lane-wise C++ helpers for vectors and half_float overloads for scalar FP16. Scalar FP32/FP64 follow their existing lowering. Each C++ helper resolves the scalar overload using std plus argument-dependent lookup, retaining half/float/double precision.

One root cause is fixed for twenty-five operations in one source proposal: exp, exp2, erf, log, log2, log10, log1p, tanh, tan, trunc, atan, atanh, cos, acos, cosh, acosh, sin, asin, sinh, asinh, sqrt, floor, ceil, round and nearbyint. Operators not marked vectorizable by TVM continue to use scalar loops; no vectorization policy is modified.

## Native validation design

The workflow checks out the exact source and independent parent, runs project formatting, checks out the original and builds all pinned CPU/TVM native sources with GCC 13, Release, CMake/Ninja and LLVM/GPU backends disabled. It runs the new six-case matrix against the original, restores the exact source and incrementally rebuilds before running the complete CPU suite. The full native CI run completed successfully: job 141661134979.

Each test executes a real tilelang.compile C/Cython kernel containing twenty-five separate loops. The six cases cross FP16/FP32/FP64 with vectorizable N=256 and odd-length N=259. An independent NumPy/math reference covers domain-appropriate values, NaNs, infinities, signed zero and rounding ties. Separate loops retain the original auto-vectorization behavior rather than forcing the entire kernel to scalarize.

The original has four unresolved-call failures and two passing scalar FP32/FP64 controls. Exact-source local modular validation passes all six new cases and the full CPU suite, 220 passed / 6 LLVM-dependent skips / 2 pre-existing warnings. The complete exact-source CMake CI independently confirms four baseline failures/two controls and 220 passed / 6 LLVM-dependent skips / 2 pre-existing warnings after rebuilding the candidate; the decoded job log is included.

## Supplemental modular build provenance

Local disk constraints prevent another complete TVM build. The supplemental check compiles the exact changed codegen translation unit and an original runtime entry whose exported registration name is changed only to avoid replacing the installed backend globally. It links the official base library using symbolic binding for the candidate class and registers that entry in an isolated Python process. Real public tilelang.compile and native C++ execution then run unchanged. Commands and bootstrap scripts are included. This is supplemental evidence, not a substitute for the complete exact-source CMake CI gate.

The official v0.1.16 wheel source matches base 20f39b93 except release workflow YAML; no Python, C++, CMake or submodule source difference exists. Wheel SHA-256: 26c190bbe2a65fd5702644e9ee18864ae1cef155f3333209f893b43e032895a5. TVM pin: de131ae4dc0186e9046ff3619289212ee1556937.

## Rejected prototype

An initial global c.FLowerIntrinsic dispatch to namespaced pure extern helpers was rejected: automatic extern-C forward declarations are invalid for the C++ namespace helpers, and mixing non-vectorizable operators in one loop prevents the intended vector coverage. That failed prototype and its logs are retained separately. The final source has no new intrinsic-rule translation unit, no CMake change and no vectorizer change. Only the late CPU expression emitter, typed helper header and regression file are changed.

## Novelty and capacity

All nine author PRs, including the closed one, and forty-three earlier fork branches were reviewed. Those branches contain three CPU codegen variants and five common-header variants; none implements this CPU math lowering. The earlier #2286 changes only HIP dispatch and uses that backend's packed-lane PrintCallExtern path. This CPU patch uses a different CPU C emission path and typed C++ helper implementation; it does not copy the HIP patch. Actual prior patches #2286, #2734, #3172 and clamp #3205 are preserved with the review.

Eight currently open PRs plus six reserved new TileLang proposals including this one = fourteen, below twenty; no lower concurrent-open limit was found. No PR creation or merge is claimed, and no GPU or performance claim is made.

# CPU vector min/max validation

Source: b4f3df0c626f12ff8b0159015bdf9fa27771e20b
Parent: 20f39b93c48fd98b930fac68adfe2b2ccbebebe9
Source branch: fix/cpu-vector-minmax-20261130b
CI: https://github.com/Afloat16/tilelang/actions/runs/46360482939
Validation branch/head: validation/20261130b-cpu-vector-minmax / c8a4b10c73f2f8c5a110a91478b281a2bffb4735

## Failure and change

CPU vectorized T.min/T.max expressions currently emit a scalar conditional using comparisons between vec_type operands. Real native g++ compilation fails because that comparison is not defined. ReLU and min/max clipping inherit the same failure.

The patch selects min/max separately in each C++ vector lane. Scalar expressions keep their original conditional. Lane comparisons deliberately retain the existing operand-selection behavior for NaNs, ties and signed zero; this is not a new NaN-propagating clamp operation.

## Native validation

The workflow checks out the exact source, checks its independent parent and runs format.sh. It then checks out the exact original and builds libtilelang plus all pinned TVM dependencies with CMake/Ninja, GCC 13, Release, CPU-only, and LLVM disabled. No prebuilt candidate library is used.

Original with new regression cases: 5 failed / 7 passed. The five failures are real native compiler errors for vectorized N=256 across FP16, FP32, FP64, int32 and int64. All N=259 scalar controls and the two original arithmetic tests pass.

After checking out the exact source again and rebuilding changed native objects: the complete existing CPU suite passes, 224 passed / 6 skipped / 2 pre-existing warnings. The six skips require LLVM, intentionally disabled in this CPU C/Cython job. New tests execute min, max, ReLU and clipping and compare against an independent scalar-conditional reference, including NaNs, infinities, signed zeros and repeated values.

The workflow artifact includes baseline/candidate shared-library SHA-256 hashes, exact source hashes, CMake configuration, pinned submodule SHAs, JUnit XML, native before/after logs and source patch. The complete decoded Actions job log is also stored here.

## Local supplemental checks

The same baseline failures were reproduced with the official wheel whose source differs from the chosen base only in release-workflow YAML. The changed C++ codegen translation unit compiles locally, and all changed-file format hooks pass. These checks are supplemental; the complete exact-source CI build is the acceptance gate. A later local modular-plugin attempt could not start because the separate worktree had no native-library links; it is not counted as validation.

## Novelty and capacity

Nine author pull requests in all states (eight open), 41 pre-proposal fork branches, two CPU codegen variants, four C++ common-header variants and 2,234 reachable upstream commits were examined. Related clamp #3205 (later reverted), CPU FFI #3634, vector arithmetic #2768/#2765, initial vec_type #1901 and tests #2878 have different changes. The current upstream has only the additional Ascend-only #3326 relative to this base. No prior lane-wise CPU min/max lowering was found.

Eight currently open PRs plus five reserved new TileLang source proposals including this one = thirteen, below the user's cap of twenty; no lower concurrent-open limit was found. The source is committed, but no PR was created because the authorized integration returns 403. This record does not claim a merge, GPU validation or performance gain.

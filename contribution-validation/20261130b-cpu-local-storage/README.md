# CPU local allocation validation

Source: `673e2d21e259489a60651f778a7fb2e8dfc63d4a`  
Parent: `20f39b93c48fd98b930fac68adfe2b2ccbebebe9`  
Complete source tree: `1b95df298e9a2a2ecb93990cc157897e4f0a52fa`

The CPU backend emitted every constant local buffer as an automatic C++ array. The valid public C/Cython normalization in the regression allocates 3,145,728 float32 elements (12 MiB), reduces them and writes normalized output. The baseline compiles successfully but its native execution terminates with SIGSEGV on an 8 MiB stack. The candidate executes twice and matches the reference exactly.

The change accounts for emitted local-array payload up to 64 KiB per generated function. Larger allocations use an aligned aggregate owned by a scoped `std::unique_ptr`. Small arrays retain their existing emission. Array sizes are checked before multiplication, and the payload counter resets between functions. Default initialization remains unchanged; the aggregate's requested alignment cannot weaken the element type's natural alignment.

## Acceptance gate

[Native CI run](https://github.com/Afloat16/tilelang/actions/runs/46371534764) uses validation commit `2b6cbbb210e0b5bb181b11702143b80973de750b`. The workflow checks out the independent source SHA, asserts its parent and complete tree, runs project formatting, builds the exact baseline and candidate native libraries, and runs the full CPU suite. Observed result: **success**. The exact native baseline has **8 failures / 2 passing controls** (19.47 seconds); the candidate full CPU suite has **224 passes / 6 LLVM-disabled skips / 2 existing warnings** (62.08 seconds). Project formatting, source/tree checks and both native builds pass. The complete job log and metadata are included.

The validation branch reuses a compiler cache by appending a fast-forward commit to an earlier validation branch. It contains only the new local-storage workflow. The previous math source `212b9270d8c22ad5e97a2d167e203f566accd707`, validation commit `17ba4a074f2c829029a142caf9d0bba8408b287f`, [successful math run](https://github.com/Afloat16/tilelang/actions/runs/46362669100) and evidence `7c9b0f0977037be5a61f261c66d330f21f9c3a34` are unchanged. The two source proposals have the same upstream parent and are independent.

## Targeted coverage and supplemental local evidence

- A small normalization retains stack arrays and matches the result.
- The 12 MiB normalization completes in an isolated native process.
- Three simultaneously live 32 KiB arrays exercise the aggregate budget.
- Native large-array copies retain FP16, FP64, int32, int64 and bool values.
- Two functions in one IR module exercise per-function budget reset.
- A compiled C++17 helper verifies natural/requested alignment and cleanup on normal return, a body exception and a partially constructed array.

The local baseline has 8 failures and 2 passing controls: the large normalization exits -11, and the remaining failures identify the missing new storage path or helper. The exact candidate has 10 passes. Local validation compiles the exact changed CPU codegen translation unit into a small supplemental module over source-matching official base native libraries; the final acceptance gate rebuilds the complete native libraries. Compiler commands, registration bootstrap, code/library hashes and release-to-base provenance are included.

The initial invalid probe is retained with its exclusion explained in `tile-heap-provenance.json`. It is not used as baseline evidence. The valid reproduction and final regressions use supported serial local indexing.

## Novelty and limits

The audit covers all 47 prior fork branches, all 9 author PRs in every state, complete targeted upstream PR searches, rename-following CPU codegen history and actual related prior patches. Four fork CPU-codegen variants have one identical local allocation implementation and no heap fallback. The details and distinctions from AMX scratch storage, CPU FFI migration, scan lowering and allocation-planning work are recorded in the novelty files.

The 64 KiB limit applies to tracked array payload, not the complete compiled stack frame. Other frame data and callees still consume stack. Large arrays allocate on each invocation, so there is no general performance claim. The tested path is CPU C/Cython with C++17; this work does not claim GPU/LLVM execution, new dtype support or an allocation-failure recovery contract.

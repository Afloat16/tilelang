from __future__ import annotations

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang import language as T
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx


GEMM_INST_SCALAR = "cpu.scalar"


class GemmScalar(GemmBase):
    """CPU scalar fallback: triple nested loop gemm."""

    def infer_layout(self, target: Target, thread_nums: int):
        return {}

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        M, N, K = self.M, self.N, self.K
        A_buf = self.ARegion.buffer
        B_buf = self.BRegion.buffer
        C_buf = self.CRegion.buffer
        trans_A = self.trans_A
        trans_B = self.trans_B
        clear_accum = self.clear_accum
        accum_dtype = self.accum_dtype
        # Stream across rows of large FP32 B tiles instead of repeatedly walking
        # their columns. Restrict this to separate local allocations: global
        # parameters may overlap when their noalias contract is disabled.
        interchange = (
            not trans_B
            and A_buf.dtype == B_buf.dtype == accum_dtype == "float32"
            and N >= 128
            and K >= 128
            and A_buf.scope() == B_buf.scope() == C_buf.scope() == "local"
            and not C_buf.data.same_as(A_buf.data)
            and not C_buf.data.same_as(B_buf.data)
        )

        # Region offsets for strided gemm (e.g. T.gemm(A[0:64, :], B, C))
        a0 = self.ARegion.region[0].min
        a1 = self.ARegion.region[1].min
        b0 = self.BRegion.region[0].min
        b1 = self.BRegion.region[1].min
        c0 = self.CRegion.region[0].min
        c1 = self.CRegion.region[1].min

        @T.prim_func
        def _gemm_scalar() -> None:
            if clear_accum:
                T.clear(C_buf[c0 : c0 + M, c1 : c1 + N])
            for i, outer, inner in T.grid(M, K if interchange else N, N if interchange else K):
                j = inner if interchange else outer
                k = outer if interchange else inner
                C_buf[c0 + i, c1 + j] += T.cast(
                    A_buf[a0 + (k if trans_A else i), a1 + (i if trans_A else k)],
                    accum_dtype,
                ) * T.cast(
                    B_buf[b0 + (j if trans_B else k), b1 + (k if trans_B else j)],
                    accum_dtype,
                )

        return _gemm_scalar

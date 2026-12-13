"""Host-side feasibility checks for the loop scheduler's sequential fallback."""

import pytest
import z3

from tilelang.ascend.transform.z3_scheduler import z3_schedule_loop_python


def _schedule(**kwargs):
    options = dict(
        num_stages=2,
        latencies=[10, 10],
        iis=[10, 10],
        resource_flags=[2, 4],
        data_deps=[(0, 1, 0, 10)],
        resource_deps=[],
        owner_exclusion_deps=[],
        pipe_order_deps=[],
        buffer_sizes=[],
        memory_groups=[],
    )
    options.update(kwargs)
    return z3_schedule_loop_python(**options)


@pytest.mark.parametrize(
    "constraints",
    [
        dict(buffer_sizes=[512 * 1024], memory_groups=[[192 * 1024, 0]]),
        dict(data_deps=[(0, 1, 0, 10), (1, 0, 0, 10)]),
        dict(data_deps=[(0, 0, -1, 90)], buffer_sizes=[128], memory_groups=[[256, 0]]),
        dict(owner_exclusion_deps=[(0, 1, 15, 15)]),
    ],
    ids=["memory-capacity", "dependency-cycle", "buffer-distance", "owner-exclusion"],
)
def test_infeasible_loop_does_not_return_an_invalid_fallback(constraints):
    with pytest.raises(RuntimeError, match="sequential fallback.*unsat"):
        _schedule(**constraints)


@pytest.mark.parametrize("capacity, versions, period", [(128, 1, 20), (256, 2, 10)])
def test_feasible_loop_keeps_buffer_capacity_and_dependencies(capacity, versions, period):
    start_times, buffer_versions, ii = _schedule(
        data_deps=[(0, 1, 0, 10), (1, 0, -1, 10)],
        buffer_sizes=[128],
        memory_groups=[[capacity, 0]],
    )
    assert start_times[1] - start_times[0] == 10
    assert buffer_versions == [versions]
    assert ii == period


@pytest.mark.parametrize(
    "pipe_order, recalculate_versions",
    [([], True), ([], False), ([(1, 0)], True)],
    ids=["valid-recalculated-versions", "valid-model-versions", "invalid-pipe-order"],
)
def test_unknown_search_checks_the_sequential_fallback(monkeypatch, pipe_order, recalculate_versions):
    check = z3.Solver.check
    calls = 0

    def limited_search(solver, *assumptions):
        nonlocal calls
        calls += 1
        # Simulate exhausted search budgets at II=15, 18 and 20. The final
        # concrete fallback must still be checked by the real solver.
        if calls <= 3:
            return z3.unknown
        return check(solver, *assumptions)

    monkeypatch.setattr(z3.Solver, "check", limited_search)
    constraints = dict(
        data_deps=[(0, 1, 0, 10), (1, 0, -1, 10)],
        buffer_sizes=[128],
        memory_groups=[[128, 0]],
        pipe_order_deps=pipe_order,
        recalculate_buffer_versions=recalculate_versions,
    )
    if pipe_order:
        with pytest.raises(RuntimeError, match="sequential fallback.*unsat"):
            _schedule(**constraints)
    else:
        assert _schedule(**constraints) == ([0, 10], [1], 20)
    assert calls == 4


def test_unknown_fallback_raises_without_retrying(monkeypatch):
    calls = 0

    def unknown(solver, *assumptions):
        nonlocal calls
        calls += 1
        return z3.unknown

    monkeypatch.setattr(z3.Solver, "check", unknown)
    with pytest.raises(RuntimeError, match="sequential fallback.*unknown"):
        _schedule()
    assert calls == 4


def test_infeasible_manual_schedule_keeps_its_error():
    with pytest.raises(RuntimeError, match="Manual schedule constraints are infeasible"):
        _schedule(data_deps=[(0, 1, 0, 10), (1, 0, 0, 10)], manual_schedule=True)

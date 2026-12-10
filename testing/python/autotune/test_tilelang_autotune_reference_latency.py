import threading
from unittest.mock import Mock

import torch

from tilelang.autotuner import AutoTuner


def test_reference_latency_follows_winning_worker(monkeypatch):
    tuner = AutoTuner(lambda variant: None, configs=[{"variant": 0}, {"variant": 1}])
    monkeypatch.setattr(tuner, "generate_cache_key", lambda *_: None)
    monkeypatch.setattr(tuner, "_validate_input_supply_requirements", lambda *_: None)
    monkeypatch.setattr(tuner, "_resolve_benchmark_devices", lambda **_: (True, [0, 1]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kernels = [Mock(), Mock()]
    for kernel in kernels:
        kernel.update_tuner_result.return_value = kernel
    tuner.jit_compile = lambda variant, **_: kernels[variant]

    # Hold the slower worker until the faster result has been consumed.
    first_reported = threading.Event()

    def benchmark(jit_kernel, **_):
        if jit_kernel is kernels[0]:
            return 1.0, 4.0
        assert first_reported.wait(timeout=5)
        return 2.0, 9.0

    monkeypatch.setattr(tuner, "_benchmark_target", benchmark)
    trials = []

    def report(record):
        trials.append((record["index"], record["status"]))
        first_reported.set()

    result = tuner.run(timeout=0, benchmark_multi_gpu=True, on_trial=report)
    assert trials == [(0, "ok"), (1, "ok")]
    assert result.kernel is kernels[0]
    assert result.latency == 1.0
    assert result.ref_latency == 4.0
    kernels[0].update_tuner_result.assert_called_once_with(latency=1.0, config={"variant": 0}, ref_latency=4.0)

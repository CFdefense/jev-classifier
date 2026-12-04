import time

import pytest

from src.evaluation.performance import (
    latency_summary,
    machine_info,
    package_version,
    time_batch,
    time_single,
)


def test_time_single_times_every_text_after_warmup():
    calls = []

    def predict_one(text):
        calls.append(text)
        time.sleep(0.001)

    latencies = time_single(predict_one, ["a", "b", "c"], warmup=2)
    assert len(latencies) == 3  # every text timed
    assert calls == ["a", "b", "a", "b", "c"]  # warmup ran first, untimed
    assert (latencies >= 0.001).all()


def test_time_batch_reports_throughput():
    batches = []

    def predict_batch(texts):
        batches.append(list(texts))

    result = time_batch(predict_batch, list("abcde"), batch_size=2, warmup=1)
    assert batches == [["a", "b"], ["a", "b"], ["c", "d"], ["e"]]
    assert result.docs == 5
    assert result.docs_per_s == pytest.approx(5 / result.seconds)


def test_latency_summary_in_milliseconds():
    summary = latency_summary([0.001] * 19 + [0.1])  # one slow outlier
    assert summary.n == 20
    assert summary.p50_ms == pytest.approx(1.0)
    assert summary.mean_ms == pytest.approx((19 * 1 + 100) / 20)
    assert summary.p95_ms > summary.p50_ms


def test_latency_summary_rejects_empty():
    with pytest.raises(ValueError):
        latency_summary([])


def test_machine_info_reads_versions_without_importing():
    info = machine_info()
    assert info["python"] and info["platform"]
    assert package_version("pytest") is not None
    assert package_version("not-a-real-package-xyz") is None

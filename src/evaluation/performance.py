"""Latency, P95 latency and throughput of local models, measured the same way.

``time_single`` times one document per call (how a live request arrives), which
gives per-request latency comparable to Jev's recorded API latencies.
``time_batch`` times documents in batches, which gives throughput. Both take a
plain predict function, so they work for any model.
"""

import platform
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

import numpy as np

DEFAULT_WARMUP = 10  # untimed calls first, so one-off setup cost is not counted


@dataclass(frozen=True)
class LatencySummary:
    """Per-document latency in milliseconds."""

    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


@dataclass(frozen=True)
class ThroughputResult:
    """Documents scored per second when the model receives batches."""

    docs: int
    batch_size: int
    seconds: float
    docs_per_s: float


def time_single(predict_one, texts, warmup=DEFAULT_WARMUP):
    """Seconds per call of ``predict_one(text)``, one document at a time.

    The first ``warmup`` texts are run untimed first (caches, lazy init, GPU
    kernels), then every text is timed. Returns a NumPy array of seconds.
    """
    for text in texts[:warmup]:
        predict_one(text)
    latencies = []
    for text in texts:
        t0 = time.perf_counter()
        predict_one(text)
        latencies.append(time.perf_counter() - t0)
    return np.array(latencies)


def time_batch(predict_batch, texts, batch_size, warmup=1) -> ThroughputResult:
    """Throughput of ``predict_batch(list_of_texts)`` over ``texts`` in batches.

    Runs ``warmup`` untimed batches first.
    """
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for batch in batches[:warmup]:
        predict_batch(batch)
    t0 = time.perf_counter()
    for batch in batches:
        predict_batch(batch)
    seconds = time.perf_counter() - t0
    return ThroughputResult(
        docs=len(texts),
        batch_size=batch_size,
        seconds=seconds,
        docs_per_s=len(texts) / seconds,
    )


def latency_summary(latencies) -> LatencySummary:
    """Mean, P50, P95 and P99 of an array of seconds, in milliseconds."""
    ms = np.asarray(latencies, dtype=float) * 1000
    if ms.size == 0:
        raise ValueError("no latencies to summarize")
    return LatencySummary(
        n=int(ms.size),
        mean_ms=float(ms.mean()),
        p50_ms=float(np.percentile(ms, 50)),
        p95_ms=float(np.percentile(ms, 95)),
        p99_ms=float(np.percentile(ms, 99)),
    )


def package_version(name):
    """Installed version of a package, or None, without importing it."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def machine_info():
    """The hardware and software the timings ran on (latency depends on both)."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": package_version("torch"),
        "transformers": package_version("transformers"),
        "scikit-learn": package_version("scikit-learn"),
    }

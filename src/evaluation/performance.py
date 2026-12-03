"""Latency, P95 latency and throughput of local models, measured the same way.

``time_single`` times one document per call (how a live request arrives), which
gives per-request latency comparable to Jev's recorded API latencies.
``time_batch`` times documents in batches, which gives throughput. Both take a
plain predict function, so they work for any model.
"""

import platform
import time

import numpy as np

DEFAULT_WARMUP = 10  # untimed calls first, so one-off setup cost is not counted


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


def time_batch(predict_batch, texts, batch_size, warmup=1):
    """Throughput of ``predict_batch(list_of_texts)`` over ``texts`` in batches.

    Runs ``warmup`` untimed batches first. Returns docs, total seconds and
    docs per second.
    """
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for batch in batches[:warmup]:
        predict_batch(batch)
    t0 = time.perf_counter()
    for batch in batches:
        predict_batch(batch)
    seconds = time.perf_counter() - t0
    return {
        "docs": len(texts),
        "batch_size": batch_size,
        "seconds": seconds,
        "docs_per_s": len(texts) / seconds,
    }


def latency_summary(latencies):
    """Mean, P50, P95 and P99 of an array of seconds, in milliseconds."""
    ms = np.asarray(latencies, dtype=float) * 1000
    if ms.size == 0:
        raise ValueError("no latencies to summarize")
    return {
        "n": int(ms.size),
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
    }


def machine_info():
    """The hardware and software the timings ran on (latency depends on both)."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["mps_available"] = torch.backends.mps.is_available()
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        pass
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    return info


def distilbert_predict_fns(labels, device=None):
    """Predict functions for timing DistilBERT, without fine-tuning it.

    Loads the pretrained encoder plus a freshly initialised classification head
    with ``len(labels)`` outputs. Inference speed depends on the architecture,
    ``max_length`` and device, not on the learned weights, so this times the
    same computation as the fine-tuned model. Its predictions are meaningless.

    Returns ``(predict_one, predict_batch, device_name)``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification

    from src.models.distilbert import DistilBertClassifier

    bert = DistilBertClassifier(device=device)  # same tokenizer and max_length
    torch.manual_seed(bert.params["seed"])
    bert.classes = list(labels)
    bert.model = AutoModelForSequenceClassification.from_pretrained(
        bert.params["model_name"], num_labels=len(labels)
    ).to(bert.device)
    bert.model.eval()

    @torch.no_grad()
    def predict_batch(texts):
        logits = bert.model(**bert.encode(list(texts))).logits
        # .cpu() waits for the GPU (MPS/CUDA run asynchronously), so the
        # timing includes the actual computation, not just its launch
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict_one(text):
        return predict_batch([text])

    return predict_one, predict_batch, str(bert.device)

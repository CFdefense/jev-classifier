"""Low-data experiment: train on k examples per class, score on the full test split.

One predictions CSV per (model, dataset, k, seed) is written to ``LOW_DATA_DIR``
as ``<model>_<dataset>_k<k>_s<seed>.csv``, then a ``.meta.json`` beside it. The
meta file is written last and atomically, so it marks the run as complete. A run
is skipped when its meta file exists, so the grid resumes after an interruption;
a cell with a CSV but no meta is retrained and its CSV overwritten.
"""

import gc
import json
import re
import time

import pandas as pd
import torch

from src.data.few_shot import sample_few_shot, sample_hash
from src.evaluation.classification import evaluate
from src.models.classical import KINDS, ClassicalClassifier
from src.models.distilbert import DistilBertClassifier
from src.models.setfit import SetFitClassifier
from src.utils.results import PREDICTIONS_DIR, load_predictions

LOW_DATA_DIR = PREDICTIONS_DIR / "lowdata"
MODELS = (*KINDS, "distilbert", "setfit")
FILE_PATTERN = re.compile(
    rf"^(?P<model>{'|'.join(MODELS)})_(?P<dataset>.+)_k(?P<k>\d+)_s(?P<seed>\d+)$"
)


def cell_name(dataset, k, seed):
    """The dataset part of a low-data file name."""
    return f"{dataset}_k{k}_s{seed}"


def _make_model(model, out_dir):
    if model in KINDS:
        return ClassicalClassifier(model, out_dir=out_dir)
    if model == "distilbert":
        return DistilBertClassifier(out_dir=out_dir)
    if model == "setfit":
        return SetFitClassifier(out_dir=out_dir)
    raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")


def run_cell(model, dataset, splits, k, seed, out_dir=LOW_DATA_DIR, factory=None):
    """Train one model on a k-per-class sample and write its test predictions.

    Returns the predictions path, or None if the cell already completed (its
    meta file exists).
    """
    name = cell_name(dataset, k, seed)
    path = out_dir / f"{model}_{name}.csv"
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        return None
    classifier = (factory or _make_model)(model, out_dir)
    sample = sample_few_shot(splits["train"], k, seed)
    try:
        t0 = time.perf_counter()
        classifier.fit(sample)
        train_seconds = time.perf_counter() - t0
        classifier.run(name, splits["test"])
        device = str(getattr(classifier, "device", "cpu"))
    finally:
        # Trainer and optimizer form reference cycles; free them between cells
        del classifier
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    meta = {
        "n_train": len(sample),
        "train_seconds": train_seconds,
        "sample_hash": sample_hash(sample),
        "device": device,
    }
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(meta))
    tmp_path.replace(meta_path)
    return path


def run_grid(data, models, shots, seeds, out_dir=LOW_DATA_DIR):
    """Run every (seed, k, dataset, model) cell; seeds are the outer loop.

    Seed 0 therefore completes for the whole grid before seeds 1 and 2 start.
    """
    for seed in seeds:
        for k in shots:
            for dataset, splits in data.items():
                for model in models:
                    if run_cell(model, dataset, splits, k, seed, out_dir):
                        print(f"done: {model} {dataset} k={k} seed={seed}", flush=True)


def build_summary(out_dir=LOW_DATA_DIR):
    """One row per run found in ``out_dir``: sizes, accuracy, Macro-F1, train time.

    ``sample_hash`` and ``device`` are None for runs whose meta file lacks them.
    """
    rows = []
    for path in sorted(out_dir.glob("*.csv")):
        match = FILE_PATTERN.match(path.stem)
        if match is None:
            continue
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        scores = evaluate(load_predictions(path))
        rows.append(
            {
                "model": match["model"],
                "dataset": match["dataset"],
                "k": int(match["k"]),
                "seed": int(match["seed"]),
                "n_train": meta["n_train"],
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
                "train_seconds": meta["train_seconds"],
                # absent from runs made before these fields were recorded
                "sample_hash": meta.get("sample_hash"),
                "device": meta.get("device"),
            }
        )
    return pd.DataFrame(rows)


def crossover_table(summary, jev_f1):
    """Smallest k whose mean Macro-F1 exceeds Jev's, per dataset and model.

    ``jev_f1`` maps dataset name to Jev's Macro-F1. "never" means no tested k beats it.
    """
    mean = summary.groupby(["dataset", "model", "k"])["macro_f1"].mean().reset_index()
    table = {}
    for (dataset, model), group in mean.groupby(["dataset", "model"]):
        above = group[group["macro_f1"] > jev_f1[dataset]]
        table.setdefault(dataset, {})[model] = (
            int(above["k"].min()) if not above.empty else "never"
        )
    return pd.DataFrame(table).T.sort_index()

"""SetFit few-shot classifier.

``SetFitClassifier`` fine-tunes a sentence encoder with contrastive pairs, then
fits a logistic regression head on the embeddings. ``run`` writes one
predictions CSV in the same format as the other models (see
``src.utils.results``), so every model is scored the same way.
"""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset as HFDataset
from setfit import SetFitModel, Trainer, TrainingArguments
from transformers import TrainerCallback

from src.utils.results import PREDICTIONS_DIR, REPO_ROOT


def effective_iterations(n_train: int, num_iterations: int, max_pairs: int) -> int:
    """Contrastive iterations that keep a run within the pair budget.

    SetFit makes about ``2 * n_train * iterations`` sentence pairs. Small
    training sets get ``num_iterations``; large ones get fewer, but never below 1.
    """
    return min(num_iterations, max(1, max_pairs // (2 * n_train)))


def max_steps_for_budget(
    n_train: int, iterations: int, batch_size: int, epochs: int
) -> int:
    """Training steps that use exactly the contrastive pairs a run needs.

    SetFit builds ``2 * n_train * iterations`` pairs per epoch. It turns
    ``max_steps`` into ``max_pairs = max_steps * batch_size`` and stops
    generating pairs at that point; without it, it first builds all
    ``n_train * (n_train + 1) / 2`` pairs, which exhausts memory for large N.
    """
    pairs = 2 * n_train * iterations
    return -(-pairs // batch_size) * epochs


class _MpsEmptyCacheCallback(TrainerCallback):
    """Release cached MPS buffers after each step to prevent allocator fragmentation."""

    def on_step_end(self, args, state, control, **kwargs):
        torch.mps.empty_cache()


class SetFitClassifier:
    """Fine-tune and run SetFit; settings come from ``configs/models.yaml``.

    ``config_file`` and ``out_dir`` override the defaults per instance. The
    device is CUDA, then Apple MPS, then CPU, unless ``device`` is given.
    """

    DEFAULT_CONFIG_FILE = REPO_ROOT / "configs" / "models.yaml"
    DEFAULT_OUT_DIR = PREDICTIONS_DIR

    def __init__(self, config_file=None, out_dir=None, device=None):
        with open(config_file or self.DEFAULT_CONFIG_FILE) as f:
            config = yaml.safe_load(f)
        self.params = config["setfit"]
        self.max_chars = config["max_chars"]  # same truncation as other models
        self.out_dir = Path(out_dir or self.DEFAULT_OUT_DIR)
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.classes = None  # sorted label names, set by fit()
        self.model = None  # created in fit()

    def fit(self, train_df):
        """Fine-tune on a DataFrame with ``text`` and ``label`` columns."""
        p = self.params
        self.classes = sorted(train_df["label"].unique())
        ids = {c: i for i, c in enumerate(self.classes)}
        train = HFDataset.from_dict(
            {
                "text": [t[: self.max_chars] for t in train_df["text"]],
                "label": [ids[c] for c in train_df["label"]],
            }
        )
        self.model = SetFitModel.from_pretrained(p["model_name"]).to(self.device)
        if "max_length" in p:
            self.model.model_body.max_seq_length = p["max_length"]
        iterations = effective_iterations(
            len(train_df), p["num_iterations"], p["max_pairs"]
        )
        args = TrainingArguments(
            batch_size=p["batch_size"],
            num_epochs=p["epochs"],
            body_learning_rate=p["learning_rate"],
            num_iterations=iterations,
            # Bounds pair generation: without it SetFit builds all N(N+1)/2 pairs
            max_steps=max_steps_for_budget(
                len(train_df), iterations, p["batch_size"], p["epochs"]
            ),
            seed=p["seed"],
            max_length=p.get("max_length"),
            use_amp=self.device.type == "cuda",
            report_to="none",
            show_progress_bar=False,
            save_strategy="no",
        )
        # setfit makes output_dir even when nothing is saved, so keep it out of the cwd
        callbacks = [_MpsEmptyCacheCallback()] if self.device.type == "mps" else None
        with tempfile.TemporaryDirectory() as scratch:
            args.output_dir = scratch
            Trainer(
                model=self.model,
                args=args,
                train_dataset=train,
                callbacks=callbacks,
            ).train()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        return self

    def predict_proba(self, texts) -> np.ndarray:
        """Class probabilities for a list of texts; columns follow ``self.classes``."""
        probs = self.model.predict_proba(
            [t[: self.max_chars] for t in texts],
            batch_size=self.params["eval_batch_size"],
            as_numpy=True,
        )
        return np.asarray(probs)

    def run(self, name, test_df):
        """Predict a test set and write ``setfit_<name>.csv``; returns it.

        ``latency_s`` is the batch prediction time divided by the number of
        documents (the same for every row), not a per-request latency.
        """
        texts = test_df["text"].tolist()
        t0 = time.perf_counter()
        probs = self.predict_proba(texts)
        latency = (time.perf_counter() - t0) / len(texts)

        classes = self.classes
        preds = pd.DataFrame(
            {
                "idx": test_df.index,
                "true": test_df["label"].to_numpy(),
                "pred": [classes[i] for i in probs.argmax(axis=1)],
                "max_prob": probs.max(axis=1),
                "probs_json": [
                    json.dumps(
                        {
                            c: round(float(p), 6)
                            for c, p in zip(classes, row, strict=True)
                        }
                    )
                    for row in probs
                ],
                "latency_s": latency,
            }
        )

        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / f"setfit_{name}.csv"
        preds.to_csv(out_path, index=False)
        print(f"setfit on {name}: saved {len(preds)} rows -> {out_path}")
        return preds

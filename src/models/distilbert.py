"""Fine-tuned DistilBERT classifier.

``DistilBertClassifier`` fine-tunes a pretrained DistilBERT on a training split
and ``run`` writes one predictions CSV per dataset in the same format as the
other models (see ``src.utils.results``), so every model is scored the same way.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.utils.results import PREDICTIONS_DIR, REPO_ROOT


class DistilBertClassifier:
    """Fine-tune and run DistilBERT; hyperparameters come from ``configs/models.yaml``.

    ``config_file`` and ``out_dir`` override the defaults per instance. The
    device is CUDA, then Apple MPS, then CPU, unless ``device`` is given.
    """

    DEFAULT_CONFIG_FILE = REPO_ROOT / "configs" / "models.yaml"
    DEFAULT_OUT_DIR = PREDICTIONS_DIR
    LOG_EVERY_STEPS = 50

    def __init__(self, config_file=None, out_dir=None, device=None):
        with open(config_file or self.DEFAULT_CONFIG_FILE) as f:
            config = yaml.safe_load(f)
        self.params = config["distilbert"]
        self.max_chars = config["max_chars"]  # same truncation as other models
        self.out_dir = Path(out_dir or self.DEFAULT_OUT_DIR)
        # Prefer the fastest available accelerator: CUDA, then Apple MPS, then CPU
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.params["model_name"])
        self.classes = None  # sorted label names, set by fit()
        self.model = None  # created in fit() because it needs the number of classes

    @classmethod
    def untrained(cls, labels, config_file=None, device=None):
        """Pretrained encoder plus a fresh classification head, without fine-tuning.

        For timing inference (notebook 07): speed depends on the architecture,
        ``max_length`` and device, not on the learned weights, so this runs the
        same computation as a fine-tuned model. Its predictions are meaningless.
        """
        clf = cls(config_file=config_file, device=device)
        clf._build_model(sorted(labels))
        return clf

    def _build_model(self, classes):
        """Create the pretrained encoder and a new head for ``classes``."""
        torch.manual_seed(self.params["seed"])  # seeds the new head's weights
        self.classes = list(classes)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.params["model_name"], num_labels=len(self.classes)
        ).to(self.device)

    def encode(self, texts):
        """Tokenize a list of texts into a batch of tensors on the device."""
        batch = self.tokenizer(
            [t[: self.max_chars] for t in texts],  # cheap char cut first
            truncation=True,  # then cut to max_length tokens
            max_length=self.params["max_length"],
            padding=True,  # pad to the longest text in this batch only
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    def fit(self, train_df):
        """Fine-tune on a DataFrame with ``text`` and ``label`` columns."""
        p = self.params
        # Pretrained encoder plus a freshly initialised classification head;
        # sorted label order is reused to decode predictions
        self._build_model(sorted(train_df["label"].unique()))
        # Label names -> integer ids
        label_ids = train_df["label"].map({c: i for i, c in enumerate(self.classes)})
        texts = train_df["text"].tolist()
        targets = torch.tensor(label_ids.to_numpy())
        steps_per_epoch = -(-len(texts) // p["batch_size"])  # ceiling division
        total_steps = steps_per_epoch * p["epochs"]
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=p["learning_rate"],
            weight_decay=p["weight_decay"],
        )
        # Learning rate ramps up over the warmup steps, then decays linearly to zero
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(p["warmup_ratio"] * total_steps), total_steps
        )

        self.model.train()
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(p["seed"])  # reproducible shuffling
        for epoch in range(p["epochs"]):
            # Reshuffle the training order every epoch
            order = torch.randperm(len(texts), generator=generator)
            total_loss = 0.0
            for start in range(0, len(texts), p["batch_size"]):
                ids = order[start : start + p["batch_size"]]
                batch = self.encode([texts[i] for i in ids])
                # Passing labels makes the model return the cross-entropy loss
                loss = self.model(**batch, labels=targets[ids].to(self.device)).loss
                loss.backward()
                # Cap the gradient norm so one bad batch can't destabilise training
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item()
                step = start // p["batch_size"] + 1
                if step % self.LOG_EVERY_STEPS == 0:
                    done = epoch * steps_per_epoch + step
                    elapsed = time.perf_counter() - started
                    # ETA assumes the remaining steps run at the average pace so far
                    eta = elapsed / done * (total_steps - done)
                    print(
                        f"epoch {epoch + 1}/{p['epochs']} step {step}/{steps_per_epoch}"
                        f" loss {total_loss / step:.4f}"
                        f" {elapsed / 60:.1f} min elapsed, {eta / 60:.1f} min left",
                        flush=True,
                    )
            mean_loss = total_loss / steps_per_epoch
            print(f"epoch {epoch + 1}/{p['epochs']}: loss {mean_loss:.4f}")
        return self

    def predict_proba(self, texts) -> np.ndarray:
        """Class probabilities for a list of texts, in ``eval_batch_size`` batches.

        Columns follow ``self.classes``. Moving results to the CPU waits for the
        GPU (CUDA/MPS run asynchronously), so timing this call times the work.
        """
        size = self.params["eval_batch_size"]
        self.model.eval()  # turn off dropout
        chunks = []
        with torch.no_grad():  # no gradients needed for inference
            for start in range(0, len(texts), size):
                logits = self.model(**self.encode(texts[start : start + size])).logits
                # Softmax turns logits into per-class probabilities
                chunks.append(torch.softmax(logits, dim=-1).cpu())
        return torch.cat(chunks).numpy()

    def run(self, name, test_df):
        """Predict a test set and write ``distilbert_<name>.csv``; returns it.

        ``latency_s`` is the batch prediction time divided by the number of
        documents (the same for every row), not a per-request latency.
        """
        texts = test_df["text"].tolist()
        t0 = time.perf_counter()
        probs = self.predict_proba(texts)
        latency = (time.perf_counter() - t0) / len(texts)

        classes = self.classes
        # One row per document, in the same columns as every other model's CSV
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
        out_path = self.out_dir / f"distilbert_{name}.csv"
        preds.to_csv(out_path, index=False)
        print(f"distilbert on {name}: saved {len(preds)} rows -> {out_path}")
        return preds

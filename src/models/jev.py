"""TypeSafe Jev wrapper for the benchmark.

``JevClient`` wraps the TypeSafe SDK client: ``JevClient.from_env()`` creates
it, ``classify`` labels one text and ``run`` labels a whole test set.

``run`` writes one CSV row per test document as it goes, so a crash, rate
limit or sleeping laptop never loses work: rerun it and it resumes.
"""

import csv
import json
import os
import time
from pathlib import Path

import pandas as pd
from typesafe_sdk import Choice, TypeSafeClient

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_COLUMNS = [
    "idx",
    "true",
    "pred",
    "max_prob",
    "probs_json",
    "latency_s",
    "input_tokens",
    "output_tokens",
    "error",
]


class JevClient:
    """Jev classifier built on the TypeSafe SDK client.

    The ``DEFAULT_*`` class attributes are the defaults (subclasses may override
    them); pass an argument to the constructor to override one per instance.
    Use ``from_env()`` to build a client from ``TYPESAFE_API_KEY``; use
    ``create_client()`` only when you need the bare SDK client.
    """

    DEFAULT_INSTRUCTIONS = "Which category does this text belong to?"
    DEFAULT_MAX_CHARS = 8000  # apply the same truncation to every model's input
    DEFAULT_OUT_DIR = REPO_ROOT / "results" / "predictions"
    DEFAULT_ENV_FILE = REPO_ROOT / ".env"

    def __init__(
        self,
        client,
        instructions=None,
        max_chars=None,
        out_dir=None,
    ):
        self.client = client
        self.instructions = instructions or self.DEFAULT_INSTRUCTIONS
        self.max_chars = max_chars or self.DEFAULT_MAX_CHARS
        self.out_dir = Path(out_dir or self.DEFAULT_OUT_DIR)

    @classmethod
    def create_client(cls, env_file=None):
        """Create a TypeSafe client, reading TYPESAFE_API_KEY from .env if needed.

        Plain KEY=value lines in the env file fill in variables that aren't
        already set in the environment.
        """
        env_file = Path(env_file or cls.DEFAULT_ENV_FILE)
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise RuntimeError("Set TYPESAFE_API_KEY in .env (see .env.example)")
        return TypeSafeClient()

    @classmethod
    def from_env(cls, **kwargs):
        """Build a JevClient around a new TypeSafe client (key read from .env)."""
        return cls(cls.create_client(), **kwargs)

    def classify(self, text, labels):
        """Classify one text. Returns (pred, {label: prob}, latency_s, usage)."""
        t0 = time.perf_counter()
        resp = self.client.system_one(
            text[: self.max_chars],
            {
                "label": Choice(
                    instructions=self.instructions,
                    criteria={lab: None for lab in labels},
                )
            },
        )
        latency = time.perf_counter() - t0
        ans = resp.choices["label"]
        return (
            ans.choice,
            dict(ans.probabilities),
            latency,
            getattr(resp, "usage", None),
        )

    def run(self, name, test_df, labels, n=None, seed=42, log_every=250):
        """Run Jev over a test set, appending each prediction to a CSV (resumable).

        n: if given, run on a random sample of n documents (quick trial run).
        Returns the full predictions DataFrame.
        """
        if n:
            test_df = test_df.sample(n=n, random_state=seed)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / f"jev_{name}{f'_n{n}' if n else ''}.csv"

        done = set()
        if out_path.exists():
            prev = pd.read_csv(out_path)
            done = set(prev.loc[prev["error"].isna(), "idx"])  # retry failed rows
            print(f"{name}: resuming, {len(done)} already done")

        new_file = not out_path.exists()
        with open(out_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(PREDICTION_COLUMNS)
            for i, (idx, row) in enumerate(test_df.iterrows()):
                if idx in done:
                    continue
                try:
                    pred, probs, lat, usage = self.classify(row["text"], labels)
                    writer.writerow(
                        [
                            idx,
                            row["label"],
                            pred,
                            max(probs.values()),
                            json.dumps(probs),
                            round(lat, 4),
                            getattr(usage, "input_tokens", None),
                            getattr(usage, "output_tokens", None),
                            "",
                        ]
                    )
                except Exception as e:
                    writer.writerow(
                        [idx, row["label"], "", "", "", "", "", "", repr(e)]
                    )
                f.flush()
                if log_every and i % log_every == 0:
                    print(f"{name}: {i}/{len(test_df)}")

        preds = load_predictions(out_path)
        print(f"{name}: saved {len(preds)} rows -> {out_path}")
        return preds


def load_predictions(path):
    """Read a predictions CSV, keeping the latest successful row per document."""
    df = pd.read_csv(path)
    ok = df[df["error"].isna()].drop_duplicates("idx", keep="last")
    failed = df[~df["idx"].isin(ok["idx"])].drop_duplicates("idx", keep="last")
    return pd.concat([ok, failed]).sort_values("idx").reset_index(drop=True)


def quick_summary(preds):
    """Accuracy, error count and latency for a predictions DataFrame."""
    ok = preds[preds["error"].isna()]
    return {
        "n": len(preds),
        "errors": int(preds["error"].notna().sum()),
        "accuracy": round(float((ok["true"] == ok["pred"]).mean()), 4),
        "p50_latency_s": round(float(ok["latency_s"].median()), 4),
        "p95_latency_s": round(float(ok["latency_s"].quantile(0.95)), 4),
        "input_tokens": int(ok["input_tokens"].sum()),
        "output_tokens": int(ok["output_tokens"].sum()),
    }

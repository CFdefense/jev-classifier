import json

import pandas as pd
import pytest
import torch

from src.data.few_shot import sample_few_shot, sample_hash
from src.experiments.low_data import (
    FILE_PATTERN,
    build_summary,
    cell_name,
    crossover_table,
    run_cell,
    run_grid,
)

TRAIN = pd.DataFrame(
    {
        "text": ["good great fine"] * 20 + ["bad awful poor"] * 20,
        "label": ["pos"] * 20 + ["neg"] * 20,
    }
)
TEST = pd.DataFrame(
    {"text": ["great fine", "awful poor"], "label": ["pos", "neg"]}, index=[3, 8]
)
SPLITS = {"train": TRAIN, "test": TEST}


def test_cell_name():
    assert cell_name("imdb", 8, 2) == "imdb_k8_s2"


def test_run_cell_writes_predictions_and_meta(tmp_path):
    path = run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    assert path == tmp_path / "logreg_toy_k4_s0.csv"
    assert path.exists()
    meta = json.loads((tmp_path / "logreg_toy_k4_s0.meta.json").read_text())
    assert meta["n_train"] == 8
    assert meta["train_seconds"] >= 0
    assert meta["sample_hash"] == sample_hash(sample_few_shot(TRAIN, 4, 0))
    assert meta["device"] == "cpu"  # TF-IDF classifiers have no device


class FakeGpuClassifier:
    """Stands in for a SetFit/DistilBERT classifier on a CUDA device."""

    device = torch.device("cuda")

    def __init__(self, fail_in=None):
        self.fail_in = fail_in

    def fit(self, sample):
        if self.fail_in == "fit":
            raise RuntimeError("boom")

    def run(self, name, test_df):
        if self.fail_in == "run":
            raise RuntimeError("boom")


def test_run_cell_records_the_classifier_device(tmp_path):
    run_cell(
        "setfit",
        "toy",
        SPLITS,
        4,
        0,
        tmp_path,
        factory=lambda m, d: FakeGpuClassifier(),
    )
    meta = json.loads((tmp_path / "setfit_toy_k4_s0.meta.json").read_text())
    assert meta["device"] == "cuda"


@pytest.mark.parametrize("fail_in", [None, "fit", "run"])
def test_run_cell_frees_memory_even_when_the_cell_fails(tmp_path, monkeypatch, fail_in):
    calls = []
    monkeypatch.setattr(
        "src.experiments.low_data.gc.collect", lambda: calls.append("gc")
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    factory = lambda m, d: FakeGpuClassifier(fail_in)  # noqa: E731
    if fail_in:
        with pytest.raises(RuntimeError):
            run_cell("setfit", "toy", SPLITS, 4, 0, tmp_path, factory=factory)
    else:
        run_cell("setfit", "toy", SPLITS, 4, 0, tmp_path, factory=factory)
    assert calls == ["gc", "empty"]


def test_run_cell_skips_cuda_cache_without_cuda(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    assert calls == []


def test_run_cell_empties_mps_cache_when_available(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps_empty"))
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    assert calls == ["mps_empty"]


def test_run_cell_skips_existing_predictions(tmp_path):
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    assert run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path) is None


def test_run_cell_reruns_cell_with_csv_but_no_meta(tmp_path):
    path = run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    meta_path = tmp_path / "logreg_toy_k4_s0.meta.json"
    meta_path.unlink()
    assert run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path) == path
    assert meta_path.exists()


def test_run_cell_reruns_cell_with_truncated_csv_and_no_meta(tmp_path):
    path = tmp_path / "logreg_toy_k4_s0.csv"
    path.write_text("garbage")
    assert run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path) == path
    assert len(build_summary(tmp_path)) == 1


def test_run_cell_leaves_no_temp_meta_behind(tmp_path):
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    assert not list(tmp_path.glob("*.tmp"))


def test_run_cell_ignores_stray_temp_meta(tmp_path):
    (tmp_path / "logreg_toy_k4_s0.meta.json.tmp").write_text("{")
    assert run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path) is not None


def test_run_cell_rejects_unknown_model(tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        run_cell("bogus", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)


def test_build_summary_reads_every_cell(tmp_path):
    run_grid({"toy": SPLITS}, ["logreg", "naive_bayes"], [4, 8], [0, 1], tmp_path)
    summary = build_summary(tmp_path)
    assert len(summary) == 2 * 2 * 2
    assert set(summary["model"]) == {"logreg", "naive_bayes"}
    assert set(summary["k"]) == {4, 8}
    assert set(summary["n_train"]) == {8, 16}
    assert {"accuracy", "macro_f1", "train_seconds"} <= set(summary.columns)
    assert set(summary["device"]) == {"cpu"}
    assert summary["sample_hash"].str.len().eq(16).all()


def test_build_summary_still_reads_old_meta_without_new_fields(tmp_path):
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    meta_path = tmp_path / "logreg_toy_k4_s0.meta.json"
    old = json.loads(meta_path.read_text())
    meta_path.write_text(
        json.dumps({"n_train": old["n_train"], "train_seconds": old["train_seconds"]})
    )
    summary = build_summary(tmp_path)
    assert len(summary) == 1
    assert summary["device"].isna().all() and summary["sample_hash"].isna().all()


def test_run_grid_runs_every_seed_before_the_next_seed(tmp_path, monkeypatch):
    order = []

    def fake_run_cell(model, dataset, splits, k, seed, out_dir):
        order.append((seed, k, dataset, model))

    monkeypatch.setattr("src.experiments.low_data.run_cell", fake_run_cell)
    data = {"a": SPLITS, "b": SPLITS}
    run_grid(data, ["logreg", "setfit"], [4, 8], [0, 1], tmp_path)
    assert order == sorted(order)
    assert [o[0] for o in order] == [0] * 8 + [1] * 8


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("naive_bayes_ag_news_k8_s0", ("naive_bayes", "ag_news", "8", "0")),
        ("logreg_20newsgroups_k100_s2", ("logreg", "20newsgroups", "100", "2")),
        ("setfit_banking77_k16_s1", ("setfit", "banking77", "16", "1")),
    ],
)
def test_file_pattern_parses_underscored_names(stem, expected):
    match = FILE_PATTERN.match(stem)
    assert (
        match["model"],
        match["dataset"],
        match["k"],
        match["seed"],
    ) == expected


def test_build_summary_ignores_csv_without_meta_and_temp_files(tmp_path):
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    run_cell("logreg", "toy", SPLITS, k=8, seed=0, out_dir=tmp_path)
    (tmp_path / "logreg_toy_k8_s0.meta.json").unlink()
    (tmp_path / "logreg_toy_k4_s1.meta.json.tmp").write_text("{")
    summary = build_summary(tmp_path)
    assert list(summary["k"]) == [4]


def test_build_summary_ignores_meta_and_unrelated_files(tmp_path):
    run_cell("logreg", "toy", SPLITS, k=4, seed=0, out_dir=tmp_path)
    (tmp_path / "notes.csv").write_text("a,b\n1,2\n")
    summary = build_summary(tmp_path)
    assert len(summary) == 1


def test_crossover_table_finds_smallest_k_above_jev():
    rows = []
    for k, f1 in [(8, 0.5), (16, 0.7), (32, 0.9), (100, 0.95)]:
        for seed in (0, 1):
            rows.append(
                {
                    "model": "logreg",
                    "dataset": "d",
                    "k": k,
                    "seed": seed,
                    "macro_f1": f1,
                }
            )
    for k in (8, 16, 32, 100):
        for seed in (0, 1):
            rows.append(
                {
                    "model": "setfit",
                    "dataset": "d",
                    "k": k,
                    "seed": seed,
                    "macro_f1": 0.1,
                }
            )
    table = crossover_table(pd.DataFrame(rows), {"d": 0.8})
    assert table.loc["d", "logreg"] == 32
    assert table.loc["d", "setfit"] == "never"

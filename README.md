# jev-classifier

Benchmarking [TypeSafe's Jev](https://typesafe.ai) zero-shot classifier against traditional sparse linear baselines, fine-tuned DistilBERT, and few-shot SetFit across four text classification datasets.

## Overview

This repository evaluates six classifiers across **20 Newsgroups**, **AG News**, **Banking77**, and **IMDb Reviews** on:

- **Classification performance:** Accuracy and Macro-F1 (full-data vs. zero-shot Jev, plus few-shot learning curves at $k \in \{8, 16, 32, 100\}$ examples per class)
- **Confidence calibration:** 15-bin Expected Calibration Error (ECE) and multiclass Brier score
- **Selective prediction (abstention):** Area Under the Risk–Coverage curve (AURC) and coverage at 95% selective accuracy
- **Efficiency & cost:** Single-document P95 latency, batch throughput (docs/s), and API cost per 1,000 predictions

## Key Results Summary

From [`results/metrics/final_comparison.csv`](results/metrics/final_comparison.csv) (local models trained on full training splits; SetFit evaluated at $k=32$ shots/class, seed 0; Jev evaluated zero-shot):

| Dataset | Model | Setting | Accuracy | Macro-F1 | ECE | Cov@95% | P95 (ms) | Cost / 1k (USD) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **20 Newsgroups** | LogReg | full data | 0.807 | 0.800 | 0.200 | 0.533 | 2.6 | \$0.000 |
| | LinearSVC | full data | **0.821** | **0.814** | 0.112 | **0.637** | 4.2 | \$0.000 |
| | Naive Bayes | full data | 0.794 | 0.786 | 0.070 | 0.534 | **1.3** | \$0.000 |
| | DistilBERT | full data | 0.791 | 0.783 | 0.066 | 0.577 | 27.2 | \$0.000 |
| | Jev | zero-shot | 0.791 | 0.786 | **0.057** | 0.575 | 152.9 | \$0.036 |
| | SetFit | k=32/class | 0.691 | 0.684 | 0.159 | 0.327 | — | \$0.000 |
| **AG News** | LogReg | full data | 0.921 | 0.921 | **0.014** | 0.916 | **0.4** | \$0.000 |
| | LinearSVC | full data | 0.925 | 0.925 | 0.045 | 0.925 | 1.5 | \$0.000 |
| | Naive Bayes | full data | 0.901 | 0.901 | 0.043 | 0.849 | 0.8 | \$0.000 |
| | DistilBERT | full data | **0.948** | **0.948** | 0.031 | **0.996** | 17.4 | \$0.000 |
| | Jev | zero-shot | 0.871 | 0.870 | 0.059 | 0.667 | 126.5 | \$0.015 |
| | SetFit | k=32/class | 0.866 | 0.865 | 0.087 | 0.649 | — | \$0.000 |
| **Banking77** | LogReg | full data | 0.891 | 0.891 | 0.149 | 0.852 | 1.1 | \$0.000 |
| | LinearSVC | full data | 0.890 | 0.890 | 0.127 | 0.869 | 11.0 | \$0.000 |
| | Naive Bayes | full data | 0.854 | 0.851 | 0.127 | 0.769 | **0.8** | \$0.000 |
| | DistilBERT | full data | **0.894** | **0.891** | 0.098 | **0.875** | 11.2 | \$0.000 |
| | Jev | zero-shot | 0.787 | 0.779 | 0.077 | 0.556 | 117.6 | \$0.043 |
| | SetFit | k=32/class | 0.862 | 0.862 | **0.063** | 0.767 | — | \$0.000 |
| **IMDb** | LogReg | full data | 0.903 | 0.903 | 0.023 | 0.850 | **0.8** | \$0.000 |
| | LinearSVC | full data | 0.903 | 0.903 | 0.029 | 0.852 | 1.9 | \$0.000 |
| | Naive Bayes | full data | 0.872 | 0.872 | 0.048 | 0.703 | 0.8 | \$0.000 |
| | DistilBERT | full data | 0.916 | 0.916 | 0.056 | 0.894 | 26.5 | \$0.000 |
| | Jev | zero-shot | **0.956** | **0.956** | **0.013** | **1.000** | 151.4 | \$0.025 |
| | SetFit | k=32/class | 0.882 | 0.882 | 0.090 | 0.743 | — | \$0.000 |

Generated figures live in [`results/figures/`](results/figures/) and metrics tables in [`results/metrics/`](results/metrics/).

## Repository Structure

```text
configs/                 Model hyperparameters (models.yaml) and Jev API pricing (pricing.yaml)
docs/                    Project proposal, plan (plan.md), and setup guide (development.md)
notebooks/               Reproducible experiment and analysis notebooks (01 through 09)
reports/                 LaTeX final report (final_report.tex, references.bib, final_report.pdf)
results/                 Saved predictions, metrics CSVs, machine specs, and figures
src/
  data/                  Dataset loaders (datasets.py), cleaning, and few-shot sampling (few_shot.py)
  models/                Classical TF-IDF, DistilBERT, SetFit, and JevClient wrappers
  evaluation/            Classification, calibration, abstention, cost, latency, and comparison metrics
  experiments/           Resumable low-data experiment runner (low_data.py)
  utils/                 Shared prediction I/O and plotting styles
tests/                   Unit tests for data, models, evaluation, experiments, and plotting
```

## Setup and Running Notebooks

Python 3.10+ is required. See [`docs/development.md`](docs/development.md) for full installation details, optional GPU/SetFit dependencies, and API key setup (`.env` with `TYPESAFE_API_KEY` and `HF_TOKEN`).

Run notebooks from `notebooks/` in order:

1. `01_dataset_exploration.ipynb` — Dataset loading, cleaning, and class/length distributions
2. `02_baseline_experiments.ipynb` — TF-IDF + Logistic Regression, LinearSVC, and Naive Bayes
3. `03_jev_experiments.ipynb` — Zero-shot Jev API runs and cost calculation
4. `04_transformer_experiments.ipynb` — Fine-tuned DistilBERT and single SetFit run
5. `05_low_data_experiments.ipynb` — Few-shot learning curves ($k \in \{8, 16, 32, 100\}$)
6. `06_calibration_analysis.ipynb` — ECE, Brier score, and reliability diagrams
7. `07_inference_benchmarks.ipynb` — Single-document latency and batch throughput
8. `08_abstention_analysis.ipynb` — Confidence-based abstention and coverage curves
9. `09_final_comparison.ipynb` — Consolidated metrics table and final comparison plots

## Tests and Linting

Run from the repository root before committing:

```bash
ruff format --check .
ruff check .
python -m pytest
```

## Regenerating the Final Report PDF

The report LaTeX source lives at [`reports/final_report.tex`](reports/final_report.tex) with bibliography [`reports/references.bib`](reports/references.bib). To regenerate `reports/final_report.pdf` using [Tectonic](https://tectonic-typesetting.github.io/) (`brew install tectonic`):

```bash
tectonic reports/final_report.tex
```

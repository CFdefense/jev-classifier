# JEV Classifier Benchmark: December 1–14

## Current Status (as of Dec 6)

Done and merged to `main` (PRs #1, #2):
- Project skeleton, configs, and notebook stubs.
- `src/data/datasets.py`: `Dataset` base class (`load` / `clean` / `split` / `prepare`) with
  `Newsgroups20`, `AGNews`, `Banking77`, and a `DATASETS` registry (IMDb added below).
- `src/models/jev.py`: `JevClient` (`create_client`, `classify`, resumable `run`),
  plus `quick_summary`.
- Full Jev runs on three test sets, zero errors (`results/predictions/jev_*.csv`).

Added on branch `baselines-and-evaluation`:
- `IMDb` dataset (labels spelled `negative`/`positive`), notebook 01 distributions.
- `ClassicalClassifier` (`src/models/classical.py`, settings in `configs/models.yaml`) and
  `evaluate` (accuracy, Macro-F1). All models write the same predictions CSV format;
  `load_predictions` and the shared paths live in `src/utils/results.py`.
- Baselines see the same text as Jev (both truncate to 8,000 characters), use fixed
  hyperparameters (not tuned on test data), and train on each full training split.
- Baselines run on all four datasets (notebook 02). Accuracy / Macro-F1:

  | Dataset | LogReg | LinearSVC | Naive Bayes | Jev |
  |---|---|---|---|---|
  | 20 Newsgroups | 0.808 / 0.800 | 0.821 / 0.814 | 0.795 / 0.786 | 0.791 / 0.786 |
  | AG News | 0.921 / 0.921 | 0.925 / 0.925 | 0.901 / 0.901 | 0.871 / 0.870 |
  | Banking77 | 0.891 / 0.891 | 0.890 / 0.890 | 0.854 / 0.851 | 0.787 / 0.779 |
  | IMDb | 0.903 / 0.903 | 0.903 / 0.903 | 0.872 / 0.872 | 0.956 / 0.956 |

- Full Jev run on IMDb (25,000 documents, zero errors). `api_cost` (`src/evaluation/cost.py`,
  prices in `configs/pricing.yaml`: $0.042 per 1M input tokens, $0 output) gives the cost of the
  four full Jev runs: $0.27 (20 Newsgroups), $0.11 (AG News), $0.13 (Banking77), $0.62 (IMDb),
  about $1.14 in total, or $0.015 to $0.043 per 1,000 predictions.
- `DistilBertClassifier` (`src/models/distilbert.py`, settings in `configs/models.yaml`) and
  notebook 04, fine-tuned on all four datasets (`results/predictions/distilbert_*.csv`).
- Setup instructions: `docs/development.md`.

Added on branch `calibration-abstention`:
- Calibration (`src/evaluation/calibration.py`, notebook 06): `ece` (15 equal-width bins),
  multiclass `brier`, `reliability_table`, `calibration_summary`. Figure:
  `results/figures/reliability_diagrams.png` (bins with fewer than 20 documents are hidden in
  the plot but still count toward ECE). ECE / Brier:

  | Dataset | LogReg | LinearSVC | Naive Bayes | DistilBERT | Jev |
  |---|---|---|---|---|---|
  | 20 Newsgroups | 0.200 / 0.344 | 0.112 / 0.278 | 0.070 / 0.305 | 0.066 / 0.306 | 0.057 / 0.297 |
  | AG News | 0.014 / 0.125 | 0.045 / 0.124 | 0.043 / 0.157 | 0.031 / 0.085 | 0.059 / 0.202 |
  | Banking77 | 0.149 / 0.199 | 0.127 / 0.181 | 0.127 / 0.236 | 0.098 / 0.166 | 0.077 / 0.311 |
  | IMDb | 0.023 / 0.144 | 0.029 / 0.145 | 0.048 / 0.192 | 0.056 / 0.143 | 0.013 / 0.069 |

  Jev is the only model that is overconfident on every dataset (mean confidence 1 to 8 points
  above accuracy). The TF-IDF baselines are mostly underconfident, most of all LogReg on
  20 Newsgroups (mean confidence 0.61, accuracy 0.81).
- Abstention (`src/evaluation/abstention.py`, notebook 08): `coverage_curve`,
  `coverage_at_accuracy`, `aurc`. Figure: `results/figures/coverage_curves.png`.
  Coverage at 95% accuracy:

  | Dataset | LogReg | LinearSVC | Naive Bayes | DistilBERT | Jev |
  |---|---|---|---|---|---|
  | 20 Newsgroups | 0.533 | 0.637 | 0.534 | 0.577 | 0.575 |
  | AG News | 0.916 | 0.925 | 0.849 | 0.996 | 0.667 |
  | Banking77 | 0.852 | 0.869 | 0.769 | 0.875 | 0.556 |
  | IMDb | 0.850 | 0.852 | 0.703 | 0.894 | 1.000 |

  Jev returns probabilities rounded to two decimals, so many documents tie and its curves
  start near 30% coverage instead of near 0. Thresholds are chosen on the test set, which is
  optimistic; a deployed threshold should be picked on a validation split.
- Inference benchmarks (`src/evaluation/performance.py`, notebook 07): local models are timed
  one document per call (`time_single`, 500 test documents per dataset after 10 warm-up
  calls), plus batch throughput (`time_batch`). Jev's latency comes from its recorded runs
  (network round trip included): P50 73 to 88 ms, P95 118 to 153 ms, about 11 documents per
  second sequentially. DistilBERT is timed with the pretrained encoder and a fresh
  classification head (`DistilBertClassifier.untrained`), since the fine-tuned weights were not saved; speed does not depend on
  the weights. Outputs: `results/metrics/inference.csv`, `results/metrics/machine.json`,
  `results/figures/latency.png`.
  Measured on Apple Silicon (`machine.json`), P95 per document: TF-IDF 0.4 to 11 ms,
  DistilBERT 11 to 37 ms (MPS barely beats CPU one document at a time; it about doubles
  batch throughput), Jev 118 to 153 ms. Throughput: TF-IDF 2,800 to 111,000 documents per
  second, DistilBERT 36 to 378, Jev about 11 sequentially.
- Shared plotting in `src/utils/plotting.py`: every model keeps one color and marker in
  every figure.
- Tests: `tests/test_calibration.py`, `tests/test_abstention.py`, `tests/test_performance.py`.

Added on branch `setfit-and-final-comparison`:
- `sample_few_shot` (`src/data/few_shot.py`): seeded per-class sample, so every trained model
  sees the same few-shot training set for a given dataset, k and seed.
- `SetFitClassifier` (`src/models/setfit.py`, `paraphrase-mpnet-base-v2`, `max_length: 256`,
  contrastive pair cap 20,000 per run, `use_amp=True` on CUDA, settings in
  `configs/models.yaml`). Same `fit` / `predict_proba` / `run` interface and predictions CSV
  format as `DistilBertClassifier`.
- Low-data runner (`src/experiments/low_data.py`): resumable cells with a `.meta.json`
  completion marker, `build_summary` (one row per completed run) and
  `crossover_table`. The summary goes to `results/metrics/low_data.csv` (204 runs).
  Predictions live in `results/predictions/lowdata/` (gitignored).
- `low_data_panel` in `src/utils/plotting.py`: learning curves per dataset.
- `build_comparison` in `src/evaluation/comparison.py`: final comparison table, with `n_seeds`.
- Notebook 05 (`05_low_data_experiments.ipynb`) executed on Colab T4 + locally:
  - 48/48 runs each (4 datasets × 4 shots × 3 seeds) for `logreg`, `linearsvc`, `naive_bayes`,
    and `distilbert`.
  - 12 runs (4 datasets × `k=8, 16, 32` × `seed=0`) for `setfit` (scoped to fit free Colab
    sessions; `k=100` and seeds 1–2 omitted).
  - Figure: `results/figures/low_data_curves.png`.
  - Crossover (smallest `k` where mean Macro-F1 > Jev):
    - `20newsgroups`: `never` for all models (through `k=100`, SetFit through `k=32`).
    - `ag_news`: `distilbert` at `k=100`; others `never`.
    - `banking77`: `setfit` at `k=8`, TF-IDF (`logreg`/`linearsvc`/`naive_bayes`) at `k=32`,
      `distilbert` at `k=100`.
    - `imdb`: `never` for all models.
- Notebook 09 (`09_final_comparison.ipynb`) executed (`shots=32`, `n_seeds=1` for SetFit):
  outputs `results/metrics/final_comparison.csv`, `results/figures/final_f1_heatmap.png`,
  `results/figures/final_f1_vs_cost.png`, and `results/figures/final_f1_vs_latency.png`.
  SetFit 32-shot (`seed=0`) Macro-F1: `0.684` (20 Newsgroups), `0.865` (AG News), `0.862`
  (Banking77), `0.882` (IMDb).

Remaining: drafting and reviewing the final report (and optionally running SetFit `k=100` /
seeds 1–2 if needed).

20 Newsgroups posts have their email headers removed for every model (`Newsgroups20.clean`),
so no model can score from poster or organisation metadata.

Open methodological questions for the report: baselines are trained on full training sets
while Jev is zero-shot; 123 IMDb test reviews also appear in the training set verbatim;
the baseline prediction CSVs (about 50 MB) are committed and can be regenerated by notebook 02.

## Week 1: Implementation and Baselines

### December 1–3: Setup and Traditional ML (DONE)
- [x] `01_dataset_exploration.ipynb`
  - [x] Prepare 20 Newsgroups, AG News, Banking77, and IMDb (`Dataset` classes, size/class summary).
  - [x] Add the fourth dataset (IMDb) as a `Dataset` subclass.
  - [x] Verify labels and class distributions (plots/tables, words-per-document summary).
- [x] `02_baseline_experiments.ipynb`
  - [x] Implement TF-IDF + Logistic Regression.
  - [x] Implement TF-IDF + LinearSVC (calibrated for probabilities).
  - [x] Implement TF-IDF + Naive Bayes.
  - [x] Run traditional ML baselines across all four datasets.

### December 4–5: JEV and DistilBERT (JEV part done early)
- [x] `03_jev_experiments.ipynb`
  - [x] Integrate JEV API (`JevClient`).
  - [x] Test classification and confidence outputs.
  - [x] Run JEV on 20 Newsgroups, AG News, and Banking77 (full test sets).
  - [x] Run JEV on IMDb (full test set, 25,000 reviews).
  - [x] Collect Macro-F1 (`evaluate` in `src/evaluation/classification.py`).
  - [x] Collect API costs in dollars (`api_cost`, final cell of notebook 03).
- [x] `04_transformer_experiments.ipynb`
  - [x] Implement DistilBERT fine-tuning (`DistilBertClassifier`).
  - [x] Fine-tune DistilBERT across all four datasets (run notebook 04; AG News alone is
    120,000 training documents, so this needs a GPU or several hours).
  - [x] Collect predictions and metrics (notebook 04's last cell builds the table).

### December 6–7: SetFit and Initial Results (DONE)
- [x] `04_transformer_experiments.ipynb` & `src/models/setfit.py`
  - [x] Implement SetFit (`SetFitClassifier`).
  - [x] Run experiments (`8, 16, 32, 100` examples per class across 3 seeds for TF-IDF + DistilBERT; `8, 16, 32` seed 0 for SetFit).
- [x] Review initial results.
  - [x] Consolidate model results (`results/metrics/low_data.csv`).
  - [x] Verify experimental consistency.
  - [x] Identify missing experiments (SetFit `k=100` and seeds 1–2 noted as scoped out for Colab session budget).

## Week 2: Evaluation and Final Report

### December 8–9: Calibration and Performance (done early)
- [x] `06_calibration_analysis.ipynb`
  - [x] Calculate ECE and Brier Score.
  - [x] Generate calibration diagrams.
  - [x] Compare model confidence.
- [x] `07_inference_benchmarks.ipynb`
  - [x] Benchmark inference latency (one document per call).
  - [x] Measure P95 latency and throughput.

### December 10–11: Cost and Training Data Analysis
- [x] `07_inference_benchmarks.ipynb`
  - [x] Calculate cost per 1,000 predictions.
  - [x] Compare inference costs across models.
- [x] `05_low_data_experiments.ipynb`
  - [x] Analyze training data size experiments.
  - [x] Compare performance at 8, 16, 32, and 100 examples per class.
  - [x] Generate performance graphs (`results/figures/low_data_curves.png`).

### December 12–13: Abstention and Report Draft
- [x] `08_abstention_analysis.ipynb` (done early)
  - [x] Implement confidence-based abstention.
  - [x] Evaluate coverage versus accuracy.
  - [x] Investigate achieving 90–95% accuracy.
- [x] `09_final_comparison.ipynb`
  - [x] Consolidate results and comparison tables (`results/metrics/final_comparison.csv`).
  - [x] Generate final visualizations (`results/figures/final_*.png`).
- [ ] Draft final report.

### December 14: Final Review
- [ ] Finalize report.
- [ ] Review methodology and results.
- [ ] Verify citations and references (minimum 5).
- [ ] Ensure notebooks and experiments are accessible and reproducible.

---

## Models
- JEV
- TF-IDF + Logistic Regression
- TF-IDF + LinearSVC
- TF-IDF + Naive Bayes
- DistilBERT
- SetFit
- LLM classifier (optional)

## Datasets
- 20 Newsgroups
- AG News
- Banking77
- IMDb Reviews (proposed fourth dataset)

## Evaluation Metrics
- Accuracy
- Macro-F1
- Expected Calibration Error (ECE)
- Brier Score
- P95 Latency
- Throughput
- Cost per 1,000 predictions

## Additional Experiments
- Training data size: 8, 16, 32, and 100 examples per class.
- Confidence-based abstention.
- Coverage versus selective accuracy.

## Final Report

- 10–15 pages.
- Double-spaced.
- Times New Roman, 12 pt.
- Standard journal format.
- Minimum 5 references.

### Required Sections
1. Abstract
2. Introduction
3. Literature Review and Critique
4. Methodology and Experimental Setup
5. Results
6. Discussion and Conclusions
7. References

## Code and Data Deliverables
- Provide access to all notebooks.
- Include datasets or instructions for accessing them.
- Include code, configurations, and experimental results.
- Ensure experiments are reproducible.
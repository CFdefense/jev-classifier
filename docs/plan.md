# JEV Classifier Benchmark: December 1–14

## Current Status (as of Nov 30)

Done and merged to `main` (PRs #1, #2):
- Project skeleton, configs, and notebook stubs.
- `src/data/datasets.py`: `Dataset` base class (`load` / `clean` / `split` / `prepare`) with
  `Newsgroups20`, `AGNews`, `Banking77`, and a `DATASETS` registry (IMDb added below).
- `src/models/jev.py`: `JevClient` (`create_client`, `classify`, resumable `run`),
  plus `load_predictions` and `quick_summary`.
- Full Jev runs on three test sets, zero errors (`results/predictions/jev_*.csv`).

Added on branch `baselines-and-evaluation`:
- `IMDb` dataset (labels spelled `negative`/`positive`), notebook 01 distributions.
- `ClassicalClassifier` (`src/models/classical.py`, settings in `configs/models.yaml`) and
  `evaluate` (accuracy, Macro-F1). All models write the same predictions CSV format.
- Baselines run on all four datasets (notebook 02). Accuracy / Macro-F1:

  | Dataset | LogReg | LinearSVC | Naive Bayes | Jev |
  |---|---|---|---|---|
  | 20 Newsgroups | 0.843 / 0.837 | 0.855 / 0.849 | 0.821 / 0.815 | 0.818 / 0.813 |
  | AG News | 0.921 / 0.921 | 0.925 / 0.925 | 0.901 / 0.901 | 0.871 / 0.870 |
  | Banking77 | 0.891 / 0.891 | 0.890 / 0.890 | 0.854 / 0.851 | 0.787 / 0.779 |
  | IMDb | 0.904 / 0.904 | 0.904 / 0.904 | 0.872 / 0.872 | not run |

Not started: Jev on IMDb (25,000 API calls), DistilBERT, SetFit, calibration, inference
benchmarks, cost, abstention. `src/evaluation` calibration/cost/performance/abstention and
`src/utils/plotting.py` are still stubs. Baseline `latency_s` is batch time per document, not
per-request latency, so notebook 07 needs its own timing for a fair comparison.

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
- [ ] `03_jev_experiments.ipynb`
  - [x] Integrate JEV API (`JevClient`).
  - [x] Test classification and confidence outputs.
  - [x] Run JEV on 20 Newsgroups, AG News, and Banking77 (full test sets).
  - [ ] Run JEV on IMDb.
  - [x] Collect Macro-F1 (`evaluate` in `src/evaluation/classification.py`).
  - [ ] Collect API costs in dollars (token counts are recorded).
- [ ] `04_transformer_experiments.ipynb`
  - Fine-tune DistilBERT across all four datasets.
  - Collect predictions and metrics.

### December 6–7: SetFit and Initial Results
- [ ] `04_transformer_experiments.ipynb`
  - Implement SetFit.
  - Run experiments with 8, 16, 32, and 100 examples per class.
- [ ] Review initial results.
  - Consolidate model results.
  - Verify experimental consistency.
  - Identify missing experiments.

## Week 2: Evaluation and Final Report

### December 8–9: Calibration and Performance
- [ ] `06_calibration_analysis.ipynb`
  - Calculate ECE and Brier Score.
  - Generate calibration diagrams.
  - Compare model confidence.
- [ ] `07_inference_benchmarks.ipynb`
  - Benchmark inference latency.
  - Measure P95 latency and throughput.

### December 10–11: Cost and Training Data Analysis
- [ ] `07_inference_benchmarks.ipynb`
  - Calculate cost per 1,000 predictions.
  - Compare inference costs across models.
- [ ] `05_low_data_experiments.ipynb`
  - Analyze training data size experiments.
  - Compare performance at 8, 16, 32, and 100 examples per class.
  - Generate performance graphs.

### December 12–13: Abstention and Report Draft
- [ ] `08_abstention_analysis.ipynb`
  - Implement confidence-based abstention.
  - Evaluate coverage versus accuracy.
  - Investigate achieving 90–95% accuracy.
- [ ] `09_final_comparison.ipynb`
  - Consolidate results and comparison tables.
  - Generate final visualizations.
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
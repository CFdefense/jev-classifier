# JEV Classifier Benchmark: December 1–14

## Week 1: Implementation and Baselines

### December 1–3: Setup and Traditional ML
- [x] `01_dataset_exploration.ipynb`
  - [x] Prepare 20 Newsgroups, AG News, Banking77, and IMDb (`Dataset` classes, size/class summary).
  - [x] Add the fourth dataset (IMDb) as a `Dataset` subclass.
  - [x] Verify labels and class distributions (plots/tables, words-per-document summary).
- [x] `02_baseline_experiments.ipynb`
  - [x] Implement TF-IDF + Logistic Regression.
  - [x] Implement TF-IDF + LinearSVC (calibrated for probabilities).
  - [x] Implement TF-IDF + Naive Bayes.
  - [x] Run traditional ML baselines across all four datasets.

### December 4–5: JEV and DistilBERT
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

### December 6–7: SetFit and Initial Results
- [x] `04_transformer_experiments.ipynb` & `src/models/setfit.py`
  - [x] Implement SetFit (`SetFitClassifier`).
  - [x] Run experiments (`8, 16, 32, 100` examples per class across 3 seeds for TF-IDF + DistilBERT; `8, 16, 32` seed 0 for SetFit).
- [x] Review initial results.
  - [x] Consolidate model results (`results/metrics/low_data.csv`).
  - [x] Verify experimental consistency.
  - [x] Identify missing experiments (SetFit `k=100` and seeds 1–2 noted as scoped out for Colab session budget).

## Week 2: Evaluation and Final Report

### December 8–9: Calibration and Performance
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
- [x] `08_abstention_analysis.ipynb`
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
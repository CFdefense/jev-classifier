# Development setup

Python 3.10 or newer is required.

## 1. Create the virtual environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install pandas scikit-learn pyyaml matplotlib seaborn datasets typesafe-sdk ipykernel pytest ruff
```

This is everything notebooks 01-03, the tests and the linters need, and installs in about a minute. `.venv/` is gitignored.

Notebook 04 (DistilBERT) also needs `torch` and `transformers`: `pip install torch transformers`. SetFit will need `pip install setfit` when it is added. `pip install -r requirements.txt` installs the full pinned set, but it downloads several GB, so make sure you have the disk space and let it finish. Interrupting an install can leave packages half-installed. If that happens, delete `.venv` and start again.

## 2. Add your API keys

```bash
cp .env.example .env
```

Edit `.env` and fill in:

- `TYPESAFE_API_KEY`: your TypeSafe Jev API key. Every Jev call is billed.
- `HF_TOKEN`: your Hugging Face token (used to download datasets and models).

`.env` is gitignored. Do not commit it.

## 3. Register the Jupyter kernel

So notebooks run inside the venv:

```bash
python -m ipykernel install --user --name jev-classifier --display-name "jev-classifier"
```

Select the `jev-classifier` kernel when you open a notebook.

## 4. Run the notebooks

Run them from the `notebooks/` folder, in order. Datasets are downloaded to `data/raw/` on first use.

| Notebook | Needs |
|---|---|
| `01_dataset_exploration.ipynb` | Internet for the first download |
| `02_baseline_experiments.ipynb` | Nothing else; trains the TF-IDF baselines (about 4 minutes) |
| `03_jev_experiments.ipynb` | `TYPESAFE_API_KEY`; runs every Jev classification |
| `04_transformer_experiments.ipynb` | `torch` and `transformers`; fine-tunes DistilBERT. Uses CUDA or Apple MPS if available. AG News alone has 120,000 training documents, so on a CPU this takes many hours |
| `06_calibration_analysis.ipynb` | Only the predictions files from 02-04; ECE, Brier and reliability diagrams (seconds) |
| `07_inference_benchmarks.ipynb` | `torch` and `transformers`; refits the TF-IDF baselines and times every local model (10-15 minutes). No API calls: Jev's latency comes from its recorded runs |
| `08_abstention_analysis.ipynb` | Only the predictions files from 02-04; coverage vs. accuracy curves (seconds) |

Notebook 07's timings depend on the machine. Run every local model on the same machine, plugged in and with nothing else heavy running; the notebook saves the machine's specs to `results/metrics/machine.json` so the report can state them.

Figures for the slides and report are saved to `results/figures/`.

Notebook 03 is resumable: documents already in `results/predictions/jev_<dataset>.csv` are skipped, so you can stop it and run it again without paying twice. The full IMDb run is 25,000 documents and takes about 40 minutes from scratch.

## 5. Tests and linting

Run before every commit:

```bash
ruff format --check .
ruff check .
python -m pytest
```

`python -m pytest` (not bare `pytest`) puts the repo root on the import path so `src` can be found. Use `ruff format .` to fix formatting.

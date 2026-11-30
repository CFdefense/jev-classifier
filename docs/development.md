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

The DistilBERT and SetFit notebooks (04 and 05) also need `torch`, `transformers` and `setfit`. Install the full pinned set with `pip install -r requirements.txt` when you get to them. It downloads several GB, so make sure you have the disk space and let it finish. Interrupting it can leave packages half-installed. If that happens, delete `.venv` and start again.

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

Notebook 03 is resumable: documents already in `results/predictions/jev_<dataset>.csv` are skipped, so you can stop it and run it again without paying twice. The full IMDb run is 25,000 documents and takes about 40 minutes from scratch.

## 5. Tests and linting

Run before every commit:

```bash
ruff format --check .
ruff check .
python -m pytest
```

`python -m pytest` (not bare `pytest`) puts the repo root on the import path so `src` can be found. Use `ruff format .` to fix formatting.

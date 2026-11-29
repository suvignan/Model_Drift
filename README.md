# Model Drift

Drift monitoring for the [Fraud-Detection](https://github.com/suvignan/Fraud-Detection) champion model (XGBoost, Sparkov data).

## Layout: one folder per service

```
data/raw/<service>/          # inputs (git-ignored)
data/processed/<service>/    # windows and scores (tracked with DVC: data/processed/<service>.dvc)
notebooks/<service>/         # one notebook per day
```

Services: `fraud` (now), `tickets` (Day 7), `recsys` (Day 8). Each notebook starts with one paths cell (`ROOT`, `SERVICE`, `RAW`, `PROC`), so no path is hard-coded anywhere else.

## Setup from a fresh clone

This project depends on the fraud repo in three ways:
- it uses the fraud repo's **feature code**, installed as a package
- it reads the fraud repo's **raw CSVs**
- it checks its windows against the fraud repo's **train/val split files**

So both repos must sit **side by side**, and the fraud repo's folder must be named exactly `Fraud Detection`, because `requirements.txt` installs it from `../Fraud Detection`.

```
Production Grade Projects/
├── Fraud Detection/     # the fraud repo
└── Model Drift/         # this repo
```

### 1. Get the fraud repo and its data

```bash
git clone https://github.com/suvignan/Fraud-Detection.git "Fraud Detection"
cd "Fraud Detection"
dvc pull          # needs DagsHub credentials; brings data/raw/ and the pipeline outputs
# or rebuild the processed files instead of pulling them:  dvc repro
cd ..
```

After this, `Fraud Detection/data/raw/` holds `fraudTrain.csv` and `fraudTest.csv`, and `Fraud Detection/data/processed/` holds `train.parquet` and `val.parquet`.

No DagsHub access? Download the CSVs from the [Sparkov dataset on Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) into `Fraud Detection/data/raw/`, then run `dvc repro` inside the fraud repo.

### 2. Python environment

Use **Python 3.13.5**, the same as the fraud project, so the saved model loads.

```bash
git clone <this repo> "Model Drift"
cd "Model Drift"
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows (Linux/macOS: .venv/bin/python)
```

### 3. Raw data for this project

`data/raw/` is git-ignored, because the CSVs are already versioned in the fraud repo. Link them in without copying 500 MB:

```powershell
# Windows (hardlinks: no admin needed, no extra disk space)
New-Item -ItemType HardLink -Path data\raw\fraud\fraudTrain.csv -Target "..\Fraud Detection\data\raw\fraudTrain.csv"
New-Item -ItemType HardLink -Path data\raw\fraud\fraudTest.csv  -Target "..\Fraud Detection\data\raw\fraudTest.csv"
```

```bash
# Linux/macOS
ln -s "../../../Fraud Detection/data/raw/fraudTrain.csv" data/raw/fraud/
ln -s "../../../Fraud Detection/data/raw/fraudTest.csv"  data/raw/fraud/
```

### 4. Processed windows

Either pull them (`dvc pull`, once a remote is configured for this repo), or rebuild them by running `notebooks/fraud/01_windows.ipynb` top to bottom. It writes:

| File | What it is |
|---|---|
| `data/processed/fraud/reference.parquet` | the champion's train split: what the model learned from |
| `data/processed/fraud/val.parquet` | the champion's val split: the performance baseline |
| `data/processed/fraud/current.parquet` | fraudTest with a `month` column: the windows to monitor 
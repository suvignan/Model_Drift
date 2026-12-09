# Model Drift

[![CI](https://github.com/suvignan/Model_Drift/actions/workflows/ci.yml/badge.svg)](https://github.com/suvignan/Model_Drift/actions/workflows/ci.yml)

Drift monitoring for three production models: a fraud model (XGBoost), a support-ticket router and a recommender.

## The package: `src/drift`

```
src/drift/metrics/      PSI, JS, KS, luck formula, one threshold rule, label metrics   (no service names)
src/drift/profiles/     reference profiles: bin edges + counts, saved as small JSON files
src/drift/spec/         load_spec: reads config/monitoring_spec_<service>.yaml, refuses a broken one
src/drift/adapters/     one adapter per service: load_window, load_labels, profiles, custom_signal
src/drift/components/   evaluate_window (one result per signal), drift_job (the weekly run), store, notify (emails)
src/drift/run.py        the job's CLI: python -m drift.run --as-of 2026-12-09 --services fraud,tickets --dry-run
src/drift/db.py         the Neon tables as SQLAlchemy ORM classes; setup_database() makes Neon match them
profiles/               the JSON profiles the job reads (KB, committed)
scripts/setup/          setup_db.py (schema + read-only drift_job login), check_roles.py, storage_budget.py
scripts/replay/         replay the history through the real APIs into Neon, and the simulated label feeds
scripts/profiles/       build_profiles.py, recsys_seasonal.py
scripts/checks/         compare_with_notebooks.py (parity), check_neon_vs_parquet.py, ticket_luck.py, ...
scripts/backfill.py     history into drift.reports: the notebooks' replays and the real job over the replayed logs
scripts/make_reports.py Evidently pages for GitHub Pages
app/                    (Day 15) the FastAPI dashboard
```

```bash
pip install -r requirements-dev.txt     # notebooks + scripts (job, report, tests, the 3 service repos)
pytest -q                               # fixtures only: seconds, no real data, no network
python scripts/checks/compare_with_notebooks.py   # local parity against the notebooks' saved results
```

Requirements are split by image: `requirements-job.txt` (weekly job), `requirements-report.txt` (+ Evidently),
`requirements-serve.txt` (dashboard), `requirements-dev.txt` (everything), `requirements-dev-ci.txt` (CI).

## Monitoring data in Neon

All three services log to one Neon database. The drift job reads it as `drift_job`, which can only SELECT the
logs (`scripts/setup/check_roles.py` proves its INSERT / UPDATE / DELETE are refused) and write in schema `drift`.

- **Live vs replay:** every log has `traffic` (`live` | `replay`). Jobs read `live` unless asked. A request can be
  logged as a replay only when the server runs with `ALLOW_REPLAY=1`, which is never set in production.
- **Point in time:** labels carry `label_arrived_at` (fraud 60 days, tickets 14, recsys 7: one number per spec,
  `labels.delay_days`). `evaluate_window(..., as_of=)` only uses labels that had arrived by `as_of` (default: the
  window's end), so the history never looks better than what the job could have known.
- **History replayed through the real APIs:** 80 fraud cards (46,641 transactions, whole cards in time order),
  15,000 tickets (Jan–May 2025), and the recommender's refreshed timeline for 20,000 customers.
  `scripts/checks/check_neon_vs_parquet.py`: Neon and the notebook files give identical results.

## The weekly job

Every Wednesday GitHub Actions (`.github/workflows/drift-weekly.yml`) runs `python -m drift.run` as `drift_job`.
For each service, one failing never stopping the others:

1. **Preflight:** the model hash from the service's `/version` (or `/health`) must equal the hash its profiles were
   built for. Otherwise the result is red ("profile built for another model") and no maths runs.
2. **Log completeness:** `log_write_failures` from `/health`. Above 1% the logs are a biased sample: red, no maths.
3. **Signals and level:** `evaluate_window`, for the window that just ended and for the window whose labels have just
   arrived (labels are point in time, so the newest window never has them).
4. **Save** to `drift.runs / reports / signal_values` (one transaction per service).
5. **Email** through Resend only when the level changes: worse, or recovered. Same level again goes in the digest.
   `drift.alerts` has a unique key per change, so the database itself refuses a second email; reruns are safe.

A run that fails or is partial emails about itself. A job that stops running sends nothing, so the dashboard
(Day 15) will show "last run N days ago", red after 8 days.

**Reports:** Evidently gets a sample for the human-readable report (5,000 reference rows for fraud, the logged
request metrics for tickets, sales per article for recsys). Alerts come from the profiles.

**History:** `scripts/backfill.py` writes the notebooks' Day 9 replays (`replay_kind = notebook`, levels identical to
the Day 9 tables) and the real job run week by week over the replayed logs (`replay_kind = log`). Neither emails.

**Known behaviour, fraud score in December:** December 2020 vs December 2019 is 0.0025, just above the 0.0023
"looks like last year" line, so the score shows **red until labels mature** (60 days). Then recall and precision
are healthy and the prior-drift check turns it **amber, prior drift**.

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

So both repos must sit **side by side**, and the fraud repo's folder must be named exactly `Fraud Detection`, because `requirements-dev.txt` installs it from `../Fraud Detection`.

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
.venv/Scripts/python -m pip install -r requirements-dev.txt  # Windows (Linux/macOS: .venv/bin/python)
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
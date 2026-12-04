# Cost-Sensitive Credit Risk Prediction for SMEs under Distribution Shift

Experiment code, configuration, result tables and execution logs for the study
*"Cost-Sensitive Credit Risk Prediction for SMEs under Distribution Shift: When Do
Calibration and Conformal Guarantees Hold?"* (M. N. H. Siregar, Universitas Graha
Nusantara).

The study asks how cost-optimal thresholds, probability calibration and
class-conditional conformal prediction behave when the population of firms changes,
using a cross-horizon transfer proxy inside the Polish bankruptcy data.

## What is here

```
scripts/     experiment code (audit → baselines → phases 2–16 → assembly)
hasil/       result tables (*.csv), run metadata (*.json), logs/ and figur/
data/        placeholder only; raw datasets are downloaded separately (see data/README.md)
requirements.txt
CITATION.cff, LICENSE (MIT)
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
# download the four UCI datasets (CC BY 4.0) into data/uci/ — see data/README.md
python scripts/run_all.py                          # ~20 min, fixed seed 42
```

Every script writes its stdout to `hasil/logs/<script>.log`, so each number in the
paper can be traced to an execution log. Re-running `run_all.py` reproduces all result
tables; exceptions are wall-clock timings and the cost columns corrected during audit.

## Table → source map

| Paper table | Source |
|---|---|
| T1 model comparison | `hasil/pembanding_model.csv` |
| T2 repeated CV (models) | `hasil/repeated_cv_model.csv` |
| T3 calibration | `hasil/kalibrasi_conformal_taiwanese.csv`, `hasil/logs/figur_reliability_ccard.log` |
| T4 cost-sensitive thresholds | `hasil/cost_sensitive_german.csv` |
| T5 shift transfer | `hasil/cross_horizon_transfer.csv` |
| T6 prior-shift diagnostics | `hasil/fase11_prior_shift.csv` |
| T7 conformal under shift | `hasil/conformal_transfer.csv`, `hasil/ensemble_beragam_dan_konformal_berbobot.csv`, `hasil/fase15_model_tunggal_ci.csv` |
| T8 coverage vs level | `hasil/coverage_vs_alpha.csv` |
| T9 normaliser controls | `hasil/fase15_kontrol_normalisasi.csv`, `hasil/fase15_repeatedcv_ringkasan.csv` |
| T10 error detection | `hasil/fase14_error_detection.csv` |
| T11 coverage–review frontier | `hasil/fase16_ringkasan.csv` |
| T12 ablation | `hasil/ablation.csv` |
| T13 review budget | `hasil/fase10_budget_tradeoff.csv` |
| T14 bootstrap intervals | `hasil/fase10_bootstrap_ci.csv`, `hasil/fase15_model_tunggal_ci.csv` |
| T15 repeated CV (calibration/conformal) | `hasil/fase12_repeatedcv_kalibrasi_konformal.csv`, `hasil/fase12_ringkasan.csv` |

## Data and licence

Code and result tables: MIT (see `LICENSE`). Datasets are CC BY 4.0 via UCI and are
cited by DOI in `data/README.md`; they are not redistributed here.

## Citation

See `CITATION.cff`. Replace the placeholder repository URL before archiving, then cite
the Zenodo DOI for the frozen release.

# Cost-Sensitive Credit Risk Prediction for SMEs under Distribution Shift

Experiment code, configuration, result tables and execution logs for the study
*"Cost-Sensitive Credit Risk Prediction for SMEs under Distribution Shift: When Do
Calibration and Conformal Guarantees Hold?"* (M. N. H. Siregar, Universitas Graha
Nusantara).

The study asks how cost-optimal thresholds, probability calibration and
class-conditional conformal prediction behave when the population of firms changes,
using a cross-horizon transfer proxy inside the Polish bankruptcy data and, as an
independent replication, an observed temporal shift in U.S. SBA 7(a) small-business loans.

## What is here

```
scripts/     experiment code (audit → baselines → phases 2–17 → assembly)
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
# (optional, second shift setting) download the SBA 7(a) file into data/sba/ — see data/README.md
python scripts/run_all.py                          # ~20 min (+ ~4 min for SBA), fixed seed 42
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
| T16 SBA: outcome rate and discrimination | `hasil/fase17_T1_diskriminasi.csv`, `hasil/info-run_A_fase17.json` (PR-AUC intervals) |
| T17 SBA: calibration and cost thresholds | `hasil/fase17_T2_kalibrasi.csv`, `hasil/fase17_T3_biaya.csv` |
| T18 SBA: conformal coverage | `hasil/fase17_T4_konformal.csv`, `hasil/fase17_T8_ringkas.csv` (ten redrawn samples) |
| T19 SBA: per-year (Fig. 5) | `hasil/fase17_T7_per_tahun.csv`, `hasil/figur/fig5_sba_cakupan_per_tahun.png` |
| T20 SBA: coverage–review frontier | `hasil/fase17_T6_frontier_ringkas.csv`, `hasil/fase17_T6_frontier_lengkap.csv`, `hasil/fase17_T5_deteksi_error.csv` |
| SBA sensitivity (without `JobsSupported`) | `hasil/fase17b_sensitivitas_jobs.csv` |

`hasil/logs/fase17_sba_run2.log` is a second run from scratch (no prediction cache); all ten
`fase17_*.csv` tables were byte-identical between the two runs.

## Data and licence

Code and result tables: MIT (see `LICENSE`). UCI datasets are CC BY 4.0 and are
cited by DOI in `data/README.md`; the SBA file is a public-domain U.S. Government work.
No raw dataset is redistributed here.

## Citation

See `CITATION.cff`. Replace the placeholder repository URL before archiving, then cite
the Zenodo DOI for the frozen release.

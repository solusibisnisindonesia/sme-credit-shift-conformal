#!/usr/bin/env python
# Fase 12: REPEATED CV (5x3) untuk kalibrasi & konformal -> mean +/- sd
# Protokol: split 1year berulang; uji in-dist (bagian 1yr) dan shift (5yr). Ensemble 9 anggota.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")
C_FN, C_FP, C_REV = 5.0, 1.0, 1.0
TSTAR = C_FP / (C_FP + C_FN); ALPHA = 0.10

def load(y):
    d = pd.DataFrame(arff.loadarff(os.path.join(POL, f"{y}year.arff"))[0]); t = d.columns[-1]
    d[t] = d[t].astype(int); d = d.drop_duplicates()
    X = d.drop(columns=[t]); X = X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values

X1, y1 = load(1); X5, y5 = load(5)

def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))

def fit_ens(Xtr, ytr, members=9):
    idx = np.arange(len(ytr)); ms = []
    for k in range(members):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True)
        ms.append(fam(k, k).fit(Xtr[b], ytr[b]))
    return ms
def pred_ens(ms, X):
    P = np.stack([m.predict_proba(X)[:, 1] for m in ms]); return P.mean(0), P.std(0)

def ece(y, p, b=10):
    e = np.linspace(0, 1, b + 1); n = len(y); s = 0
    for i in range(b):
        m = (p >= e[i]) & (p < e[i+1] if i < b-1 else p <= e[i+1])
        if m.sum(): s += m.sum()/n * abs(y[m].mean() - p[m].mean())
    return float(s)
def pk(P, k): return P if k == 1 else (1 - P)
def qstd(pca, uca, yca):
    q = {}
    for k in (0, 1):
        idx = yca == k; s = 1 - pk(pca, k)[idx]; n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    return q
def cover(pte, ute, y5, q):
    i0 = (1 - pk(pte, 0)) <= q[0]; i1 = (1 - pk(pte, 1)) <= q[1]
    cov = np.where(y5 == 0, i0, i1)
    return float(cov.mean()), float(cov[y5 == 1].mean()), float((i0 & i1).mean())

rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=RNG)
rows = []
for i, (tr, te) in enumerate(rskf.split(X1, y1)):
    Xtr, Xca, ytr, yca = train_test_split(X1[tr], y1[tr], test_size=0.25, stratify=y1[tr], random_state=RNG + i)
    ms = fit_ens(Xtr, ytr)
    pca, uca = pred_ens(ms, Xca)
    pind, uind = pred_ens(ms, X1[te]); psh, ush = pred_ens(ms, X5)
    iso = IsotonicRegression(out_of_bounds="clip").fit(pca, yca)
    pind_c = np.clip(iso.predict(pind), 0, 1); psh_c = np.clip(iso.predict(psh), 0, 1)
    q = qstd(pca, uca, yca)
    cov_s, min_s, ab_s = cover(psh, ush, y5, q)
    # berbobot-dispersi
    qw = {}
    for k in (0, 1):
        idx = yca == k; den = uca[idx] + 1e-6; s = (1 - pk(pca, k)[idx]) / den; n = len(s)
        qw[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    i0 = (1 - pk(psh, 0)) / (ush + 1e-6) <= qw[0]; i1 = (1 - pk(psh, 1)) / (ush + 1e-6) <= qw[1]
    covw = np.where(y5 == 0, i0, i1)
    # expected cost (calibrated, thr dari cal)
    yh = (psh_c >= TSTAR).astype(int)
    ec_opt = float((C_FP*((yh == 1) & (y5 == 0)) + C_FN*((yh == 0) & (y5 == 1))).mean())
    yh5 = (psh_c >= 0.5).astype(int)
    ec_50 = float((C_FP*((yh5 == 1) & (y5 == 0)) + C_FN*((yh5 == 0) & (y5 == 1))).mean())
    rows.append({"fold": i + 1, "ECE_raw_indist": round(ece(y1[te], pind), 4), "ECE_cal_indist": round(ece(y1[te], pind_c), 4),
                 "coverage_std_shift": round(cov_s, 4), "coverage_wgt_shift": round(float(covw.mean()), 4),
                 "minority_wgt_shift": round(float(covw[y5 == 1].mean()), 4), "abstain_std_shift": round(ab_s, 4),
                 "PR_AUC_shift": round(float(average_precision_score(y5, psh)), 4),
                 "EC_thr05_shift": round(ec_50, 4), "EC_costopt_shift": round(ec_opt, 4)})
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "fase12_repeated_cv_kalibrasi_konformal.csv"), index=False)
summ = []
for c in ["ECE_raw_indist", "ECE_cal_indist", "coverage_std_shift", "coverage_wgt_shift", "minority_wgt_shift", "abstain_std_shift", "PR_AUC_shift", "EC_thr05_shift", "EC_costopt_shift"]:
    summ.append({"metrik": c, "mean": round(df[c].mean(), 4), "sd": round(df[c].std(), 4)})
pd.DataFrame(summ).to_csv(os.path.join(OUT, "fase12_ringkasan.csv"), index=False)
json.dump({"skema": "RepeatedStratifiedKFold 3x5=15 fold", "uji": "in-dist(1yr) & shift(5yr)", "anggota_ensemble": 9,
           "alpha": ALPHA, "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase12.json"), "w"), indent=1)
print("=== Repeated CV 5x3 (kalibrasi & konformal) ===")
print(pd.DataFrame(summ).to_string(index=False))

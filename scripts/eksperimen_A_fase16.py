#!/usr/bin/env python
# Fase 16: FRONTIER coverage-abstensi pada shift (perbandingan adil: abstensi sama).
# Skema: standar, berbobot-u, u-diacak (kontrol info), model tunggal. Sweep alpha.
# Pertanyaan: abstensi MINIMUM agar coverage >= 0.90 pada shift, per skema.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")
C_FN, C_FP, C_REV = 5.0, 1.0, 1.0

def load(y):
    d = pd.DataFrame(arff.loadarff(os.path.join(POL, f"{y}year.arff"))[0]); t = d.columns[-1]
    d[t] = d[t].astype(int); d = d.drop_duplicates()
    X = d.drop(columns=[t]); X = X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values
X1, y1 = load(1); X5, y5 = load(5)
Xa, Xb, ya, yb = train_test_split(X1, y1, test_size=0.40, stratify=y1, random_state=RNG)
Xtr, Xca, ytr, yca = train_test_split(Xa, ya, test_size=0.25, stratify=ya, random_state=RNG)

def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
idx = np.arange(len(ytr)); ms = []
for k in range(18):
    b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True); ms.append(fam(k, k).fit(Xtr[b], ytr[b]))
def pred(X):
    P = np.stack([m.predict_proba(X)[:, 1] for m in ms]); return P.mean(0), P.std(0)
pca, uca = pred(Xca); pte, ute = pred(X5)
single = HistGradientBoostingClassifier(random_state=RNG).fit(Xtr, ytr)
sca, ste = single.predict_proba(Xca)[:, 1], single.predict_proba(X5)[:, 1]
def pk(P, k): return P if k == 1 else (1 - P)

def run(pc, zc, pt, zt, alpha):
    q = {}
    for k in (0, 1):
        i = yca == k; s = (1 - pk(pc, k)[i]) / (zc[i] + 1e-6); n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    i0 = ((1 - pk(pt, 0)) / (zt + 1e-6)) <= q[0]; i1 = ((1 - pk(pt, 1)) / (zt + 1e-6)) <= q[1]
    cov = np.where(y5 == 0, i0, i1); both = i0 & i1; emp = (~i0) & (~i1); rev = both | emp
    yh = np.where(i1 & ~i0, 1, 0)
    c = (C_FP * ((yh == 1) & (y5 == 0) & ~rev) + C_FN * ((yh == 0) & (y5 == 1) & ~rev) + C_REV * rev).mean()
    return float(cov.mean()), float(cov[y5 == 1].mean()), float(rev.mean()), float(c)

rng = np.random.RandomState(RNG)
schemes = {"ensemble, standar": (pca, np.ones_like(uca), pte, np.ones_like(ute)),
           "ensemble, berbobot-u": (pca, uca, pte, ute),
           "ensemble, u diacak (kontrol)": (pca, rng.permutation(uca), pte, rng.permutation(ute)),
           "model tunggal, standar": (sca, np.ones_like(sca), ste, np.ones_like(ste))}
rows = []
for name, (pc, zc, pt, zt) in schemes.items():
    for a in np.round(np.arange(0.01, 0.61, 0.01), 2):
        cv, mn, rv, c = run(pc, zc, pt, zt, a)
        rows.append({"skema": name, "alpha": a, "coverage": round(cv, 4), "minority": round(mn, 4), "review_rate": round(rv, 4), "exp_cost": round(c, 4)})
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "fase16_frontier_coverage_abstensi.csv"), index=False)

summ = []
for name in schemes:
    d = df[df.skema == name]; ok = d[d.coverage >= 0.90]
    if len(ok):
        b = ok.sort_values("review_rate").iloc[0]
        summ.append({"skema": name, "alpha_terbesar_capai_0.90": float(b.alpha), "coverage": b.coverage, "minority": b.minority,
                     "review_rate_minimum": b.review_rate, "exp_cost": b.exp_cost})
    else:
        summ.append({"skema": name, "alpha_terbesar_capai_0.90": None, "coverage": float(d.coverage.max()), "minority": None,
                     "review_rate_minimum": None, "exp_cost": None})
# coverage pada review-rate ~0.55 (interpolasi dari titik terdekat)
for name in schemes:
    d = df[df.skema == name].sort_values("review_rate")
    summ_ = np.interp(0.55, d.review_rate, d.coverage)
    summ.append({"skema": name + " | coverage pada review_rate=0.55 (interpolasi)", "alpha_terbesar_capai_0.90": None,
                 "coverage": round(float(summ_), 4), "minority": None, "review_rate_minimum": 0.55, "exp_cost": None})
sm = pd.DataFrame(summ); sm.to_csv(os.path.join(OUT, "fase16_ringkasan.csv"), index=False)
json.dump({"tujuan": "frontier coverage-abstensi (perbandingan adil)", "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase16.json"), "w"), indent=1)
print(sm.to_string(index=False))

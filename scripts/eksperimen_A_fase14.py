#!/usr/bin/env python
# Fase 14: deteksi error — dispersi ensemble vs pembanding sederhana (margin keyakinan, entropi).
# Menjawab: apakah klaim "sumber ketidakpastian menentukan" didukung dibanding baseline murah?
# Protokol fase6 persis. Menyimpan AUC ke CSV (jejak mesin) + bootstrap CI selisih.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")

def load(y):
    d = pd.DataFrame(arff.loadarff(os.path.join(POL, f"{y}year.arff"))[0]); t = d.columns[-1]
    d[t] = d[t].astype(int); d = d.drop_duplicates()
    X = d.drop(columns=[t]); X = X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values

X1, y1 = load(1); X5, y5 = load(5)
Xa, Xb, ya, yb = train_test_split(X1, y1, test_size=0.40, stratify=y1, random_state=RNG)
Xtr, Xca, ytr, yca = train_test_split(Xa, ya, test_size=0.25, stratify=ya, random_state=RNG)
Xind, _, yind, _ = train_test_split(Xb, yb, test_size=0.5, stratify=yb, random_state=RNG)

def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))

idx = np.arange(len(ytr)); members = []
for k in range(18):
    b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True)
    members.append(fam(k, k).fit(Xtr[b], ytr[b]))
def ens(X):
    P = np.stack([m.predict_proba(X)[:, 1] for m in members]); return P.mean(0), P.std(0), P

# modelan tunggal (HistGB penuh, tanpa bootstrap) sebagai pembanding "single model margin"
single = HistGradientBoostingClassifier(random_state=RNG).fit(Xtr, ytr)

def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9); return -(p * np.log(p) + (1 - p) * np.log(1 - p))

rows = []; rng = np.random.RandomState(RNG)
for name, X, y in [("in-dist (1yr)", Xind, yind), ("shift (5yr)", X5, y5)]:
    pm, u, P = ens(X); ps = single.predict_proba(X)[:, 1]
    err = ((pm >= 0.5).astype(int) != y).astype(int)
    err_s = ((ps >= 0.5).astype(int) != y).astype(int)
    sig = {"dispersi ensemble (u)": u,
           "margin ensemble (1-|2p-1|)": 1 - np.abs(2 * pm - 1),
           "entropi ensemble": entropy(pm)}
    res = {k: roc_auc_score(err, v) for k, v in sig.items()}
    res["margin model tunggal (1-|2p-1|)"] = roc_auc_score(err_s, 1 - np.abs(2 * ps - 1))
    # CI bootstrap selisih (u - margin ensemble)
    d = []
    for _ in range(500):
        ix = rng.randint(0, len(y), len(y))
        if err[ix].min() == err[ix].max(): continue
        d.append(roc_auc_score(err[ix], u[ix]) - roc_auc_score(err[ix], sig["margin ensemble (1-|2p-1|)"][ix]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    rho = spearmanr(u, sig["margin ensemble (1-|2p-1|)"]).correlation
    for k, v in res.items():
        rows.append({"setup": name, "sinyal": k, "AUC_deteksi_error": round(float(v), 4), "n": len(y),
                     "base_error": round(float(err.mean() if "tunggal" not in k else err_s.mean()), 4)})
    rows.append({"setup": name, "sinyal": "SELISIH AUC (u - margin ensemble) [95% CI]",
                 "AUC_deteksi_error": "%.4f [%.4f, %.4f]" % (res["dispersi ensemble (u)"] - res["margin ensemble (1-|2p-1|)"], lo, hi),
                 "n": len(y), "base_error": None})
    rows.append({"setup": name, "sinyal": "Spearman(u, margin ensemble)", "AUC_deteksi_error": round(float(rho), 4), "n": len(y), "base_error": None})

df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "fase14_error_detection.csv"), index=False)
json.dump({"protokol": "fase6 (18 anggota, HistGB/RF/LogReg)", "bootstrap": 500, "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase14.json"), "w"), indent=1)
print(df.to_string(index=False))

#!/usr/bin/env python
# Fase 13: pembanding KONFORMAL COST-SENSITIVE yang FAIR (class-conditional, bukan marginal yg kolaps)
# Protokol fase6. Skema: (1) standar; (2) cost-decision layer; (3) cost-weighted CC; (4) berbobot-dispersi.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")
C_FN, C_FP, C_REV = 5.0, 1.0, 1.0
ALPHA = 0.10

def load(y):
    d = pd.DataFrame(arff.loadarff(os.path.join(POL, f"{y}year.arff"))[0]); t = d.columns[-1]
    d[t] = d[t].astype(int); d = d.drop_duplicates()
    X = d.drop(columns=[t]); X = X.fillna(X.median(numeric_only=True))
    return X.values.astype(float), d[t].values

X1, y1 = load(1); X5, y5 = load(5)
Xa, _, ya, _ = train_test_split(X1, y1, test_size=0.40, stratify=y1, random_state=RNG)
Xtr, Xca, ytr, yca = train_test_split(Xa, ya, test_size=0.25, stratify=ya, random_state=RNG)

def fam(k, s):
    if k % 3 == 0: return HistGradientBoostingClassifier(random_state=RNG + s)
    if k % 3 == 1: return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RNG + s)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
def ens(X, members=18):
    idx = np.arange(len(ytr)); Ps = []
    for k in range(members):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True)
        Ps.append(fam(k, k).fit(Xtr[b], ytr[b]).predict_proba(X)[:, 1])
    P = np.stack(Ps); return P.mean(0), P.std(0)

pca, uca = ens(Xca); pte, ute = ens(X5)
iso = IsotonicRegression(out_of_bounds="clip").fit(pca, yca)
p5c = np.clip(iso.predict(pte), 0, 1)
def pk(P, k): return P if k == 1 else (1 - P)
def wq(s, w, beta):
    o = np.argsort(s); s = s[o]; cw = np.cumsum(w[o]) / w.sum()
    return float(s[min(np.searchsorted(cw, beta), len(s) - 1)])
def qstd():
    q = {}
    for k in (0, 1):
        idx = yca == k; s = 1 - pk(pca, k)[idx]; n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    return q
def qcost():   # cost-weighted (class-conditional), bobot ~ biaya kesalahan
    q = {}
    for k in (0, 1):
        idx = yca == k; s = 1 - pk(pca, k)[idx]; w = np.full(len(s), C_FN if k == 1 else C_FP)
        q[k] = wq(s, w, (1 - ALPHA) * (len(s) + 1) / len(s))
    return q
def qwgt():
    q = {}
    for k in (0, 1):
        idx = yca == k; den = uca[idx] + 1e-6; s = (1 - pk(pca, k)[idx]) / den; n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    return q

def sets(q, normalize=False):
    den = (ute + 1e-6) if normalize else 1.0
    return ((1 - pk(pte, 0)) / den) <= q[0], ((1 - pk(pte, 1)) / den) <= q[1]
def ecost(yh, y, rev):   # kasus yang direview menanggung hanya C_REV (tanpa biaya error ganda)
    return float((C_FP*((yh == 1) & (y == 0) & ~rev) + C_FN*((yh == 0) & (y == 1) & ~rev) + C_REV*rev).mean())

rows = []
def add(tag, i0, i1, decide="set"):
    cov = np.where(y5 == 0, i0, i1); ab = i0 & i1; emp = (~i0) & (~i1); rev = ab | emp
    if decide == "set":       yh = np.where(i1 & ~i0, 1, 0)
    else:                     yh = np.where(ab, 0, (p5c >= C_FP/(C_FP+C_FN)).astype(int))  # cost-decision layer
    rows.append({"skema": tag, "coverage": round(float(cov.mean()), 4), "minority": round(float(cov[y5 == 1].mean()), 4),
                 "abstain": round(float(ab.mean()), 4), "empty": round(float(emp.mean()), 4), "exp_cost": round(ecost(yh, y5, rev), 4)})

s0, s1 = sets(qstd());      add("standar (class-conditional)", s0, s1)
s0b, s1b = sets(qstd());    add("standar + cost-decision layer", s0b, s1b, decide="cost")
c0, c1 = sets(qcost());     add("cost-weighted CC (bobot biaya)", c0, c1)
w0, w1 = sets(qwgt(), True); add("berbobot-dispersi (usulan)", w0, w1)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "fase13_konformal_costsensitive.csv"), index=False)
json.dump({"protokol": "fase6", "catatan": "varian cost-sensitive dari prinsip pertama (bukan reproduksi penuh metode terbit)",
           "alpha": ALPHA, "biaya": "FN:FP:REV=5:1:1", "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase13.json"), "w"), indent=1)
print("=== Pembanding konformal (shift 1yr->5yr, target 0.90) ===")
print(pd.DataFrame(rows).to_string(index=False))

#!/usr/bin/env python
# Fase 11: memperjelas proxy shift (#6)
#  - ukur prior shift (1yr vs 5yr)
#  - konformal terkoreksi label-shift (weighted quantile) vs standar
#  - tentukan apakah under-coverage didorong prior shift atau shift kondisional
# Protokol fase6 (ensemble raw) agar konsisten.
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")
ALPHA = 0.10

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

def ens(X, members=18):
    idx = np.arange(len(ytr)); Ps = []
    for k in range(members):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True)
        Ps.append(fam(k, k).fit(Xtr[b], ytr[b]).predict_proba(X)[:, 1])
    P = np.stack(Ps); return P.mean(0), P.std(0)

pca, uca = ens(Xca); pte, ute = ens(X5)

# ---------- 1. prior shift ----------
src1 = float(yca.mean()); tgt1 = float(y5.mean())
src0, tgt0 = 1 - src1, 1 - tgt1
ratio = (tgt1 / src1) / (tgt0 / src0)      # odds ratio target/source
print("prior positif  sumber(1yr,calib)=%.4f  target(5yr)=%.4f  rasio-odds=%.3f" % (src1, tgt1, ratio))

# ---------- 2. konformal standar vs terkoreksi label-shift ----------
def pk(P, k): return P if k == 1 else (1 - P)
def wq(scores, weights, beta):
    o = np.argsort(scores); s = scores[o]; w = weights[o]
    cw = np.cumsum(w) / w.sum()
    j = np.searchsorted(cw, beta)
    return float(s[min(j, len(s) - 1)])

# standar (class-conditional, tak berbobot)
q_std = {}
for k in (0, 1):
    idx = yca == k; s = 1 - pk(pca, k)[idx]; n = len(s)
    q_std[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
# terkoreksi label-shift: kalibrasi diberi bobot prior target/sumber per kelas
q_ls = {}
for k in (0, 1):
    idx = yca == k; s = 1 - pk(pca, k)[idx]
    wk = (tgt1 / src1) if k == 1 else (tgt0 / src0)
    q_ls[k] = wq(s, np.full(len(s), wk), (1 - ALPHA) * (len(s) + 1) / len(s))

def cover(q):
    i0 = (1 - pk(pte, 0)) <= q[0]; i1 = (1 - pk(pte, 1)) <= q[1]
    cov = np.where(y5 == 0, i0, i1)
    return float(cov.mean()), float(cov[y5 == 1].mean()), float((i0 & i1).mean())

c_std = cover(q_std); c_ls = cover(q_ls)
print("coverage standar     : %.4f (minoritas %.4f, abstain %.4f)" % c_std)
print("coverage label-shift : %.4f (minoritas %.4f, abstain %.4f)" % c_ls)

# ---------- 3. apakah PR-AUC turun karena prior? ----------
# prior shift saja tak mengubah peringkat; namun baseline PR-AUC (=prevalensi) naik.
# Uji: samakan prevalensi test ke sumber via subsampling berulang, ukur PR-AUC.
rng = np.random.RandomState(RNG)
pr_raw, pr_prior = [], []
for _ in range(200):
    ix = rng.randint(0, len(y5), len(y5))
    pr_raw.append(average_precision_score(y5[ix], pte[ix]))
# subsample test agar prevalensi ~ sumber
pos = np.where(y5 == 1)[0]; neg = np.where(y5 == 0)[0]
k = int(len(pos) * (src1 / (1 - src1)) / (tgt1 / (1 - tgt1)) * len(neg) / len(pos) * len(neg) / len(neg))
# sederhana: pilih neg sebanyak yang membuat rasio = sumber
n_neg_need = int(len(pos) * (1 - src1) / src1)
for _ in range(200):
    p = rng.choice(pos, len(pos), replace=True)
    n = rng.choice(neg, min(n_neg_need, len(neg)), replace=True)
    yv = np.r_[np.ones(len(p)), np.zeros(len(n))]; sv = np.r_[pte[p], pte[n]]
    pr_prior.append(average_precision_score(yv, sv))
print("PR-AUC transfer (prevalensi asli)   : %.4f" % np.mean(pr_raw))
print("PR-AUC transfer (prevalensi sumber) : %.4f  <- kontrol prior" % np.mean(pr_prior))

rows = [
 {"uji": "prior positif (calib/sumber)", "nilai": round(src1, 4)},
 {"uji": "prior positif (test/target)", "nilai": round(tgt1, 4)},
 {"uji": "rasio odds target/sumber", "nilai": round(ratio, 4)},
 {"uji": "coverage konformal standar", "nilai": round(c_std[0], 4)},
 {"uji": "coverage konformal label-shift", "nilai": round(c_ls[0], 4)},
 {"uji": "minoritas (standar / label-shift)", "nilai": "%.4f / %.4f" % (c_std[1], c_ls[1])},
 {"uji": "PR-AUC transfer (prevalensi asli)", "nilai": round(float(np.mean(pr_raw)), 4)},
 {"uji": "PR-AUC transfer (prevalensi sumber, kontrol prior)", "nilai": round(float(np.mean(pr_prior)), 4)},
]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "fase11_prior_shift.csv"), index=False)
json.dump({"tujuan": "memisahkan prior shift dari shift kondisional", "alpha": ALPHA, "members": 18,
           "seed": RNG, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(os.path.join(OUT, "info-run_A_fase11.json"), "w"), indent=1)
print("\n=== ringkasan ===")
print(pd.DataFrame(rows).to_string(index=False))

#!/usr/bin/env python
# Fase 15: KONTROL klaim "pembobotan dispersi memulihkan coverage".
# Apakah efeknya spesifik pada dispersi u, atau normalisasi apa pun (margin/entropi/acak) sama baiknya?
# (A) protokol utama (fase6, 18 anggota) + bootstrap CI;  (B) repeated CV 3x5 (9 anggota);
# (C) coverage model tunggal + CI (klaim "gagal senyap").
import os, json, time, numpy as np, pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold

RNG = 42
HERE = os.path.dirname(os.path.abspath(__file__))
POL = os.path.join(HERE, "..", "data", "uci", "polish+companies+bankruptcy+data")
OUT = os.path.join(HERE, "..", "hasil")
ALPHA = 0.10; C_FN, C_FP, C_REV = 5.0, 1.0, 1.0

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
def fit_ens(Xtr, ytr, M):
    idx = np.arange(len(ytr)); ms = []
    for k in range(M):
        b = np.random.RandomState(RNG + k).choice(idx, len(idx), replace=True); ms.append(fam(k, k).fit(Xtr[b], ytr[b]))
    return ms
def pred(ms, X):
    P = np.stack([m.predict_proba(X)[:, 1] for m in ms]); return P.mean(0), P.std(0)
def pk(P, k): return P if k == 1 else (1 - P)
def ent(p): p = np.clip(p, 1e-9, 1 - 1e-9); return -(p * np.log(p) + (1 - p) * np.log(1 - p))
def marg(p): return 1 - np.abs(2 * p - 1)

def conf(pca, yca, zca, pte, zte, y):
    q = {}
    for k in (0, 1):
        idx = yca == k; s = (1 - pk(pca, k)[idx]) / (zca[idx] + 1e-6); n = len(s)
        q[k] = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher")
    i0 = ((1 - pk(pte, 0)) / (zte + 1e-6)) <= q[0]; i1 = ((1 - pk(pte, 1)) / (zte + 1e-6)) <= q[1]
    cov = np.where(y == 0, i0, i1); both = i0 & i1; emp = (~i0) & (~i1); rev = both | emp
    yh = np.where(i1 & ~i0, 1, 0)
    c = (C_FP * ((yh == 1) & (y == 0) & ~rev) + C_FN * ((yh == 0) & (y == 1) & ~rev) + C_REV * rev).mean()
    return cov, both, emp, float(c)

def normalizers(pca, uca, pte, ute, rng):
    return {"constante (standar)": (np.ones_like(uca), np.ones_like(ute)),
            "dispersi u (usulan)": (uca, ute),
            "margin 1-|2p-1|": (marg(pca), marg(pte)),
            "entropi": (ent(pca), ent(pte)),
            "u diacak (kontrol)": (rng.permutation(uca), rng.permutation(ute))}

# ---------------- (A) protokol utama ----------------
Xa, Xb, ya, yb = train_test_split(X1, y1, test_size=0.40, stratify=y1, random_state=RNG)
Xtr, Xca, ytr, yca = train_test_split(Xa, ya, test_size=0.25, stratify=ya, random_state=RNG)
ms = fit_ens(Xtr, ytr, 18); pca, uca = pred(ms, Xca); pte, ute = pred(ms, X5)
rng = np.random.RandomState(RNG); rowsA = []
for name, (zc, zt) in normalizers(pca, uca, pte, ute, rng).items():
    cov, both, emp, c = conf(pca, yca, zc, pte, zt, y5)
    bs = np.random.RandomState(RNG); v = [cov[ix].mean() for ix in (bs.randint(0, len(y5), len(y5)) for _ in range(1000))]
    lo, hi = np.percentile(v, [2.5, 97.5])
    rowsA.append({"normalisasi": name, "coverage": round(float(cov.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                  "minority": round(float(cov[y5 == 1].mean()), 4), "abstain": round(float(both.mean()), 4),
                  "empty": round(float(emp.mean()), 4), "exp_cost": round(c, 4)})
pd.DataFrame(rowsA).to_csv(os.path.join(OUT, "fase15_kontrol_normalisasi.csv"), index=False)

# ---------------- (C) model tunggal + CI ----------------
single = HistGradientBoostingClassifier(random_state=RNG).fit(Xtr, ytr)
ps_ca = single.predict_proba(Xca)[:, 1]; ps_te = single.predict_proba(X5)[:, 1]
cov_s, both_s, emp_s, c_s = conf(ps_ca, yca, np.ones_like(ps_ca), ps_te, np.ones_like(ps_te), y5)
bs = np.random.RandomState(RNG); v = [cov_s[ix].mean() for ix in (bs.randint(0, len(y5), len(y5)) for _ in range(1000))]
lo, hi = np.percentile(v, [2.5, 97.5])
pd.DataFrame([{"skema": "model tunggal HistGB, konformal standar", "coverage": round(float(cov_s.mean()), 4),
               "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "minority": round(float(cov_s[y5 == 1].mean()), 4),
               "abstain": round(float(both_s.mean()), 4), "empty": round(float(emp_s.mean()), 4)}]).to_csv(os.path.join(OUT, "fase15_model_tunggal_ci.csv"), index=False)

# ---------------- (B) repeated CV 3x5, 9 anggota ----------------
rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=RNG); rowsB = []
for i, (tr, te) in enumerate(rskf.split(X1, y1)):
    Xt, Xc, yt, yc = train_test_split(X1[tr], y1[tr], test_size=0.25, stratify=y1[tr], random_state=RNG + i)
    m_ = fit_ens(Xt, yt, 9); pc, uc = pred(m_, Xc); pt, ut = pred(m_, X5); r_ = np.random.RandomState(RNG + i)
    for name, (zc, zt) in normalizers(pc, uc, pt, ut, r_).items():
        cov, both, emp, c = conf(pc, yc, zc, pt, zt, y5)
        rowsB.append({"fold": i + 1, "normalisasi": name, "coverage": float(cov.mean()), "minority": float(cov[y5 == 1].mean()),
                      "abstain": float(both.mean()), "exp_cost": c})
dfB = pd.DataFrame(rowsB); dfB.to_csv(os.path.join(OUT, "fase15_repeatedcv_detail.csv"), index=False)
sumB = dfB.groupby("normalisasi").agg(coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"),
        minority_mean=("minority", "mean"), abstain_mean=("abstain", "mean"), cost_mean=("exp_cost", "mean")).round(4).reset_index()
sumB["frac_fold_cov>=0.90"] = [round(float((dfB[dfB.normalisasi == n].coverage >= 0.90).mean()), 3) for n in sumB.normalisasi]
sumB.to_csv(os.path.join(OUT, "fase15_repeatedcv_ringkasan.csv"), index=False)
json.dump({"tujuan": "kontrol spesifisitas normalisasi dispersi", "alpha": ALPHA, "bootstrap": 1000, "seed": RNG,
           "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(OUT, "info-run_A_fase15.json"), "w"), indent=1)
print("=== (A) protokol utama, shift 5yr, target 0.90 ==="); print(pd.DataFrame(rowsA).to_string(index=False))
print("\n=== (C) model tunggal ==="); print(pd.read_csv(os.path.join(OUT, "fase15_model_tunggal_ci.csv")).to_string(index=False))
print("\n=== (B) repeated CV 3x5 ==="); print(sumB.to_string(index=False))
